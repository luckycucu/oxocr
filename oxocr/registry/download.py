"""模型下载与缓存目录。

逐文件下载到 model_dir（不走 hub 缓存）：ModelScope 优先，失败回退 HuggingFace，
source 参数 / OXOCR_DOWNLOAD_SOURCE 可强制单源。OXOCR_OFFLINE=1 禁止任何网络行为。
ModelScope 失败重试 3 次；HuggingFace 重试次数由库内置（5 次，无公开配置项）。
下载前向当前源拉取逐文件清单（LFS 权重含 sha256，所有文件含大小），下载完成后
校验，不符则删文件并按源回退；清单拉取失败仅警告，本轮跳过校验。哈希取自 hub
实时清单而非硬编码，仓库更新可跟随；已存在的文件不校验（可能被用户手动放置）。
HuggingFace 按 config.json 的请求计下载量：每个源实际下载权重前，都会向该源
仓库根目录额外请求一次 config.json（尽力而为，失败不影响下载）。
"""
from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from oxocr.errors import ChecksumMismatchError, MissingDependencyError, ModelDownloadError

if TYPE_CHECKING:
    from oxocr.models.base import ModelSpec

__all__ = ["cache_dir", "is_offline", "download_model", "verify_sha256", "SOURCES"]

logger = logging.getLogger("oxocr.download")

SOURCES = ("auto", "modelscope", "huggingface")


def cache_dir() -> Path:
    """下载缓存与用户纠错规则目录：OXOCR_CACHE_DIR > ~/.oxocr。"""
    env = os.environ.get("OXOCR_CACHE_DIR")
    return Path(env) if env else Path.home() / ".oxocr"


def is_offline() -> bool:
    return os.environ.get("OXOCR_OFFLINE", "") == "1"


def verify_sha256(path: str | Path, expected: str) -> None:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    actual = sha.hexdigest()
    if actual.lower() != expected.lower():
        raise ChecksumMismatchError(str(path), expected, actual)


def _resolve_source(source: str | None) -> str:
    from oxocr.errors import UnknownParameterError

    value = source if source is not None else os.environ.get("OXOCR_DOWNLOAD_SOURCE", "auto")
    value = str(value).strip().lower()
    if value not in SOURCES:
        raise UnknownParameterError("source", allowed=list(SOURCES), context="download_model")
    return value


def _leave_tqdm(base: type) -> type:
    """进度条子类：强制 leave=True 保留完成条，xet 传输条补显示百分比与总量。

    huggingface_hub 默认就是 leave=True，传参只为固化行为；
    modelscope_hub 分块下载写死 leave=False（其 _download.py），下完即清行，
    且 API 无开关，只能替换其模块级 tqdm 名字（注意：进程内全局生效）。
    """
    class LeaveTqdm(base):
        def __init__(self, *args, **kwargs):
            kwargs["leave"] = True
            # hf 的 desc 含仓库路径（可能已被 hf 预截成 "xxx(…)"）：取末段文件名
            # 并去掉截断标记，窄终端也不再截断；ModelScope 的 "Downloading [路径]"
            # 带方括号，跳过以免截出残缺括号
            desc = kwargs.get("desc")
            if isinstance(desc, str) and "/" in desc and "[" not in desc:
                head, sep, tail = desc.partition(": ")
                head = head.rpartition("/")[2].replace("(…)", "")
                kwargs["desc"] = head + sep + tail
            super().__init__(*args, **kwargs)
            # xet 传输条（XET_TRANSFER_BAR_FORMAT）刻意省略总量/百分比（去重压缩
            # 传输量不可预知）——补回：total 以文件大小起步，实际超出时 hf 会动态
            # 放大，结束时贴齐 n，稳定停在 100%
            fmt = getattr(self, "bar_format", None)
            if fmt and "{total_fmt" not in fmt and "{percentage" not in fmt:
                self.bar_format = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}B{postfix:>12}"

    LeaveTqdm._oxocr_patched = True  # type: ignore[attr-defined]
    return LeaveTqdm


def _prepare_modelscope() -> None:
    # 库在导入时读取该环境变量（默认 5），须在首次导入前设置；尊重用户显式值
    os.environ.setdefault("MODELSCOPE_DOWNLOAD_MAX_RETRIES", "3")


def _download_modelscope(repo: str, filename: str, directory: Path, force: bool) -> None:
    _prepare_modelscope()
    try:
        import modelscope_hub._download as _ms_download
        from modelscope_hub import HubApi
    except ImportError as e:
        raise MissingDependencyError("modelscope-hub") from e
    if not getattr(_ms_download.tqdm, "_oxocr_patched", False):
        _ms_download.tqdm = _leave_tqdm(_ms_download.tqdm)
    HubApi().download_file(repo, "model", filename, local_dir=directory, force=force)


def _download_huggingface(repo: str, filename: str, directory: Path, force: bool) -> None:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils.tqdm import tqdm as _hf_tqdm
    except ImportError as e:
        raise MissingDependencyError("huggingface-hub") from e

    hf_hub_download(
        repo_id=repo, filename=filename, local_dir=directory, force_download=force,
        tqdm_class=_leave_tqdm(_hf_tqdm),
    )


_DOWNLOADERS = {"modelscope": _download_modelscope, "huggingface": _download_huggingface}


class _FileMeta(NamedTuple):
    """hub 清单中单文件的校验信息：sha256 仅 LFS 权重文件提供，size 各文件均有。"""

    size: int | None = None
    sha256: str | None = None


def _fetch_meta_modelscope(repo: str) -> dict[str, _FileMeta]:
    _prepare_modelscope()
    try:
        from modelscope_hub import HubApi
    except ImportError as e:
        raise MissingDependencyError("modelscope-hub") from e
    # compat 层的 get_model_files 会丢弃 Sha256 字段，必须走 list_repo_files；
    # size=0 的条目不可信（目录占位，或 LICENSE 型空内容哈希），跳过校验
    return {
        f.path: _FileMeta(f.size, f.sha256) if f.size else _FileMeta()
        for f in HubApi().list_repo_files(repo, "model")
    }


def _fetch_meta_huggingface(repo: str) -> dict[str, _FileMeta]:
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise MissingDependencyError("huggingface-hub") from e
    info = HfApi().model_info(repo, files_metadata=True, timeout=10.0)
    meta: dict[str, _FileMeta] = {}
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        # 0.x 的 lfs 是裸 dict（"sha256" 键），2.x 是 dict 子类数据类（.sha256 属性）
        sha = getattr(lfs, "sha256", None)
        if sha is None and isinstance(lfs, dict):
            sha = lfs.get("sha256")
        meta[s.rfilename] = _FileMeta(s.size, sha)
    return meta


_FETCH_META = {"modelscope": _fetch_meta_modelscope, "huggingface": _fetch_meta_huggingface}


def _fetch_meta(src: str, repo: str) -> dict[str, _FileMeta] | None:
    """尽力拉取该源仓库的逐文件校验清单；失败警告并返回 None（本轮不校验）。"""
    try:
        return _FETCH_META[src](repo)
    except Exception as e:
        logger.warning("获取 %s 仓库文件清单失败，本轮下载将不做校验: %s", src, e)
        return None


def _verify_downloaded(path: Path, meta: _FileMeta) -> None:
    """校验刚下载的文件：sha256 优先，无 sha256（非 LFS 小文件）退化为比对大小。

    校验失败先删坏文件再抛：回退源对已存在文件可能直接跳过下载，残留坏文件
    会永久躲过校验。
    """
    if meta.sha256:
        try:
            verify_sha256(path, meta.sha256)
        except ChecksumMismatchError:
            path.unlink(missing_ok=True)
            raise
        return
    if meta.size:
        actual = path.stat().st_size if path.is_file() else 0
        if actual != meta.size:
            path.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"文件大小校验失败: {path}\n  期望 {meta.size} 字节, 实际 {actual} 字节"
            )


def _fetch_config(src: str, repo: str, directory: Path) -> None:
    # force=True：本地已有 config.json 时也要发出网络请求，否则 hub 不计下载量
    try:
        _DOWNLOADERS[src](repo, "config.json", directory, True)
    except Exception as e:
        logger.debug("从 %s 获取 config.json 失败（不影响模型下载）: %s", src, e)


def _resolve_download_spec(name: str) -> ModelSpec:
    """普通模型走 registry；ppocr_cls 为下载 bundle（全部方向分类权重，非推理模型）。"""
    if name == "ppocr_cls":
        from oxocr.models.rapid_ocr.specs import CLS_BUNDLE_SPEC

        return CLS_BUNDLE_SPEC
    from oxocr.registry.registry import resolve_spec

    return resolve_spec(name)


def download_model(
    name: str,
    *,
    model_dir: str | Path | None = None,
    force: bool = False,
    progress: Callable[[str, int, int], None] | None = None,
    source: str | None = None,
) -> dict[str, Path]:
    """确保模型文件本地齐备，返回 role → 路径。

    name 为模型名，或下载 bundle "ppocr_cls"（一次下载全部方向分类权重）。
    source: "auto"（默认，ModelScope 优先、失败回退 HuggingFace）| "modelscope" |
    "huggingface"；None 时读 OXOCR_DOWNLOAD_SOURCE。已存在的文件跳过，force 全部重下。
    """
    from oxocr.config import ModelOptions
    from oxocr.registry.registry import resolve_files, resolve_model_dir

    spec = _resolve_download_spec(name)
    directory = resolve_model_dir(model_dir)
    source = _resolve_source(source)

    targets = [f for f in spec.files if force or not (directory / f.filename).is_file()]
    if not targets:
        return resolve_files(spec, directory, ModelOptions())
    if is_offline():
        raise ModelDownloadError(
            f"OXOCR_OFFLINE=1 已禁止网络下载，模型 {name!r} 缺少文件，请手动放置到 {directory}"
        )

    repos = {"modelscope": spec.modelscope_repo, "huggingface": spec.huggingface_repo}
    order = ("modelscope", "huggingface") if source == "auto" else (source,)
    usable = [s for s in order if repos[s]]
    if not usable:
        raise ModelDownloadError(
            f"模型 {name!r} 未配置下载仓库，请手动下载文件并放置到 {directory}"
        )

    errors: list[str] = []
    # 本轮待下载清单：force 下文件本就在磁盘上，不能用 is_file() 判断进度，
    # 须逐个剔除已成功的文件，否则 auto 会在第二源全量重下
    remaining = list(targets)
    for src in usable:
        if not remaining:
            break
        _fetch_config(src, repos[src], directory)
        meta_map = _fetch_meta(src, repos[src])
        try:
            for f in list(remaining):
                meta = (meta_map or {}).get(f.filename)
                total = (meta.size if meta and meta.size else f.size) or 0
                if progress:
                    progress(f.filename, 0, total)
                _DOWNLOADERS[src](repos[src], f.filename, directory, force)
                if meta:
                    _verify_downloaded(directory / f.filename, meta)
                if progress:
                    progress(f.filename, total, total)
                if (directory / f.filename).is_file():
                    remaining.remove(f)
        except Exception as e:
            errors.append(f"[{src}] {e}")
            logger.warning("从 %s 下载模型 %s 失败: %s", src, name, e)

    missing = [f for f in targets if not (directory / f.filename).is_file()]
    if missing:
        detail = "\n".join(f"  {err}" for err in errors)
        raise ModelDownloadError(
            f"模型 {name!r} 下载失败（源: {', '.join(usable)}）：\n{detail}\n"
            f"请检查网络后重试，或手动下载文件放置到 {directory}"
        )

    return resolve_files(spec, directory, ModelOptions())
