"""在线测试：模型下载 download_model。需联网。

运行：
    python download_model.py [MODEL] [--source auto|modelscope|huggingface] [--force]
    python download_model.py ppocrv6_tiny --force --source huggingface
MODEL 默认 ppocrv6_tiny；下载目录默认 test/models（与离线脚本共用）。
"""
from __future__ import annotations

import argparse
import sys

from _common import MODELS_DIR

DEFAULT_MODEL = "ppocrv6_tiny"


def main() -> int:
    parser = argparse.ArgumentParser(description="在线测试：模型下载")
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="模型名（默认 %(default)s）")
    parser.add_argument("--source", default=None, choices=("auto", "modelscope", "huggingface"))
    parser.add_argument("--force", action="store_true", help="本地已有文件也重新下载")
    parser.add_argument("--model-dir", default=str(MODELS_DIR), help="下载目录（默认 test/models）")
    args = parser.parse_args()

    import oxocr

    print(f"可用模型：{', '.join(m.name for m in oxocr.list_models())}")
    print(f"\n下载 {args.model} -> {args.model_dir}（source={args.source or 'auto'}）")
    try:
        # 不传 progress：spec 未配 size，自研回调只有 0/0，无信息量；
        # hub 库自带的原始进度条（HF tqdm 等）会直接打印，保持透传即可
        files = oxocr.download_model(
            args.model, model_dir=args.model_dir, force=args.force, source=args.source,
        )
    except Exception as e:
        print(f"下载失败：{e}", file=sys.stderr)
        return 1

    print("\n下载完成，文件校验：")
    ok = True
    for role, path in files.items():
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        print(f"  {role:8s} {path}  {'✓' if exists and size > 0 else '✗'} ({size} bytes)")
        ok = ok and exists and size > 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
