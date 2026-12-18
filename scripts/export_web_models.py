"""CLI entrypoint to export trained checkpoints into web/public/models/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.export_onnx import export_web_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AlphaZero checkpoints to ONNX for Web UI")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="web/public/models")
    args = parser.parse_args()

    manifest = export_web_bundle(args.checkpoint_dir, args.out_dir)
    print(f"=== Exported {len(manifest)} ONNX models to {args.out_dir} ===")
    for item in manifest:
        print(
            f"  - {item['label']:24s} | {item['file']:20s} | {item['size_kb']:6.1f} KB | "
            f"Elo {item['elo']:6.1f} | parity: policy={item['max_policy_diff']:.1e}, value={item['max_value_diff']:.1e}"
        )


if __name__ == "__main__":
    main()