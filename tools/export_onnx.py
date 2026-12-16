"""Chuyển các mô hình PaddleOCR đang dùng sang ONNX, lưu vào models/<tên>/.

Cần chạy bằng Python có paddle2onnx hoạt động (Windows: Python 3.12 + paddlepaddle 3.2.2 + paddle2onnx 2.1.0;
paddle2onnx 2.1.0 không chạy với paddle 3.3.x vì thiếu các hàm pir:: được export).

    <python312> tools/export_onnx.py
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

MODELS = ["PP-OCRv6_medium_det", "PP-OCRv6_medium_rec", "PP-LCNet_x1_0_textline_ori"]
ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / ".paddlex" / "official_models"))
    ap.add_argument("--dst", default=str(ROOT / "models"))
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()

    for name in a.models:
        src, dst = Path(a.src) / name, Path(a.dst) / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("inference.yml", "config.json"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        cmd = [sys.executable, "-m", "paddle2onnx.command",
               "--model_dir", str(src), "--model_filename", "inference.json",
               "--params_filename", "inference.pdiparams",
               "--save_file", str(dst / "inference.onnx"), "--opset_version", str(a.opset)]
        print(">>", name, flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        print("   ", "\n    ".join(tail))
        if r.returncode or not (dst / "inference.onnx").exists():
            sys.exit(f"Chuyển {name} thất bại")
        print(f"    -> {dst / 'inference.onnx'} ({(dst / 'inference.onnx').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
