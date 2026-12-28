"""Train an official YOLOv5 v7.0 model with an explicit, repeatable recipe."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / ".vendor" / "yolov5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("yolov5n", "yolov5s"))
    parser.add_argument("--data", type=Path, default=ROOT / "data/car/car.yaml")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--name")
    args = parser.parse_args()
    weights = ROOT / "weights" / f"{args.model}.pt"
    if not weights.is_file() or not args.data.is_file():
        parser.error("Missing weights or dataset YAML. See README.md.")
    name = args.name or args.model
    if Path(name).name != name or name in (".", ".."):
        parser.error("--name must be one directory name")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    hyp = yaml.safe_load((VENDOR / "data/hyps/hyp.scratch-low.yaml").read_text())
    for key in ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                "flipud", "mosaic", "mixup", "copy_paste"):
        hyp[key] = 0.0
    hyp.update(lr0=0.01, fliplr=0.5)
    hyp_path = runs / f"{name}-hyp.yaml"
    hyp_path.write_text(yaml.safe_dump(hyp))
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    command = [
        sys.executable, str(VENDOR / "train.py"), "--weights", str(weights), "--data", str(args.data.resolve()),
        "--epochs", str(args.epochs), "--batch-size", str(args.batch), "--imgsz", str(args.size),
        "--device", args.device, "--workers", "0", "--seed", "42", "--optimizer", "SGD",
        "--hyp", str(hyp_path), "--project", str(runs), "--name", name, "--save-period", "2", "--noautoanchor", "--noplots",
    ]
    subprocess.run(command, cwd=VENDOR, env=env, check=True)


if __name__ == "__main__":
    main()
