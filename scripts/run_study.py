"""Compare two completed training runs, lock validation choices and evaluate test."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano", type=Path, default=Path("runs/yolov5n"))
    parser.add_argument("--small", type=Path, default=Path("runs/yolov5s"))
    parser.add_argument("--dataset", type=Path, default=Path("data/car"))
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("runs/study"))
    parser.add_argument("--demo-dir", type=Path, default=Path("weights"),
                        help="Directory for demo.pt and demo.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"n": args.nano, "s": args.small}

    def evaluate(weight, name, split="val", confidence=0.25, equalize=False, brightness=1.0):
        output = args.output / f"{name}-{split}.json"
        cmd = [sys.executable, "-m", "scripts.evaluate", str(weight), "--dataset", str(args.dataset),
               "--split", split, "--size", str(args.size), "--confidence", str(confidence),
               "--brightness", str(brightness), "--output", str(output)]
        subprocess.run(cmd + (["--equalize"] if equalize else []), check=True)
        return json.loads(output.read_text())["summary"]

    weights = {key: value / "weights/best.pt" for key, value in runs.items()}
    validation = {key: evaluate(weight, key) for key, weight in weights.items()}
    n, s = validation["n"], validation["s"]
    selected = "n" if n["map50_95"] >= s["map50_95"] or (
        s["map50_95"] - n["map50_95"] <= 0.02 and n["median_seconds"] < s["median_seconds"]
    ) else "s"
    equalized = evaluate(weights[selected], f"{selected}-equal", equalize=True)
    use_equalize = equalized["map50_95"] > validation[selected]["map50_95"]
    operating = equalized if use_equalize else validation[selected]
    confidence = operating["recommended_confidence"]
    selection = dict(model=selected, weights=str(weights[selected]), size=args.size,
                     confidence=confidence, equalize=use_equalize, validation=validation,
                     equalized_validation=equalized)
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    test = {key: evaluate(weight, key, "test", confidence) for key, weight in weights.items()}
    test[f"{selected}-equal"] = evaluate(weights[selected], f"{selected}-equal", "test", confidence, True)
    test[f"{selected}-dark"] = evaluate(weights[selected], f"{selected}-dark", "test", confidence, use_equalize, 0.6)
    (args.output / "test-summary.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    for key, path in runs.items():
        with (path / "results.csv").open() as handle:
            results = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        checkpoints = {int(path.stem[5:]) + 1: path for path in (path / "weights").glob("epoch*.pt")}
        checkpoints[len(results)] = path / "weights/last.pt"
        history = []
        for epoch, checkpoint in sorted(checkpoints.items()):
            summary = evaluate(checkpoint, f"{key}-epoch{epoch}")
            history.append((epoch, summary["accuracy_presence_at_025"]))
        plots(key, results, history, args.output)
    args.demo_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights[selected], args.demo_dir / "demo.pt")
    demo_config = {key: selection[key] for key in ("confidence", "equalize", "size")}
    (args.demo_dir / "demo.json").write_text(json.dumps(demo_config, indent=2), encoding="utf-8")
    print("Selection saved:", selected, confidence, use_equalize)


def plots(key, results, accuracy, output):
    epoch = [row["epoch"] + 1 for row in results]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for loss in ("box_loss", "obj_loss"):
        for part in ("train", "val"):
            name = f"{part}/{loss}"
            axes[0].plot(epoch, [row[name] for row in results], marker=".", label=name)
    axes[0].set_title("Train and validation loss")
    axes[0].legend(fontsize=7)
    for metric in ("metrics/mAP_0.5", "metrics/mAP_0.5:0.95"):
        axes[1].plot(epoch, [row[metric] for row in results], marker=".", label=metric.split("/")[1])
    axes[1].set_title("Validation mAP")
    axes[1].legend(fontsize=8)
    if accuracy:
        ticks, scores = zip(*accuracy)
        axes[2].plot(ticks, scores, marker="o")
    axes[2].set_title("Car presence accuracy (val)")
    axes[2].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    fig.savefig(output / f"{key}-learning.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
