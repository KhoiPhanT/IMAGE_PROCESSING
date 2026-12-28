"""Evaluate a checkpoint on labeled frames using one-to-one IoU matching."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.detector import Detector, use_yolov5

IOU_LEVELS = np.linspace(0.50, 0.95, 10)


def annotations(path, width, height):
    boxes = []
    for line in path.read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append(((cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height))
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def overlaps(box, targets):
    minimum = np.maximum(box[:2], targets[:, :2])
    maximum = np.minimum(box[2:], targets[:, 2:])
    intersection = np.maximum(maximum - minimum, 0).prod(axis=1)
    union = np.prod(box[2:] - box[:2]) + (targets[:, 2:] - targets[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def matches(predicted, targets, threshold):
    assigned = set()
    correct = np.zeros(len(predicted), dtype=bool)
    ious = np.zeros(len(predicted))
    for idx, box in enumerate(predicted):
        scores = overlaps(box, targets)
        if assigned:
            scores[list(assigned)] = -1
        if len(scores) and scores.max() >= threshold:
            target = int(scores.argmax())
            assigned.add(target)
            correct[idx], ious[idx] = True, scores[target]
    return correct, ious


def run(args):
    use_yolov5()
    from utils.metrics import ap_per_class

    model = Detector(args.weights, args.size)
    frames = []
    all_confidence, all_correct, all_ious = [], [], []
    times = []
    label_count = 0
    manifest = args.dataset / "manifest.csv"
    with manifest.open() as handle:
        records = [row for row in csv.DictReader(handle) if row["split"] == args.split]
    if not records:
        raise ValueError(f"No matching images for {args.split}")
    for row in records:
        path = args.dataset / row["image"]
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        targets = annotations(args.dataset / "labels" / args.split / f"{path.stem}.txt", width, height)
        start = perf_counter()
        result = model.predict(image, confidence=0.001, equalize=args.equalize, brightness=args.brightness)
        times.append(perf_counter() - start)
        result.sort(key=lambda item: item["confidence"], reverse=True)
        predicted = np.asarray([item["xyxy"] for item in result], dtype=float).reshape(-1, 4)
        conf = np.asarray([item["confidence"] for item in result])
        match_at_levels = [matches(predicted, targets, level) for level in IOU_LEVELS]
        correct = np.column_stack([pair[0] for pair in match_at_levels])
        ious = match_at_levels[0][1]
        all_confidence.extend(conf)
        all_correct.extend(correct.tolist())
        all_ious.extend(ious)
        label_count += len(targets)
        frames.append(dict(image=row["image"], ground_truth=targets.tolist(), predictions=result,
                           matched_at_iou_50=correct[:, 0].tolist()))
    confidence = np.asarray(all_confidence)
    tp_flags = np.asarray(all_correct, dtype=bool).reshape(-1, len(IOU_LEVELS))
    ious = np.asarray(all_ious)
    map50 = mean_ap = 0.0
    if label_count and len(confidence):
        _, _, _, _, _, ap, _ = ap_per_class(tp_flags, confidence, np.zeros(len(confidence)), np.zeros(label_count), names={0: "car"})
        if len(ap):
            map50, mean_ap = float(ap[0, 0]), float(ap[0].mean())

    def operating_point(threshold):
        active = confidence >= threshold
        tp = int(np.count_nonzero(tp_flags[active, 0]))
        fp = int(active.sum()) - tp
        fn = label_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / label_count if label_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        matched = ious[active & tp_flags[:, 0]]
        return dict(confidence=threshold, tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                    mean_matched_iou=float(matched.mean()) if len(matched) else None)

    grid = [operating_point(value / 100) for value in range(20, 61, 5)] if args.split == "val" else []
    presence_correct = sum(
        bool(frame["ground_truth"]) == any(item["confidence"] >= 0.25 for item in frame["predictions"])
        for frame in frames
    )
    summary = dict(weights=str(args.weights), split=args.split, images=len(frames), boxes=label_count, size=args.size,
                   equalize=args.equalize, brightness=args.brightness, map50=map50, map50_95=mean_ap,
                   accuracy_presence_at_025=presence_correct / len(frames),
                   median_seconds=float(np.median(times[1:] or times)), **operating_point(args.confidence))
    if grid:
        summary["validation_grid"] = grid
        summary["recommended_confidence"] = max(grid, key=lambda result: (result["f1"], result["confidence"]))["confidence"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, frames=frames), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/car"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--equalize", action="store_true")
    parser.add_argument("--brightness", type=float, default=1.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
