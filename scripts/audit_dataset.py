"""Audit split isolation, YOLO labels and a contact sheet per split."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


def audit(dataset, output):
    with (dataset / "manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Empty manifest")
    seen_groups, seen_sources, seen_hashes = {}, set(), set()
    sample = {split: [] for split in ("train", "val", "test")}
    negatives = Counter()
    dimensions = Counter()
    for row in rows:
        split, group = row["split"], row["group"]
        if seen_groups.setdefault(group, split) != split:
            raise ValueError(f"Group leaked across splits: {group}")
        path = dataset / row["image"]
        digest = sha256(path.read_bytes()).digest()
        if digest in seen_hashes or row["source"] in seen_sources:
            raise ValueError(f"Duplicate image: {path}")
        seen_hashes.add(digest)
        seen_sources.add(row["source"])
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (int(row["height"]), int(row["width"])):
            raise ValueError(f"Invalid image or dimensions: {path}")
        height, width = image.shape[:2]
        dimensions[(width, height)] += 1
        labels = (dataset / "labels" / split / f"{path.stem}.txt").read_text().splitlines()
        if len(labels) != int(row["boxes"]):
            raise ValueError(f"Manifest box count mismatch: {path}")
        negatives[split] += not labels
        keep = len(sample[split]) < 10 or (not labels and not any(x[0] for x in sample[split]))
        if not keep:
            for label in labels:
                validate(label, path)
            continue
        for label in labels:
            x, y, w, h = validate(label, path)
            first = (round((x-w/2)*width), round((y-h/2)*height))
            second = (round((x+w/2)*width), round((y+h/2)*height))
            cv2.rectangle(image, first, second, (0, 210, 0), 2)
        thumb = cv2.resize(image, (288, 162), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, path.stem, (6, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        item = (not labels, thumb)
        if len(sample[split]) < 10:
            sample[split].append(item)
        else:
            sample[split][-1] = item
    output.mkdir(parents=True, exist_ok=True)
    for split, images in sample.items():
        cells = [item[1] for item in images]
        if len(cells) == 10:
            cv2.imwrite(str(output / f"{split}_label_audit.jpg"),
                        np.vstack([np.hstack(cells[i:i+2]) for i in range(0, 10, 2)]))
    print(f"Audited {len(rows)} images; dimensions {dict(dimensions)}; negatives {dict(negatives)}.")


def validate(label, path):
    cls, x, y, w, h = map(float, label.split())
    if not (cls == 0 and w > 0 and h > 0 and
            x-w/2 >= -1e-7 and y-h/2 >= -1e-7 and x+w/2 <= 1+1e-7 and y+h/2 <= 1+1e-7):
        raise ValueError(f"Invalid YOLO box: {path}: {label}")
    return x, y, w, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/audit"))
    args = parser.parse_args()
    audit(args.dataset, args.output)
