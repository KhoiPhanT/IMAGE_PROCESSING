"""Build a reproducible single-class UA-DETRAC subset from the Kaggle ZIP."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
import yaml


# Conservative merges from contact sheets of the annotated sequences.
SCENE_ALIASES = {
    "2003": "2001", "2005": "2001", "2006": "2001", "6352": "2001",
    "3977": "3976", "3978": "3976", "4096": "3976",
    "3981": "3980", "3982": "3980",
    "4018": "4017",
    "4021": "4020", "4024": "4020", "6355": "4020", "6356": "4020",
    "4106": "4020", "4107": "4020",
    "4075": "4073",
}


def group_id(sequence):
    prefix = sequence.split("_")[1][:4]
    return SCENE_ALIASES.get(prefix, prefix)


@dataclass(frozen=True)
class Frame:
    source: str
    number: int
    boxes: tuple


def decode(blob):
    image = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid JPG in source archive")
    return image


def coordinates(box, width, height):
    left, top, w, h = (float(box.attrib[key]) for key in ("left", "top", "width", "height"))
    return (max(0, min(width, int(left))), max(0, min(height, int(top))),
            max(0, min(width, int(np.ceil(left + w)))),
            max(0, min(height, int(np.ceil(top + h)))))


def read_sequences(archive):
    images = defaultdict(dict)
    xml_files = []
    for name in archive.namelist():
        path = Path(name)
        if name.startswith("DETRAC-Images/") and path.suffix.lower() == ".jpg":
            images[path.parent.name][int(path.stem.removeprefix("img"))] = name
        elif name.startswith("DETRAC-Train-Annotations-XML/") and path.suffix == ".xml":
            xml_files.append(name)
    scenes = defaultdict(list)
    details = {}
    discarded = Counter()
    for name in sorted(xml_files):
        root = ET.fromstring(archive.read(name))
        sequence = root.attrib["name"]
        available = images[sequence]
        if not available:
            discarded["sequence_missing_images"] += 1
            continue
        height, width = decode(archive.read(next(iter(available.values())))).shape[:2]
        mask = np.zeros((height, width), np.uint8)
        for box in root.findall("./ignored_region/box"):
            x1, y1, x2, y2 = coordinates(box, width, height)
            mask[y1:y2, x1:x2] = 1
        details[sequence] = (width, height, mask)
        scene = group_id(sequence)
        for item in root.findall("frame"):
            number = int(item.attrib["num"])
            if number not in available:
                discarded["frame_missing_image"] += 1
                continue
            boxes = []
            for target in item.findall("./target_list/target"):
                attr = target.find("attribute")
                if attr is None or attr.get("vehicle_type") != "car":
                    continue
                x1, y1, x2, y2 = coordinates(target.find("box"), width, height)
                if x1 >= x2 or y1 >= y2:
                    discarded["invalid_car_box"] += 1
                    break
                if mask[y1:y2, x1:x2].mean() >= 0.25:
                    discarded["car_in_ignored_region"] += 1
                    break
                boxes.append((x1, y1, x2, y2))
            else:
                scenes[scene].append(Frame(available[number], number, tuple(boxes)))
    return scenes, details, discarded


def choose_frames(frames, count, negatives, rng):
    by_sequence = defaultdict(list)
    for frame in frames:
        by_sequence[Path(frame.source).parent.name].append(frame)
    pool = []
    for sequence_frames in by_sequence.values():
        previous = -100
        for frame in sequence_frames:
            if frame.number - previous >= 20:
                pool.append(frame)
                previous = frame.number
    empty = [frame for frame in pool if not frame.boxes]
    cars = [frame for frame in pool if frame.boxes]
    selected = rng.sample(empty, min(negatives, len(empty)))
    selected.extend(rng.sample(cars, min(count - len(selected), len(cars))))
    return selected


def build_splits(scenes, seed, counts):
    names = sorted(scenes)
    if len(names) < 16:
        raise ValueError(f"Need at least 16 scene groups, found {len(names)}")
    rng = Random(seed)
    sizes = (max(3, round(len(names) * 0.15)),) * 2
    best = None
    best_score = -1
    for _ in range(120):
        rng.shuffle(names)
        val_count, test_count = sizes
        groups = (names[val_count + test_count:], names[:val_count], names[val_count:val_count + test_count])
        selections = []
        for keys, count, n_empty in zip(groups, counts, (20, 10, 10)):
            # Give every selected scene a share before filling unused capacity.
            by_group = {key: choose_frames(scenes[key], count, n_empty, rng) for key in keys}
            negatives = [item for items in by_group.values() for item in items if not item.boxes]
            chosen = rng.sample(negatives, min(len(negatives), n_empty))
            candidates = [iter(item for item in by_group[key] if item.boxes) for key in keys]
            while len(chosen) < count:
                batch = [item for iterator in candidates if (item := next(iterator, None)) is not None]
                if not batch:
                    break
                chosen.extend(batch[:count - len(chosen)])
            selections.append(chosen)
        score = sum(min(sum(not x.boxes for x in selected), target) for selected, target in zip(selections, (20, 10, 10)))
        if all(len(selected) == count for selected, count in zip(selections, counts)) and score > best_score:
            best, best_score = selections, score
        if best_score == 40:
            return best
    if best is None:
        raise ValueError("No split reached the requested sizes. Reduce --counts or inspect scenes.")
    return best


def export(archive, selections, details, output, discarded, seed):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, frames in zip(("train", "val", "test"), selections):
        images = output / "images" / split
        labels = output / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            sequence = Path(frame.source).parent.name
            width, height, mask = details[sequence]
            image = decode(archive.read(frame.source))
            if image.shape[:2] != (height, width):
                raise ValueError(f"Unexpected dimensions for {frame.source}")
            image[mask != 0] = 114
            stem = f"{sequence}_{frame.number:05d}"
            if not cv2.imwrite(str(images / f"{stem}.jpg"), image):
                raise OSError(f"Cannot write {stem}")
            label = []
            for x1, y1, x2, y2 in frame.boxes:
                label.append(f"0 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
            (labels / f"{stem}.txt").write_text("\n".join(label) + ("\n" if label else ""), encoding="utf-8")
            rows.append(dict(split=split, group=group_id(sequence), sequence=sequence, frame=frame.number,
                             source=frame.source, image=f"images/{split}/{stem}.jpg", width=width, height=height, boxes=len(label)))
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {"path": str(output.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": ["car"], "nc": 1}
    (output / "car.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    summary = {"seed": seed, "excluded": dict(discarded), "splits": {}}
    for split in ("train", "val", "test"):
        items = [row for row in rows if row["split"] == split]
        summary["splits"][split] = {"images": len(items), "car_boxes": sum(x["boxes"] for x in items),
                                     "negative": sum(not x["boxes"] for x in items), "groups": sorted({x["group"] for x in items})}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/car"))
    parser.add_argument("--counts", type=int, nargs=3, default=(840, 180, 180))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.output / "images").exists():
        parser.error("Choose a new output folder to avoid mixing old and new splits")
    with ZipFile(args.archive) as archive:
        scenes, details, discarded = read_sequences(archive)
        print("Annotated scene groups:", sorted(scenes), flush=True)
        selections = build_splits(scenes, args.seed, args.counts)
        export(archive, selections, details, args.output, discarded, args.seed)


if __name__ == "__main__":
    main()
