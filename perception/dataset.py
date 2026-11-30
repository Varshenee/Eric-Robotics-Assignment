import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


CLASSES = ("cone", "barrier", "stop sign")
SPLITS = ("train", "val", "test")
CLASS_ALIASES = {"traffic cone": "cone", "barricade": "barrier", "stop": "stop sign"}
MANIFEST_FIELDS = (
    "source", "image", "group", "split", "width", "height", "class", "x1", "y1", "x2", "y2",
)


@dataclass(frozen=True)
class Sample:
    source: str
    image: Path
    group: str
    split: str
    width: int
    height: int
    boxes: tuple


def normalize_name(name):
    clean = " ".join(name.lower().replace("_", " ").replace("-", " ").split())
    return CLASS_ALIASES.get(clean, clean)


def read_manifest(path):
    path = Path(path).resolve()
    rows_by_image = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(MANIFEST_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            rows_by_image[(path.parent / row["image"]).resolve()].append(row)
    for image, rows in rows_by_image.items():
        first = rows[0]
        metadata = ("source", "group", "split", "width", "height")
        if any(any(row[k] != first[k] for k in metadata) for row in rows):
            raise ValueError(f"Inconsistent image metadata for {image}")
        boxes = []
        for row in rows:
            name = normalize_name(row["class"])
            coords = [row[k] for k in ("x1", "y1", "x2", "y2")]
            if not name and len(rows) == 1 and not any(coords):
                continue
            if name not in CLASSES:
                raise ValueError(f"Unrecognized class {row['class']!r} in {image}")
            boxes.append((name, *map(float, coords)))
        yield Sample(first["source"], image, first["group"], first["split"],
                     int(first["width"]), int(first["height"]), tuple(boxes))


def yolo_box(box, width, height):
    name, left, top, right, bottom = box
    if width <= 0 or height <= 0 or any(
        not math.isfinite(value) for value in (left, top, right, bottom)
    ):
        raise ValueError(f"Invalid dimensions for {box}")
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if left >= right or top >= bottom:
        raise ValueError(f"Invalid box {box} for a {width}×{height} image")
    return (
        CLASSES.index(name), (left + right) / (2 * width), (top + bottom) / (2 * height),
        (right - left) / width, (bottom - top) / height,
    )


def build_dataset(samples, output, *, require_bdd=True):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    split_counts = {split: Counter() for split in SPLITS}
    source_counts = {split: Counter() for split in SPLITS}
    groups = {}
    hashes = set()
    index = []

    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "dataset"
        for split in SPLITS:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for sample in samples:
            source, image, group, split, width, height, boxes = (
                sample.source, sample.image, sample.group, sample.split,
                sample.width, sample.height, sample.boxes,
            )
            if split not in SPLITS or not source or not group:
                raise ValueError(f"Invalid source, group or split for {image}")
            if not image.is_file() or image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise ValueError(f"Expected an existing JPEG or PNG: {image}")
            key = (source, group)
            if groups.setdefault(key, split) != split:
                raise ValueError(f"Capture group crosses dataset splits: {key}")
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate image content: {image}")
            hashes.add(digest)
            lines = []
            unique_lines = set()
            for box in boxes:
                class_id, *coords = yolo_box(box, width, height)
                line = f"{class_id} " + " ".join(f"{value:.8f}" for value in coords)
                if line in unique_lines:
                    continue
                unique_lines.add(line)
                lines.append(line)
                split_counts[split][box[0]] += 1
            target = root / "images" / split / f"{digest[:20]}{image.suffix.lower()}"
            shutil.copyfile(image, target)
            label_file = root / "labels" / split / f"{target.stem}.txt"
            label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            source_counts[split][source] += 1
            index.append({"image": target.relative_to(root).as_posix(), "original": image.name,
                          "split": split, "source": source, "group": group,
                          "sha256": digest, "boxes": len(lines)})
        for split, counts in split_counts.items():
            missing = sorted(set(CLASSES) - counts.keys())
            if missing:
                raise ValueError(f"{split} needs a labeled example of every class. Missing: {missing}")
        if require_bdd and not any(counts["bdd100k"] for counts in source_counts.values()):
            raise ValueError("The assignment dataset needs reviewed BDD100K images")

        yaml = ["path: " + json.dumps(output.as_posix())]
        yaml.extend(f"{split}: images/{split}" for split in SPLITS)
        yaml.append("names:")
        yaml.extend(f"  {i}: {name}" for i, name in enumerate(CLASSES))
        (root / "dataset.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        report = {"images": source_counts, "boxes": split_counts}
        (root / "dataset_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        root.rename(output)
    return report
