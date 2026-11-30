"""Select and stage reproducible BDD100K, ROADWork, and COCO experiment splits."""

import argparse
import csv
import hashlib
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from perception.dataset import CLASSES, MANIFEST_FIELDS, Sample, build_dataset, normalize_name
from scripts.fetch_samples import ROADWORK, RemoteZipFile, fetch_entry, request, write_download


def load_json_member(archive, member):
    with zipfile.ZipFile(archive) as source, source.open(member) as file:
        return json.load(file)


def samples(document, folder, source, split, group_key):
    names = {cat["id"]: normalize_name(cat["name"]) for cat in document["categories"]}
    image_boxes = {}
    crowd_images = set()
    for box in document["annotations"]:
        name = names[box["category_id"]]
        if name not in CLASSES:
            continue
        if box.get("iscrowd", False):
            crowd_images.add(box["image_id"])
            continue
        x, y, width, height = box["bbox"]
        if width > 0 and height > 0:
            image_boxes.setdefault(box["image_id"], []).append((name, x, y, x + width, y + height))
    for image in document["images"]:
        if image["id"] in crowd_images or image["id"] not in image_boxes:
            continue
        path = folder / Path(image["file_name"]).name
        yield Sample(source, path, group_key(path.stem), split, image["width"], image["height"],
                     tuple(image_boxes[image["id"]]))


def stable_bucket(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 100


def bdd_samples(raw):
    label = json.loads((raw / "bdd-labels" / "instances_default.json").read_text(encoding="utf-8"))
    selected = []
    with zipfile.ZipFile(raw / "discovered_images.zip") as archive:
        for sample in samples(label, raw / "bdd100k", "bdd100k", "train", str):
            bucket = stable_bucket(sample.group)
            split = "train" if bucket < 74 else "val" if bucket < 87 else "test"
            selected.append(replace(sample, split=split))
            if not sample.image.is_file():
                write_download(sample.image, archive.read(f"bdd100k/{sample.image.name}"))
    return selected


def roadwork_samples(raw, train_limit, heldout_limit):
    def group_key(stem):
        return stem.split("_", 1)[0] if stem.startswith("pgh") else stem.rsplit("_", 1)[0]

    archive = raw / "roadwork_annotations.zip"
    val = load_json_member(archive, "annotations/instances_val_gps_split.json")
    train = load_json_member(archive, "annotations/instances_train_gps_split.json")
    folder = raw / "roadwork"
    val_candidates = list(samples(val, folder, "roadwork", "val", group_key))
    val_groups = {sample.group for sample in val_candidates}
    train_candidates = [s for s in samples(train, folder, "roadwork", "train", group_key)
                        if s.group not in val_groups]
    heldout = {
        "val": [s for s in val_candidates if stable_bucket(s.group) < 50],
        "test": [s for s in val_candidates if stable_bucket(s.group) >= 50],
    }
    return (
        balanced_pick(train_candidates, train_limit, 81)
        + balanced_pick(heldout["val"], heldout_limit, 82)
        + [replace(s, split="test") for s in balanced_pick(heldout["test"], heldout_limit, 83)]
    )


def balanced_pick(candidates, limit, seed):
    generator = random.Random(seed)
    generator.shuffle(candidates)
    # Alternate positive classes and prefer a new sequence before taking another frame from it.
    selected = []
    used_groups = set()
    used_paths = set()
    for unique_groups in (True, False):
        while len(selected) < limit:
            before = len(selected)
            for name in ("cone", "barrier"):
                found = next((s for s in candidates if s.image not in used_paths
                              and (not unique_groups or s.group not in used_groups)
                              and any(box[0] == name for box in s.boxes)), None)
                if found:
                    selected.append(found)
                    used_groups.add(found.group)
                    used_paths.add(found.image)
                if len(selected) == limit:
                    break
            if len(selected) == before:
                break
    return selected


def coco_samples(raw, train_limit):
    archive = raw / "coco_annotations.zip"
    result = []
    for original_split in ("train", "val"):
        compact = raw / "coco2017labels.zip"
        if original_split == "train" and compact.is_file():
            result.extend(compact_coco_train(compact, raw / "coco-train", train_limit))
            continue
        filename = f"instances_{original_split}2017.json"
        direct = raw / filename
        if direct.is_file():
            with direct.open(encoding="utf-8") as file:
                document = json.load(file)
        else:
            document = load_json_member(archive, f"annotations/{filename}")
        document["categories"] = [c for c in document["categories"] if c["name"] == "stop sign"]
        stop_id = document["categories"][0]["id"]
        document["annotations"] = [a for a in document["annotations"] if a["category_id"] == stop_id]
        selected = list(samples(document, raw / f"coco-{original_split}", "coco", original_split, str))
        if original_split == "train":
            random.Random(84).shuffle(selected)
            selected = selected[:train_limit]
        else:
            selected = [replace(s, split="test") if stable_bucket(s.group) >= 50 else s for s in selected]
        result.extend(selected)
    return result


def compact_coco_train(archive, folder, limit):
    with zipfile.ZipFile(archive) as labels:
        files = sorted(name for name in labels.namelist()
                       if name.startswith("coco/labels/train2017/") and name.endswith(".txt"))
        random.Random(84).shuffle(files)
        count = 0
        for name in files:
            if count >= limit:
                break
            boxes = []
            for line in labels.read(name).decode().splitlines():
                category, x, y, width, height = line.split()
                if category == "11":  # COCO's zero-based YOLO class index for stop sign.
                    x, y, width, height = map(float, (x, y, width, height))
                    boxes.append(("stop sign", x - width / 2, y - height / 2,
                                  x + width / 2, y + height / 2))
            if boxes:
                stem = Path(name).stem
                count += 1
                yield Sample("coco", folder / f"{stem}.jpg", stem, "train", 1, 1, tuple(boxes))


def resolve_normalized_sample(sample):
    if (sample.width, sample.height) != (1, 1):
        return sample
    from PIL import Image

    with Image.open(sample.image) as image:
        width, height = image.size
    boxes = tuple((name, x1 * width, y1 * height, x2 * width, y2 * height)
                  for name, x1, y1, x2, y2 in sample.boxes)
    return replace(sample, width=width, height=height, boxes=boxes)


def fetch_roadwork(selected, workers):
    missing = [s for s in selected if not s.image.is_file()]
    if not missing:
        return
    url = f"{ROADWORK}/images.zip"
    with zipfile.ZipFile(RemoteZipFile(url)) as archive:
        members = {Path(i.filename).name: i for i in archive.infolist() if not i.is_dir()}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, _ in enumerate(pool.map(
                lambda s: fetch_entry(url, members[s.image.name], s.image), missing,
            ), 1):
                if index % 25 == 0 or index == len(missing):
                    print(f"Downloaded {index}/{len(missing)} ROADWork images", flush=True)


def fetch_coco(selected, workers):
    def download(sample):
        target = sample.image
        if target.is_file():
            return
        split = target.parent.name.removeprefix("coco-")
        url = f"https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{target.name}"
        image, _ = request(url)
        write_download(target, image)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(download, selected), 1):
            if index % 25 == 0 or index == len(selected):
                print(f"Prepared {index}/{len(selected)} COCO images", flush=True)


def write_manifest(path, selected):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(MANIFEST_FIELDS)
        for s in selected:
            for box in s.boxes:
                writer.writerow((s.source, s.image.relative_to(path.parent).as_posix(),
                                 s.group, s.split, s.width, s.height, *box))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/assignment"))
    parser.add_argument("--roadwork-train", type=int, default=300)
    parser.add_argument("--roadwork-heldout", type=int, default=40)
    parser.add_argument("--coco-train", type=int, default=180)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--stage", choices=("roadwork", "coco", "all"), default="all")
    args = parser.parse_args()
    if min(args.roadwork_train, args.roadwork_heldout, args.coco_train) < 0 or args.workers < 1:
        parser.error("Image limits must be nonnegative and the worker count positive")
    raw = args.raw.resolve()
    if args.stage == "roadwork":
        roadwork = roadwork_samples(raw, args.roadwork_train, args.roadwork_heldout)
        print(f"Selected {len(roadwork)} ROADWork images", flush=True)
        fetch_roadwork(roadwork, args.workers)
        return
    if args.stage == "coco":
        coco = coco_samples(raw, args.coco_train)
        print(f"Selected {len(coco)} COCO images", flush=True)
        fetch_coco(coco, args.workers)
        return
    bdd = bdd_samples(raw)
    roadwork = roadwork_samples(raw, args.roadwork_train, args.roadwork_heldout)
    coco = coco_samples(raw, args.coco_train)
    print(f"Selected {len(bdd)} BDD100K, {len(roadwork)} ROADWork and {len(coco)} COCO images", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        roadwork_job = pool.submit(fetch_roadwork, roadwork, args.workers)
        coco_job = pool.submit(fetch_coco, coco, args.workers)
        roadwork_job.result()
        coco_job.result()
    selected = bdd + roadwork + [resolve_normalized_sample(s) for s in coco]
    write_manifest(raw / "experiment_manifest.csv", selected)
    print(json.dumps(build_dataset(selected, args.output), indent=2))


if __name__ == "__main__":
    main()
