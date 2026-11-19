"""Download a pinned TrashNet release, audit it, and write grouped split manifests."""
from __future__ import annotations
import csv
import hashlib
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "6fa2b878c6c1b4304b91109070ce0edf9279bb31"
BASE = f"https://raw.githubusercontent.com/garythung/trashnet/{COMMIT}"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXPECTED = dict(zip(CLASSES, [403, 501, 410, 594, 482, 137]))
EXPECTED_ARCHIVE_SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
SEED = 42
# Conservative heuristic: candidates may be false positives and need visual review.
PHASH_DISTANCE = 4
RAW = ROOT / "data/raw"
IMAGES = RAW / "dataset-resized"
OUT = ROOT / "data/processed"
REPORTS = ROOT / "data/reports"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def download(url, target):
    if target.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "TrashVision-setup"})
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    temporary.replace(target)

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

def contact_sheet(entries, target, columns=6):
    tile_w, tile_h = 180, 160
    sheet = Image.new("RGB", (columns * tile_w, ((len(entries) + columns - 1) // columns) * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (path, caption) in enumerate(entries):
        with Image.open(path) as image:
            thumb = ImageOps.contain(image.convert("RGB"), (tile_w, 125))
        x, y = (index % columns) * tile_w, (index // columns) * tile_h
        sheet.paste(thumb, (x + (tile_w - thumb.width) // 2, y))
        draw.text((x + 3, y + 127), caption, fill="black")
    sheet.save(target)

def main():
    for directory in (RAW, OUT, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
    archive = RAW / "trashnet-resized.zip"
    download(f"{BASE}/data/dataset-resized.zip", archive)
    download(f"{BASE}/LICENSE", RAW / "TRASHNET-LICENSE")
    download(f"{BASE}/README.md", RAW / "TRASHNET-README.md")
    archive_hash = digest(archive)
    if archive_hash != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError('Archive checksum mismatch; do not prepare an unverified archive.')
    # Reject unexpected archive contents rather than extracting arbitrary paths.
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            name = member.filename
            if member.is_dir() or name.startswith("__MACOSX/"):
                continue
            parts = Path(name).parts
            if len(parts) != 3 or parts[0] != "dataset-resized" or parts[1] not in CLASSES or not parts[2].lower().endswith((".jpg", ".jpeg")):
                continue
            target = IMAGES / parts[1] / parts[2]
            target.parent.mkdir(parents=True, exist_ok=True)
            contents = zipped.read(member)
            if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(contents).digest():
                raise RuntimeError(f"Extracted image differs from the pinned source: {target}")
            if not target.exists():
                target.write_bytes(contents)

    rows, corrupt = [], []
    for label in CLASSES:
        for path in sorted((IMAGES / label).glob("*.jpg")):
            try:
                with Image.open(path) as opened:
                    opened.verify()
                with Image.open(path) as opened:
                    rgb = opened.convert("RGB")
                    width, height = rgb.size
                    pixels = hashlib.sha256(f"{width}x{height}:RGB:".encode() + rgb.tobytes()).hexdigest()
                    phash = int(str(imagehash.phash(rgb)), 16)
                rows.append({"path": path.relative_to(ROOT).as_posix(), "class_name": label,
                             "label": CLASSES.index(label), "sha256": digest(path),
                             "pixel_sha256": pixels, "phash": f"{phash:016x}",
                             "width": width, "height": height})
            except Exception as error:
                corrupt.append({"path": path.relative_to(ROOT).as_posix(), "error": str(error)})
    actual = dict(Counter(row["class_name"] for row in rows))
    if corrupt or actual != EXPECTED:
        write_json(REPORTS / "integrity_failure.json", {"counts": actual, "corrupt": corrupt})
        raise RuntimeError("Integrity/count mismatch; see data/reports/integrity_failure.json")

    by_pixels = defaultdict(list)
    for row in rows:
        by_pixels[row["pixel_sha256"]].append(row)
    excluded, duplicate_groups, kept = [], [], []
    for members in by_pixels.values():
        members.sort(key=lambda row: row["path"])
        if len(members) > 1:
            conflict = len({row["class_name"] for row in members}) > 1
            duplicate_groups.append({"paths": [row["path"] for row in members], "conflicting_labels": conflict})
            removed = members if conflict else members[1:]
            for row in removed:
                excluded.append({"path": row["path"], "reason": "exact_duplicate_conflicting_labels" if conflict else "exact_duplicate_same_label"})
            if conflict:
                continue
        kept.append(members[0])
    kept.sort(key=lambda row: row["path"])

    # Link conservative perceptual candidates, even across class labels.
    # Grouping avoids placing a candidate pair in separate partitions; it does not relabel them.
    parent = list(range(len(kept)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(left, right):
        parent[find(right)] = find(left)
    near_pairs = []
    hashes = [int(row["phash"], 16) for row in kept]
    for left, value in enumerate(hashes):
        for right in range(left):
            distance = (value ^ hashes[right]).bit_count()
            if distance <= PHASH_DISTANCE:
                union(left, right)
                near_pairs.append({"left": kept[right]["path"], "right": kept[left]["path"], "distance": distance})
    group_members = defaultdict(list)
    for index, row in enumerate(kept):
        group_members[find(index)].append(row["path"])
    group_names = {group: hashlib.sha256("\n".join(sorted(paths)).encode()).hexdigest()[:16]
                   for group, paths in group_members.items()}
    groups = [group_names[find(index)] for index in range(len(kept))]
    labels = [row["label"] for row in kept]

    # 20 group-stratified folds: 14 train / 3 validation / 3 test (~70/15/15).
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for fold, (_, indices) in enumerate(splitter.split(np.zeros(len(kept)), labels, groups)):
        split = "train" if fold < 14 else "val" if fold < 17 else "test"
        for index in indices:
            kept[index]["split"] = split
            kept[index]["group_id"] = groups[index]
    for key in ("sha256", "pixel_sha256", "group_id"):
        ownership = defaultdict(set)
        for row in kept:
            ownership[row[key]].add(row["split"])
        assert all(len(splits) == 1 for splits in ownership.values()), f"Cross-split leakage: {key}"
    counts = {split: dict(Counter(row["class_name"] for row in kept if row["split"] == split))
              for split in ("train", "val", "test")}
    assert all(set(values) == set(CLASSES) for values in counts.values())
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    write_json(OUT / "class_names.json", CLASSES)
    write_json(OUT / "class_to_index.json", {name: index for index, name in enumerate(CLASSES)})
    summary = {"source_repository": "https://github.com/garythung/trashnet",
               "source_commit": COMMIT, "archive_url": f"{BASE}/data/dataset-resized.zip",
               "archive_sha256": archive_hash, "license": "MIT",
               "attribution": "Gary Thung and Mindy Yang, TrashNet, Stanford CS229 (2016); repository copyright 2017 Gary Thung.",
               "seed": SEED, "image_size": [128, 128], "color_mode": "RGB",
               "normalization": "float32 / 255", "raw_counts": actual,
               "raw_total": len(rows), "usable_total": len(kept),
               "split_counts": counts, "split_totals": {key: sum(value.values()) for key, value in counts.items()},
               "split_method": "StratifiedGroupKFold(20, shuffle=True, random_state=42); folds 0-13 train, 14-16 val, 17-19 test",
               "near_duplicate_phash_distance": PHASH_DISTANCE,
               "near_duplicate_candidate_pairs": len(near_pairs),
               "excluded_total": len(excluded), "corrupt_images": corrupt,
               "limitations": ["Perceptual similarity is a heuristic; candidates require visual review.",
                               "Physical object/session identity is unavailable in TrashNet; same-item separation cannot be guaranteed.",
                               "No bounding-box labels; classifier targets are six material categories."]}
    write_json(OUT / "summary.json", summary)
    write_json(REPORTS / "audit.json", {"exact_duplicate_groups": duplicate_groups,
                                      "excluded": excluded, "near_duplicate_pairs": near_pairs,
                                      "visual_review": "Pending. Review sample and duplicate contact sheets before baseline training."})
    preview = []
    generator = random.Random(SEED)
    for name in CLASSES:
        candidates = [row for row in kept if row["split"] == "train" and row["class_name"] == name]
        preview.extend((ROOT / row["path"], f"{name}: {Path(row['path']).name}") for row in generator.sample(candidates, 5))
    contact_sheet(preview, REPORTS / "training_samples.jpg", columns=5)
    review = []
    for group in duplicate_groups:
        review.extend((ROOT / path, "Exact: " + Path(path).name) for path in group["paths"])
    for pair in near_pairs[:60]:
        review.extend((ROOT / pair[key], f"d={pair['distance']}: {Path(pair[key]).name}") for key in ("left", "right"))
    if review:
        contact_sheet(review, REPORTS / "duplicate_review.jpg")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
