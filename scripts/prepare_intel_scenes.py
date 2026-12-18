"""Turn the Intel Image Classification download into one flat ImageFolder.

Source: the Intel scene-classification set (buildings, forest, glacier,
mountain, sea, street; 150x150 photos). The download ships as
``seg_train/seg_train/<class>``, ``seg_test/seg_test/<class>`` and an
unlabelled ``seg_pred`` folder. NEUROFORGE makes its own stratified
70/15/15 split, so the labelled train and test photos are pooled into
``<output>/<class>/`` and ``seg_pred`` is skipped (it has no labels).

Files are hard-linked when possible (no extra disk space) and copied
otherwise. Names are prefixed with their original split so the two
folders' numbering cannot collide.

    python scripts/prepare_intel_scenes.py datasets/intel datasets/intel-scenes
"""

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SPLITS = {"seg_train": "train", "seg_test": "test"}


def labelled_folders(source):
    for split, prefix in SPLITS.items():
        root = source / split / split
        if not root.is_dir():
            root = source / split
        if not root.is_dir():
            raise SystemExit(f"missing {split} under {source}")
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            yield prefix, class_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    counts, skipped = Counter(), []
    for prefix, class_dir in labelled_folders(args.source):
        target_dir = args.output / class_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(class_dir.glob("*.jpg")):
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (UnidentifiedImageError, OSError) as error:
                skipped.append(f"{image_path}: {error}")
                continue
            target = target_dir / f"{prefix}_{image_path.name}"
            if not target.exists():
                try:
                    os.link(image_path, target)
                except OSError:
                    shutil.copy2(image_path, target)
            counts[class_dir.name] += 1

    print(f"{sum(counts.values())} images in {len(counts)} classes -> {args.output}")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    if skipped:
        print(f"skipped {len(skipped)} unreadable files:")
        for line in skipped[:20]:
            print("  " + line)


if __name__ == "__main__":
    main()
