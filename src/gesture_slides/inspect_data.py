from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random

from PIL import Image, ImageDraw

from .config import load_config, project_path
from .data import discover_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume y crea una hoja de contacto del dataset")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = parser.parse_args()
    config = load_config(args.config)
    root = project_path(config, config["data"][f"{args.split}_dir"])
    samples = discover_samples(
        root, config["data"].get("class_labels", {}),
        config["data"].get("exclude_user_capture_sessions", {}),
    )
    by_class = defaultdict(list)
    for sample in samples:
        by_class[sample.label].append(sample.path)
    thumb, columns, per_class = 180, 4, 8
    rows = len(by_class) * ((per_class + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * thumb, rows * (thumb + 32)), "white")
    draw = ImageDraw.Draw(sheet)
    for class_index, label in enumerate(sorted(by_class)):
        paths = by_class[label]
        print(f"{label}: {len(paths)} imágenes")
        random.Random(42).shuffle(paths)
        for i, path in enumerate(paths[:per_class]):
            row = class_index * ((per_class + columns - 1) // columns) + i // columns
            col = i % columns
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((thumb - 8, thumb - 8))
            x, y = col * thumb, row * (thumb + 32)
            sheet.paste(image, (x + (thumb-image.width)//2, y + (thumb-image.height)//2))
            draw.text((x + 4, y + thumb + 2), f"{label} | {path.name[:18]}", fill="black")
    out = project_path(config, f"data/processed/contact-sheet-{args.split}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)
    print(f"Hoja de contacto: {out}")


if __name__ == "__main__":
    main()
