from __future__ import annotations

import argparse
import shutil
import subprocess
from collections import Counter

from .config import load_config, project_path


REPOSITORY = "https://github.com/shimaazizi/HandGesture-Recognizer.git"
SOURCE_CLASSES = {
    "Fist": "supplement_fist",
    "OpenPalm": "supplement_open_palm",
    "PeaceSign": "supplement_peace",
    "ThumbsUp": "supplement_thumbs_up",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepara las cuatro clases del dataset complementario Shima Azizi"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    source_root = project_path(
        config, data_cfg.get("supplement_dir", "data/raw/shimaazizi_handgestures")
    )
    if not (source_root / "dataset").is_dir():
        if source_root.exists():
            raise FileNotFoundError(f"Existe {source_root}, pero falta su carpeta dataset/.")
        source_root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", REPOSITORY, str(source_root)], check=True,
        )
    source_dir = source_root / "dataset"
    train_dir = project_path(config, data_cfg.get("raw_train_dir", "data/raw/train"))
    counts = Counter()
    for source_label, output_label in SOURCE_CLASSES.items():
        files = sorted(source_dir.glob(f"{source_label}_*.jpg"))
        if not files:
            raise FileNotFoundError(f"No se encontraron imágenes {source_label}_*.jpg en {source_dir}")
        destination = train_dir / output_label
        destination.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy2(path, destination / path.name)
            counts[output_label] += 1
    license_path = source_root / "LICENSE"
    print(f"Origen: {REPOSITORY} (licencia MIT presente: {license_path.exists()})")
    print(f"Imágenes suplementarias copiadas a {train_dir}:")
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
