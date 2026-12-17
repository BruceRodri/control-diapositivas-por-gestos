from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .config import load_config, project_path


ARCHIVES = {
    "raw_fist.zip": ("3a829d26022876241469c97720b1ad19", "fist"),
    "raw_left_hand.zip": ("ffd2d331f56c5ae2efd9c3c72221fa49", "left_hand"),
    "raw_negative.zip": ("2dfa969ac0e3913a54d02810f8bf5482", "none"),
    "raw_open_hand.zip": ("3db8322768ebed89003c5599b7e825bb", "open_hand"),
    "raw_right_hand.zip": ("ffda4b36a8c47af5f2f31d447e8435c8", "right_hand"),
}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_archive(archive: Path, destination: Path, expected_md5: str) -> int:
    actual = md5(archive)
    if actual != expected_md5:
        raise ValueError(f"MD5 incorrecto en {archive.name}: {actual}")
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with ZipFile(archive) as zipped:
        for name in zipped.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Ruta insegura dentro de {archive.name}: {name}")
            if name.endswith("/") or member.name == ".keep":
                continue
            target = destination.joinpath(*member.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(name) as source, target.open("wb") as output:
                output.write(source.read())
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Valida y extrae los archivos del dataset Zenodo")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--archive-dir", default="data/raw/zenodo_3271625")
    args = parser.parse_args()
    config = load_config(args.config)
    archive_dir = project_path(config, args.archive_dir)
    train_dir = project_path(config, config["data"].get("raw_train_dir", config["data"]["train_dir"]))
    total = 0
    for filename, (expected, label) in ARCHIVES.items():
        source = archive_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f"Falta {source}; descarga todos los archivos Zenodo primero.")
        count = extract_archive(source, train_dir / label, expected)
        print(f"{label}: {count} imágenes (checksum correcto)")
        total += count
    print(f"Dataset preparado: {total} imágenes en {train_dir}")


if __name__ == "__main__":
    main()
