from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import re
from typing import Sequence

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: str


def discover_samples(
    root: str | Path, class_labels: dict[str, str] | None = None,
    exclude_user_capture_sessions: dict[str, list[str]] | None = None,
) -> list[ImageSample]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"No existe el directorio de imágenes: {root}")
    samples: list[ImageSample] = []
    seen_content: dict[str, tuple[str, Path]] = {}
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                label = (class_labels or {}).get(class_dir.name, class_dir.name)
                if label == "ignore":
                    continue
                source_label = image_path.parent.name
                if (image_path.stem.startswith("user_")
                        and capture_group(ImageSample(image_path, label))
                        in (exclude_user_capture_sessions or {}).get(source_label, [])):
                    continue
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                previous = seen_content.get(digest)
                if previous is not None:
                    previous_label, previous_path = previous
                    if previous_label != label:
                        raise ValueError(
                            f"La misma imagen aparece con etiquetas distintas: "
                            f"{previous_path} ({previous_label}) y {image_path} ({label})"
                        )
                    continue
                seen_content[digest] = (label, image_path)
                samples.append(ImageSample(image_path, label))
    if not samples:
        raise ValueError(f"No se encontraron imágenes dentro de carpetas de clase en {root}")
    labels = sorted({sample.label for sample in samples})
    if len(labels) < 2:
        raise ValueError(f"Se necesitan al menos dos clases; solo se encontró: {labels}")
    return samples


def stratified_splits(
    samples: Sequence[ImageSample], seed: int = 42,
    test_fraction: float = 0.15, validation_fraction: float = 0.15,
) -> tuple[list[ImageSample], list[ImageSample], list[ImageSample]]:
    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("Las fracciones de validación y prueba deben ser positivas y sumar menos de 1")
    labels = [sample.label for sample in samples]
    train_val, test = train_test_split(
        list(samples), test_size=test_fraction, random_state=seed, stratify=labels
    )
    train_labels = [sample.label for sample in train_val]
    val_fraction_of_remainder = validation_fraction / (1 - test_fraction)
    train, validation = train_test_split(
        train_val, test_size=val_fraction_of_remainder,
        random_state=seed, stratify=train_labels,
    )
    return list(train), list(validation), list(test)


def capture_group(sample: ImageSample) -> str:
    """Strip frame counters so adjacent frames from one capture stay together."""
    stem = re.sub(r"_\d+$", "", sample.path.stem)
    return stem


def limit_user_session_samples(
    samples: Sequence[ImageSample], maximum: int = 16, seed: int = 42,
) -> list[ImageSample]:
    """Subsample bursty webcam captures so many near-identical frames do not dominate."""
    if maximum < 1:
        raise ValueError("maximum debe ser al menos 1")
    grouped: dict[tuple[str, str, str], list[ImageSample]] = {}
    untouched: list[ImageSample] = []
    for sample in samples:
        if sample.path.stem.startswith("user_"):
            variant = sample.path.parent.name
            grouped.setdefault((sample.label, capture_group(sample), variant), []).append(sample)
        else:
            untouched.append(sample)
    for key, burst in sorted(grouped.items()):
        if len(burst) <= maximum:
            untouched.extend(burst)
            continue
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}:{key[2]}")
        untouched.extend(rng.sample(burst, maximum))
    return sorted(untouched, key=lambda sample: str(sample.path))


def session_splits(
    samples: Sequence[ImageSample], seed: int = 42,
    test_fraction: float = 0.15, validation_fraction: float = 0.15,
) -> tuple[list[ImageSample], list[ImageSample], list[ImageSample]]:
    """Split by capture session, avoiding near-duplicate adjacent-frame leakage."""
    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("Las fracciones de validación y prueba deben ser positivas y sumar menos de 1")
    by_label: dict[str, dict[str, list[ImageSample]]] = {}
    for sample in samples:
        by_label.setdefault(sample.label, {}).setdefault(capture_group(sample), []).append(sample)
    train: list[ImageSample] = []
    validation: list[ImageSample] = []
    test: list[ImageSample] = []
    group_assignment: dict[str, str] = {}
    for label, group_map in sorted(by_label.items()):
        groups = list(group_map.values())
        if len(groups) < 3:
            raise ValueError(
                f"La clase {label!r} tiene {len(groups)} sesiones; se requieren al menos 3 "
                "para separar entrenamiento, validación y prueba sin mezclar sesiones."
            )
        rng = random.Random(f"{seed}:{label}")
        rng.shuffle(groups)
        total = sum(map(len, groups))
        targets = {
            "train": total * (1 - validation_fraction - test_fraction),
            "validation": total * validation_fraction,
            "test": total * test_fraction,
        }
        allocated = {name: 0 for name in targets}
        buckets = {name: [] for name in targets}
        # Place larger sessions first, while each class gets a similar share in all splits.
        groups.sort(key=len, reverse=True)
        for group in groups:
            group_id = capture_group(group[0])
            split = group_assignment.get(group_id)
            if split is None:
                split = max(targets, key=lambda name: targets[name] - allocated[name])
                group_assignment[group_id] = split
            buckets[split].extend(group)
            allocated[split] += len(group)
        train.extend(buckets["train"])
        validation.extend(buckets["validation"])
        test.extend(buckets["test"])
    return train, validation, test


class GestureDataset(Dataset):
    def __init__(
        self, samples: Sequence[ImageSample], class_to_index: dict[str, int],
        image_size: tuple[int, int], training: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.class_to_index = class_to_index
        normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        base = [transforms.Resize(image_size), transforms.ToTensor(), normalize]
        if training:
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose(base)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, self.class_to_index[sample.label]
