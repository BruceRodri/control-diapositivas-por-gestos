from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
from PIL import Image

from .config import load_config, project_path
from .data import IMAGE_EXTENSIONS
from .vision import crop_hand


def main() -> None:
    parser = argparse.ArgumentParser(description="Recorta la mano del dataset para entrenar la CNN")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--include-none", action="store_true",
                        help="Incluye none del dataset original; normalmente basta la compuerta MediaPipe")
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    source_dir = project_path(config, data_cfg.get("raw_train_dir", "data/raw/train"))
    output_dir = project_path(config, data_cfg["train_dir"])
    image_size = tuple(map(int, data_cfg.get("image_size", [100, 100])))
    min_conf = float(data_cfg.get("hand_detection_confidence", 0.35))
    stats = Counter()
    class_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No hay carpetas de clase en {source_dir}")
    hands_api = mp.solutions.hands
    with hands_api.Hands(static_image_mode=True, max_num_hands=1, model_complexity=0,
                         min_detection_confidence=min_conf) as detector:
        for class_dir in class_dirs:
            label = data_cfg.get("class_labels", {}).get(class_dir.name, class_dir.name)
            if label == "ignore":
                print(f"{class_dir.name}: se excluye del clasificador actual.")
                continue
            if label == "none" and not args.include_none:
                print("none: se omite el negativo sin mano; MediaPipe evita predecir cuando no hay mano.")
                continue
            # Keep source category as a subfolder so merged labels (e.g. left/right
            # hand) never overwrite equal filenames; the top folder remains the CNN label.
            target_dir = output_dir / label / class_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for path in sorted(class_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                bgr = cv2.imread(str(path))
                if bgr is None:
                    stats[f"{label}_corrupt"] += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = detector.process(rgb)
                if not result.multi_hand_landmarks:
                    stats[f"{label}_missed"] += 1
                    continue
                patch = crop_hand(rgb, result.multi_hand_landmarks[0])
                if patch is None:
                    stats[f"{label}_bad_crop"] += 1
                    continue
                out = Image.fromarray(patch).resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
                out.save(target_dir / f"{path.stem}.jpg", quality=95)
                stats[f"{label}_saved"] += 1
    for key, count in sorted(stats.items()):
        print(f"{key}: {count}")
    labels = sorted(p.name for p in output_dir.iterdir() if p.is_dir())
    print(f"Recortes preparados en {output_dir}; clases disponibles: {labels}")


if __name__ == "__main__":
    main()
