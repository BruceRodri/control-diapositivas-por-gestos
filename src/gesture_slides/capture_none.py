from __future__ import annotations

import argparse
import time

import cv2
import mediapipe as mp
from PIL import Image

from .config import load_config, project_path
from .vision import crop_hand


def main() -> None:
    parser = argparse.ArgumentParser(description="Captura ejemplos de reposo/no asignados para entrenar clase none")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = parser.parse_args()
    config = load_config(args.config)
    root = project_path(config, config["data"][f"{args.split}_dir"])
    target = root / "none"
    target.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(int(config["realtime"].get("camera_index", 0)), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")
    count = len(list(target.glob("*.jpg")))
    detector = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                        model_complexity=0, min_detection_confidence=0.6)
    size = tuple(map(int, config["data"].get("image_size", [100, 100])))
    print("Muestra una postura neutral/no asignada; C guarda el recorte de la mano, Q sale.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.process(rgb)
            patch = crop_hand(rgb, result.multi_hand_landmarks[0]) if result.multi_hand_landmarks else None
            view = frame.copy()
            if patch is not None:
                display_patch = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
                cv2.imshow("Recorte que se guardara", cv2.resize(display_patch, (240, 240)))
            cv2.putText(view, f"none: {count} guardadas | C: capturar | Q: salir",
                        (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
            cv2.imshow("Captura de clase none", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                if patch is None:
                    print("No se detecta una mano; no se guardo imagen.")
                    continue
                filename = target / f"none_{int(time.time()*1000)}_{count:05d}.jpg"
                Image.fromarray(patch).resize((size[1], size[0]), Image.Resampling.BILINEAR).save(filename, quality=95)
                count += 1
                print(filename.name)
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
