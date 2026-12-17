from __future__ import annotations

import argparse
import re
import time
from collections import Counter

import cv2
import mediapipe as mp
from PIL import Image

from .config import load_config, project_path
from .vision import crop_hand


KEY_LABELS = {
    ord("1"): "open_hand",
    ord("2"): "fist",
    ord("3"): "victory",
    ord("4"): "thumbs_up",
}
LABEL_NAMES = {
    "open_hand": "Palma abierta (avanzar)",
    "fist": "Puño (retroceder)",
    "victory": "Dos dedos en V (F5)",
    "thumbs_up": "Pulgar arriba (Esc)",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Captura recortes de gestos para ajustar el modelo a esta cámara"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    root = project_path(config, data_cfg["train_dir"])
    image_size = tuple(map(int, data_cfg.get("image_size", [100, 100])))
    interval = 0.25
    max_per_session = 16
    counts = Counter({label: len(list((root / label).glob("user_*.jpg"))) for label in LABEL_NAMES})
    previous_sessions = [
        int(match.group(1))
        for path in root.glob("*/user_s*_*.jpg")
        if (match := re.match(r"user_s(\d+)_", path.stem))
    ]
    session = max(previous_sessions, default=0) + 1
    session_counts = {
        name: len(list((root / name).glob(f"user_s{session:02d}_*.jpg")))
        for name in LABEL_NAMES
    }
    label = None
    recording = False
    last_saved = 0.0
    camera = cv2.VideoCapture(int(config["realtime"].get("camera_index", 0)), cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    hands_api = mp.solutions.hands
    drawer = mp.solutions.drawing_utils
    print("Las imágenes no se guardan hasta pulsar C. Solo se guardan recortes de la mano.")
    print("Teclas: 1 palma, 2 puño, 3 V, 4 pulgar arriba; C iniciar/detener; N nueva sesión; Q salir.")
    detector = hands_api.Hands(
        static_image_mode=False, max_num_hands=1, model_complexity=0,
        min_detection_confidence=0.60, min_tracking_confidence=0.55,
    )
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("No se recibió imagen de la cámara.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.process(rgb)
            landmarks = result.multi_hand_landmarks[0] if result.multi_hand_landmarks else None
            patch = crop_hand(rgb, landmarks) if landmarks else None
            if landmarks:
                drawer.draw_landmarks(frame, landmarks, hands_api.HAND_CONNECTIONS)
            if patch is not None:
                h, w = frame.shape[:2]
                xs = [int(point.x * w) for point in landmarks.landmark]
                ys = [int(point.y * h) for point in landmarks.landmark]
                x0, x1 = max(0, min(xs)), min(w - 1, max(xs))
                y0, y1 = max(0, min(ys)), min(h - 1, max(ys))
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 220, 80), 2)

            label_text = LABEL_NAMES.get(label, "elige gesto con 1-4")
            if recording:
                status = "GRABANDO recortes"
            elif label and session_counts[label] >= max_per_session:
                status = "limite de esta sesion alcanzado; N para nueva sesion"
            else:
                status = "C para iniciar captura"
            cv2.putText(frame, f"Sesion {session} | {label_text} | {status}", (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, "1 palma  2 puño  3 V  4 pulgar arriba | N sesion | Q salir",
                        (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.putText(frame, "Guardadas: " + "  ".join(
                f"{key} {counts[key]}" for key in LABEL_NAMES), (16, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.imshow("Captura local de gestos", frame)

            now = time.monotonic()
            if (recording and patch is not None and label is not None
                    and session_counts[label] < max_per_session and now - last_saved >= interval):
                target = root / label
                target.mkdir(parents=True, exist_ok=True)
                filename = target / f"user_s{session:02d}_{counts[label]:05d}.jpg"
                Image.fromarray(patch).resize(
                    (image_size[1], image_size[0]), Image.Resampling.BILINEAR
                ).save(filename, quality=95)
                counts[label] += 1
                session_counts[label] += 1
                last_saved = now
                if session_counts[label] >= max_per_session:
                    recording = False

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key in KEY_LABELS:
                label = KEY_LABELS[key]
                recording = False
            elif key == ord("c"):
                if label is None:
                    print("Primero elige un gesto con 1, 2, 3 o 4.")
                elif session_counts[label] >= max_per_session:
                    recording = False
                    print(f"Limite de {max_per_session} recortes para {label} en sesion {session}; pulsa N para continuar.")
                elif recording:
                    recording = False
                else:
                    recording = True
                    last_saved = 0.0
            elif key == ord("n"):
                recording = False
                session += 1
                session_counts = {
                    name: len(list((root / name).glob(f"user_s{session:02d}_*.jpg")))
                    for name in LABEL_NAMES
                }
                print(f"Nueva sesión: {session}. Cambia iluminación/distancia/posición si es posible.")
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()
    print("Conteos capturados:", dict(counts))


if __name__ == "__main__":
    main()
