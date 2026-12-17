from __future__ import annotations

import argparse

import cv2
import mediapipe as mp
import pyautogui
import torch
from torchvision import transforms

from .config import load_config, project_path
from .controls import ControlConfig, GestureController
from .model import GestureCNN
from .vision import crop_hand


KEYS = {"next": "right", "previous": "left", "start": "f5", "exit": "esc"}


def send_action(action: str, keys: dict[str, str]) -> None:
    if action not in KEYS:
        print(f"Acción no reconocida: {action}")
        return
    key = keys.get(action, KEYS[action])
    if action == "exit":
        print("Cerrando la presentación (Esc).")
    else:
        print(f"Acción: {action} ({key})")
    pyautogui.press(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controla diapositivas con gestos")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--preview-only", action="store_true", help="No envía teclas al sistema")
    args = parser.parse_args()
    config = load_config(args.config)
    model_cfg = config["training"]
    checkpoint_path = project_path(config, model_cfg["model_path"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No existe el modelo entrenado: {checkpoint_path}; ejecuta train primero.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    image_size = tuple(checkpoint["image_size"])
    model = GestureCNN(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    preprocessor = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize(image_size), transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    actions_cfg = config.get("commands", {})
    if not args.preview_only and not actions_cfg.get("mapping_confirmed", False):
        raise RuntimeError("Confirma en config.yaml el mapeo de IDs/gestos antes de activar teclas.")
    actions = actions_cfg.get("actions", {}) if not args.preview_only else {}
    rt_cfg = config["realtime"]
    presentation = config.get("presentation", {})
    keymap = {action: presentation.get(f"{action}_key", default) for action, default in KEYS.items()}
    controller = GestureController(
        actions, lambda action: send_action(action, keymap),
        ControlConfig(
            stable_frames=int(rt_cfg.get("stable_frames", 5)),
            confidence_threshold=float(rt_cfg.get("confidence_threshold", 0.82)),
            cooldown_seconds=float(rt_cfg.get("cooldown_seconds", 0.8)),
            exit_hold_seconds=float(rt_cfg.get("exit_hold_seconds", 2.0)),
        ),
    )
    camera = cv2.VideoCapture(int(rt_cfg.get("camera_index", 0)), cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        raise RuntimeError("No se pudo abrir la cámara. Cambia realtime.camera_index en config.yaml.")

    mp_hands = mp.solutions.hands
    drawer = mp.solutions.drawing_utils
    print(f"Cámara activa; dispositivo del modelo: {device}. Presiona Q para terminar.")
    if args.preview_only:
        print("Modo solo vista previa; no se envían teclas.")
    else:
        print("Controles activos: palma avanza, puño retrocede, V inicia con F5 y pulgar arriba sale con Esc.")
    try:
        with mp_hands.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.60, min_tracking_confidence=0.55,
        ) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("No se recibió imagen de la cámara.")
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.process(rgb)
                label, confidence = "Sin mano", 0.0
                triggered = None
                if result.multi_hand_landmarks:
                    landmarks = result.multi_hand_landmarks[0]
                    drawer.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)
                    patch = crop_hand(rgb, landmarks)
                    if patch is None:
                        controller.release()
                    else:
                        tensor = preprocessor(patch).unsqueeze(0).to(device)
                        with torch.inference_mode():
                            probabilities = torch.softmax(model(tensor), dim=1)[0]
                        confidence_t, index = probabilities.max(dim=0)
                        confidence = float(confidence_t.item())
                        label = classes[int(index.item())]
                        triggered = controller.update(label, confidence)
                else:
                    controller.release()
                color = (40, 220, 40) if triggered else (245, 245, 245)
                cv2.putText(frame, f"{label}  {confidence:.0%}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.putText(frame, f"GPU/CPU: {device} | Q: salir", (20, 76),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)
                if triggered:
                    cv2.putText(frame, f"Accion: {triggered}", (20, 112),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("Gestos para diapositivas", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
