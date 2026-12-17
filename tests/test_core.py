from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from gesture_slides.controls import ControlConfig, GestureController
from gesture_slides.data import (
    GestureDataset, ImageSample, capture_group, discover_samples, limit_user_session_samples,
    session_splits, stratified_splits,
)
from gesture_slides.model import GestureCNN
from gesture_slides.vision import resolve_gesture_label


def test_cnn_outputs_configured_class_count():
    model = GestureCNN(num_classes=5)
    result = model(torch.zeros(2, 3, 100, 100))
    assert result.shape == (2, 5)


def test_split_preserves_all_labels_and_sample_total(tmp_path: Path):
    samples = []
    for label in ("0", "1", "2", "3"):
        for index in range(40):
            path = tmp_path / label / f"{index}.jpg"
            samples.append(ImageSample(path, label))
    train, validation, test = stratified_splits(samples, seed=7)
    assert len(train) + len(validation) + len(test) == len(samples)
    assert {s.label for s in train} == {"0", "1", "2", "3"}
    assert {s.label for s in validation} == {"0", "1", "2", "3"}
    assert {s.label for s in test} == {"0", "1", "2", "3"}


def test_session_split_keeps_adjacent_frames_together():
    samples = []
    for label in ("fist", "open_hand", "none"):
        for session in range(12):
            for frame in range(5):
                path = Path(f"{session:02d}_{frame}.jpg")
                samples.append(ImageSample(path, label))
    train, validation, test = session_splits(samples, seed=42)
    splits = [train, validation, test]
    assert sum(map(len, splits)) == len(samples)
    group_sets = [{capture_group(sample) for sample in split} for split in splits]
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])


def test_session_split_keeps_same_timestamp_across_classes_together():
    samples = []
    for label in ("fist", "open_hand"):
        for session in range(8):
            for frame in range(2):
                samples.append(ImageSample(Path(f"{label}/{session:02d}_{frame}.jpg"), label))
    train, validation, test = session_splits(samples, seed=42)
    assignments = {}
    for split, split_samples in (("train", train), ("validation", validation), ("test", test)):
        for sample in split_samples:
            assignments.setdefault(capture_group(sample), set()).add(split)
    assert all(len(split_names) == 1 for split_names in assignments.values())


def test_user_capture_bursts_are_capped_per_class_and_session(tmp_path: Path):
    samples = [
        ImageSample(tmp_path / "fist" / f"user_s01_{index:05d}.jpg", "fist")
        for index in range(60)
    ]
    samples += [
        ImageSample(tmp_path / "open_hand" / f"user_s01_{index:05d}.jpg", "open_hand")
        for index in range(8)
    ]
    result = limit_user_session_samples(samples, maximum=16, seed=42)
    assert Counter(sample.label for sample in result) == {"fist": 16, "open_hand": 8}


def test_discover_samples_can_exclude_visually_mislabeled_user_sessions(tmp_path: Path):
    for session in ("user_s01", "user_s02"):
        path = tmp_path / "left_hand" / f"{session}_00000.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(session.encode())
    other_class = tmp_path / "open_hand" / "sample.jpg"
    other_class.parent.mkdir(parents=True, exist_ok=True)
    other_class.write_bytes(b"different open hand image")
    samples = discover_samples(
        tmp_path, {"left_hand": "hand_together"},
        {"left_hand": ["user_s01"]},
    )
    user_samples = [sample for sample in samples if sample.path.stem.startswith("user_")]
    assert len(user_samples) == 1
    assert user_samples[0].label == "hand_together"
    assert user_samples[0].path.stem.startswith("user_s02")
    assert any(sample.label == "open_hand" for sample in samples)


def test_discover_samples_ignores_old_lateral_gesture_classes(tmp_path: Path):
    for label in ("left_hand", "right_hand", "fist", "victory"):
        path = tmp_path / label / "sample.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(label.encode())
    samples = discover_samples(
        tmp_path, {"left_hand": "ignore", "right_hand": "ignore"},
    )
    assert {sample.label for sample in samples} == {"fist", "victory"}


def test_discover_samples_deduplicates_identical_images_and_rejects_label_conflict(tmp_path: Path):
    image_bytes = b"same image bytes"
    for folder in (tmp_path / "fist", tmp_path / "fist" / "legacy"):
        folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / "fist" / "same.jpg").write_bytes(image_bytes)
    (tmp_path / "fist" / "legacy" / "same.jpg").write_bytes(image_bytes)
    (tmp_path / "open_hand").mkdir()
    (tmp_path / "open_hand" / "other.jpg").write_bytes(b"different image bytes")
    samples = discover_samples(tmp_path)
    assert len(samples) == 2
    (tmp_path / "open_hand" / "duplicate.jpg").write_bytes(image_bytes)
    try:
        discover_samples(tmp_path)
    except ValueError as error:
        assert "etiquetas distintas" in str(error)
    else:
        raise AssertionError("Debe detectar una misma imagen asignada a dos clases")


def test_handedness_resolves_side_for_nonmirrored_and_mirrored_cameras():
    assert resolve_gesture_label("hand_together", "Right", 0.95, camera_mirrored=False) == "left_hand"
    assert resolve_gesture_label("hand_together", "Right", 0.95, camera_mirrored=True) == "right_hand"
    assert resolve_gesture_label("hand_together", "Left", 0.2) is None
    assert resolve_gesture_label("fist", None, 0.0) == "fist"


def test_gesture_dataset_reads_rgb_image(tmp_path: Path):
    image_path = tmp_path / "left" / "sample.jpg"
    image_path.parent.mkdir()
    Image.fromarray(np.full((40, 80, 3), 128, dtype=np.uint8)).save(image_path)
    dataset = GestureDataset([ImageSample(image_path, "left")], {"left": 0}, (100, 100))
    tensor, label = dataset[0]
    assert tensor.shape == (3, 100, 100)
    assert label == 0


def test_controller_debounces_and_latches_until_neutral():
    now = [0.0]
    sent = []
    controller = GestureController(
        {"Right": "next"}, sent.append,
        ControlConfig(stable_frames=2, confidence_threshold=0.8, cooldown_seconds=0.0),
        clock=lambda: now[0],
    )
    assert controller.update("Right", 0.9) is None
    now[0] += 0.3
    assert controller.update("Right", 0.9) is None
    now[0] += 0.3
    assert controller.update("Right", 0.9) == "next"
    now[0] += 2.0
    assert controller.update("Right", 0.9) is None
    assert sent == ["next"]
    controller.update("none", 0.99)
    now[0] += 0.3
    assert controller.update("Right", 0.9) is None
    now[0] += 0.3
    assert controller.update("Right", 0.9) is None
    now[0] += 0.3
    assert controller.update("Right", 0.9) == "next"
    assert sent == ["next", "next"]


def test_controller_maps_four_requested_gestures_to_four_commands():
    now = [0.0]
    sent = []
    actions = {
        "open_hand": "next", "fist": "previous",
        "victory": "start", "thumbs_up": "exit",
    }
    controller = GestureController(
        actions, sent.append,
        ControlConfig(stable_frames=1, confidence_threshold=0.7,
                      cooldown_seconds=0.0, exit_hold_seconds=2.0),
        clock=lambda: now[0],
    )
    assert controller.update("open_hand", 0.95) is None
    now[0] += 0.3
    assert controller.update("open_hand", 0.95) == "next"
    controller.release(); now[0] += 1
    assert controller.update("fist", 0.95) is None
    now[0] += 0.3
    assert controller.update("fist", 0.95) == "previous"
    controller.release(); now[0] += 1
    assert controller.update("victory", 0.95) is None
    now[0] += 0.3
    assert controller.update("victory", 0.95) == "start"
    controller.release(); now[0] += 1
    assert controller.update("thumbs_up", 0.95) is None
    now[0] += 2.1
    assert controller.update("thumbs_up", 0.95) == "exit"
    assert sent == ["next", "previous", "start", "exit"]


def test_presentation_actions_send_requested_keys(monkeypatch):
    from gesture_slides import realtime

    sent = []
    monkeypatch.setattr(realtime.pyautogui, "press", sent.append)
    for action, key in (
        ("next", "right"), ("previous", "left"),
        ("start", "f5"), ("exit", "esc"),
    ):
        realtime.send_action(action, {
            "next": "right", "previous": "left", "start": "f5", "exit": "esc",
        })
    assert sent == ["right", "left", "f5", "esc"]
