from __future__ import annotations

import numpy as np


def crop_hand(frame_rgb: np.ndarray, landmarks, padding: float = 0.28) -> np.ndarray | None:
    """Return a padded square RGB crop around MediaPipe hand landmarks."""
    height, width = frame_rgb.shape[:2]
    xs = [point.x * width for point in landmarks.landmark]
    ys = [point.y * height for point in landmarks.landmark]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    side = int(round(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * padding)))
    if side < 16:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    start_x, start_y = int(round(cx - side / 2)), int(round(cy - side / 2))
    end_x, end_y = start_x + side, start_y + side
    src_x0, src_y0 = max(0, start_x), max(0, start_y)
    src_x1, src_y1 = min(width, end_x), min(height, end_y)
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return None
    crop = np.zeros((side, side, 3), dtype=frame_rgb.dtype)
    dst_x0, dst_y0 = src_x0 - start_x, src_y0 - start_y
    crop[dst_y0:dst_y0 + src_y1 - src_y0, dst_x0:dst_x0 + src_x1 - src_x0] = (
        frame_rgb[src_y0:src_y1, src_x0:src_x1]
    )
    return crop


def resolve_gesture_label(
    pose_label: str, handedness: str | None, handedness_confidence: float = 1.0,
    camera_mirrored: bool = False, minimum_handedness_confidence: float = 0.60,
) -> str | None:
    """Resolve a fingers-together pose to a hand side using MediaPipe handedness."""
    if pose_label != "hand_together":
        return pose_label
    if handedness not in {"Left", "Right"} or handedness_confidence < minimum_handedness_confidence:
        return None
    physical_side = handedness if camera_mirrored else ("Right" if handedness == "Left" else "Left")
    return f"{physical_side.lower()}_hand"
