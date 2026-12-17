from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Callable


@dataclass(frozen=True)
class ControlConfig:
    stable_frames: int = 5
    confidence_threshold: float = 0.82
    cooldown_seconds: float = 0.8
    exit_hold_seconds: float = 2.0


class GestureController:
    """Debounce gestures and fire once per gesture until a neutral state appears."""

    def __init__(
        self, actions: dict[str, str], emit: Callable[[str], None], config: ControlConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.actions = actions
        self.emit = emit
        self.config = config
        self.clock = clock
        self.history: deque[str] = deque(maxlen=config.stable_frames)
        self.active_label: str | None = None
        self.since: float | None = None
        self.last_action = float("-inf")
        self.latched = False

    def reset(self) -> None:
        self.history.clear()
        self.active_label = None
        self.since = None

    def release(self) -> None:
        self.reset()
        self.latched = False

    def update(self, label: str | None, confidence: float) -> str | None:
        now = self.clock()
        if label is None or label.lower() == "none" or confidence < self.config.confidence_threshold:
            self.release()
            return None
        self.history.append(label)
        if len(self.history) < self.config.stable_frames or len(set(self.history)) != 1:
            return None
        if self.active_label != label:
            self.active_label = label
            self.since = now
            self.latched = False
        if self.latched or now - self.last_action < self.config.cooldown_seconds:
            return None
        action = self.actions.get(label)
        if not action:
            return None
        required_hold = self.config.exit_hold_seconds if action == "exit" else 0.25
        if self.since is None or now - self.since < required_hold:
            return None
        self.emit(action)
        self.last_action = now
        self.latched = True
        return action
