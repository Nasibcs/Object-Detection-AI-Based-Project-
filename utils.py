"""
Utility helpers: FPS measurement, per-class counting from YOLO results,
and drawing overlays (FPS, statistics) on BGR frames.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


class FPSCounter:
    """
    Smooth FPS estimate using a rolling window of frame timestamps.
    Call tick() once per displayed/processed frame.
    """

    def __init__(self, window_size: int = 30) -> None:
        self._window = window_size
        self._times: list[float] = []

    def tick(self) -> float:
        """Record current time and return FPS over the last `window` frames."""
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed

    def reset(self) -> None:
        self._times.clear()


def counts_from_yolo_result(result: Any) -> dict[str, int]:
    """
    Build a dict mapping class name -> instance count for one Results object.

    Args:
        result: ultralytics.engine.results.Results (single frame).
    """
    counts: dict[str, int] = {}
    if result.boxes is None or len(result.boxes) == 0:
        return counts

    names = result.names
    for cls_tensor in result.boxes.cls:
        cls_id = int(cls_tensor.item())
        label = names.get(cls_id, str(cls_id))
        counts[label] = counts.get(label, 0) + 1
    return counts


def merge_counts(session: dict[str, int], frame_counts: dict[str, int]) -> None:
    """Add frame_counts into session cumulative totals (in-place)."""
    for k, v in frame_counts.items():
        session[k] = session.get(k, 0) + v


def format_counts_line(counts: dict[str, int], max_items: int = 12) -> str:
    """Single-line summary for overlay; truncates if many classes."""
    if not counts:
        return "Objects: (none)"
    parts = [f"{name}: {n}" for name, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    if len(parts) > max_items:
        parts = parts[:max_items] + ["..."]
    return " | ".join(parts)


def draw_fps_and_stats(
    frame_bgr: np.ndarray,
    fps: float,
    frame_counts: dict[str, int],
    cumulative_counts: dict[str, int] | None = None,
    line_offset_y: int = 28,
) -> np.ndarray:
    """
    Draw FPS and optional per-frame / cumulative statistics on a copy of the frame.

    ``cumulative_counts`` sums detection events over time (not unique object IDs;
    for a static scene, numbers grow each frame—interpret as total bbox outputs).
    """
    out = frame_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    color = (0, 255, 0)
    shadow = (0, 0, 0)

    def put(line: str, y: int) -> None:
        cv2.putText(out, line, (11, y + 1), font, scale, shadow, thickness + 1, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), font, scale, color, thickness, cv2.LINE_AA)

    y = line_offset_y
    put(f"FPS: {fps:.1f}", y)
    y += 22
    put(f"This frame: {format_counts_line(frame_counts)}", y)
    if cumulative_counts:
        y += 22
        put(f"Total events: {format_counts_line(cumulative_counts)}", y)

    return out


def ensure_output_dir(path) -> None:
    """Create directory if it does not exist."""
    from pathlib import Path

    Path(path).mkdir(parents=True, exist_ok=True)


def timestamp_suffix() -> str:
    """Filename-safe timestamp for output files."""
    return time.strftime("%Y%m%d_%H%M%S")


class DetectionHistory:
    """
    Session statistics: frames processed, total detection instances, and per-class totals.
    Useful for a live “history” panel in the GUI (not unique object IDs across time).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames_processed: int = 0
        self.total_instances: int = 0
        self.per_class: dict[str, int] = {}

    def record_frame(self, frame_counts: dict[str, int]) -> None:
        """Update counters after processing one frame."""
        self.frames_processed += 1
        n = sum(frame_counts.values())
        self.total_instances += n
        for name, c in frame_counts.items():
            self.per_class[name] = self.per_class.get(name, 0) + c
