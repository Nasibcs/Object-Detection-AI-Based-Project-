"""
Core object detection using Ultralytics YOLOv8.

Wraps model loading, image/video/webcam inference, and optional saving
of annotated outputs to the configured ``outputs`` folder.

GUI apps should call ``predict_frame`` only from a background thread; never run a blocking
camera loop or ``cv2.imshow`` on the Tkinter main thread.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

import config
from utils import ensure_output_dir, timestamp_suffix


class ObjectDetector:
    """
    Thin wrapper around YOLOv8 for consistent confidence/IOU and model switching.
    """

    def __init__(
        self,
        model_path: str | None = None,
        conf: float | None = None,
        iou: float | None = None,
    ) -> None:
        self._model_path = model_path or config.DEFAULT_MODEL
        self.conf = conf if conf is not None else config.DEFAULT_CONFIDENCE
        self.iou = iou if iou is not None else config.DEFAULT_IOU
        self.model = YOLO(self._model_path)

    @property
    def model_path(self) -> str:
        return self._model_path

    def load_model(self, model_path: str) -> None:
        """Switch weights file (e.g. yolov8s.pt); reloads the network."""
        self._model_path = model_path
        self.model = YOLO(model_path)

    def set_thresholds(self, conf: float, iou: float) -> None:
        self.conf = conf
        self.iou = iou

    def predict_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, Any]:
        """
        Run detection on one BGR frame.

        Returns:
            annotated_bgr: Frame with boxes drawn (Ultralytics ``plot()``).
            result: First ``Results`` object (for counting / inspection).
        """
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )
        r = results[0]
        annotated = r.plot()
        return annotated, r

    def process_image_file(
        self, image_path: str | Path, save: bool = True
    ) -> tuple[np.ndarray, Path | None, Any]:
        """
        Detect on a single image; optionally save annotated copy under ``outputs``.

        Returns:
            (annotated_bgr, saved_path or None, ultralytics Results for counting).
        """
        image_path = Path(image_path)
        ensure_output_dir(config.OUTPUT_DIR)

        results = self.model.predict(
            source=str(image_path),
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )
        r = results[0]
        plotted = r.plot()

        if not save:
            return plotted, None, r

        out_name = f"{image_path.stem}_detected_{timestamp_suffix()}.jpg"
        out_path = config.OUTPUT_DIR / out_name
        cv2.imwrite(str(out_path), plotted)
        return plotted, out_path, r

    def process_video_file(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        show_preview: bool = True,
        stop_flag: Any | None = None,
        frame_callback: Any | None = None,
    ) -> Path:
        """
        Run detection on each frame of a video file and write an annotated MP4.

        Args:
            video_path: Input video path.
            output_path: Destination path; default ``outputs/<name>_detected_<ts>.mp4``.
            show_preview: If True, OpenCV imshow window (press 'q' to quit).
            stop_flag: Optional callable returning True to abort (e.g. threading.Event.is_set).
            frame_callback: Optional ``callable(annotated_bgr, result, fps)`` each frame.

        Returns:
            Path to the written video file.
        """
        video_path = Path(video_path)
        ensure_output_dir(config.OUTPUT_DIR)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if output_path is None:
            output_path = config.OUTPUT_DIR / f"{video_path.stem}_detected_{timestamp_suffix()}.mp4"
        else:
            output_path = Path(output_path)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps_src, (width, height))

        frame_idx = 0
        try:
            while True:
                if stop_flag is not None and stop_flag():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, r = self.predict_frame(frame)
                # FPS for callback: approximate from source FPS (file has fixed rate)
                fake_fps = fps_src
                if frame_callback:
                    frame_callback(annotated, r, fake_fps)
                writer.write(annotated)
                if show_preview:
                    cv2.imshow("YOLOv8 Video", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                frame_idx += 1
        finally:
            cap.release()
            writer.release()
            if show_preview:
                cv2.destroyWindow("YOLOv8 Video")

        return output_path
