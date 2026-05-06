"""
Entry point for the Advanced Object Detection project.

Run without arguments to open the Tkinter GUI. Use CLI flags for batch runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

import config
from detection import ObjectDetector
from utils import FPSCounter, counts_from_yolo_result, draw_fps_and_stats, ensure_output_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLOv8 multi-object detection (images, webcam, video).",
    )
    p.add_argument(
        "--model",
        "-m",
        default=config.DEFAULT_MODEL,
        help=f"Ultralytics weights (default: {config.DEFAULT_MODEL}).",
    )
    p.add_argument("--conf", type=float, default=config.DEFAULT_CONFIDENCE, help="Confidence threshold.")
    p.add_argument("--camera", type=int, default=config.DEFAULT_CAMERA_INDEX, help="Webcam index.")
    p.add_argument("--image", "-i", type=str, default=None, help="Run on a single image and save to outputs.")
    p.add_argument("--video", "-v", type=str, default=None, help="Run on a video file and save annotated MP4.")
    p.add_argument(
        "--webcam",
        "-w",
        action="store_true",
        help="Run live webcam detection (OpenCV window; press Q to quit).",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="With --webcam, do not write an MP4 to outputs.",
    )
    p.add_argument(
        "--gui",
        "-g",
        action="store_true",
        help="Open Tkinter UI (also the default when no --image / --video / --webcam).",
    )
    return p.parse_args()


def run_webcam_cli(detector: ObjectDetector, camera_index: int, save: bool) -> None:
    """Headless OpenCV loop with FPS overlay and optional recording."""
    ensure_output_dir(config.OUTPUT_DIR)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: cannot open camera index {camera_index}", file=sys.stderr)
        sys.exit(1)

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if save:
        from utils import timestamp_suffix

        out = config.OUTPUT_DIR / f"webcam_cli_{timestamp_suffix()}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, min(fps_src, 30.0), (w, h))
        print(f"Recording to {out}")

    fps_meter = FPSCounter()
    cumulative: dict[str, int] = {}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, r = detector.predict_frame(frame)
            fc = counts_from_yolo_result(r)
            for k, v in fc.items():
                cumulative[k] = cumulative.get(k, 0) + v
            v_fps = fps_meter.tick()
            display = draw_fps_and_stats(annotated, v_fps, fc, cumulative)
            if writer:
                writer.write(display)
            cv2.imshow("YOLOv8 — press Q to quit", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()

    if args.image:
        detector = ObjectDetector(model_path=args.model, conf=args.conf, iou=config.DEFAULT_IOU)
        path = Path(args.image)
        if not path.is_file():
            print(f"Not found: {path}", file=sys.stderr)
            sys.exit(1)
        _, saved, r = detector.process_image_file(path, save=True)
        print(f"Saved: {saved}")
        print("Counts:", counts_from_yolo_result(r))
        return

    if args.video:
        detector = ObjectDetector(model_path=args.model, conf=args.conf, iou=config.DEFAULT_IOU)
        path = Path(args.video)
        if not path.is_file():
            print(f"Not found: {path}", file=sys.stderr)
            sys.exit(1)
        out = detector.process_video_file(path, show_preview=True)
        print(f"Written: {out}")
        return

    if args.webcam:
        detector = ObjectDetector(model_path=args.model, conf=args.conf, iou=config.DEFAULT_IOU)
        run_webcam_cli(detector, args.camera, save=not args.no_save)
        return

    from gui import run_gui

    run_gui()


if __name__ == "__main__":
    # Run without a console window (Windows):  pythonw main.py
    try:
        main()
    except Exception as exc:
        try:
            import tkinter as tk
            from tkinter import messagebox

            _root = tk.Tk()
            _root.withdraw()
            messagebox.showerror("Advanced Object Detection", str(exc))
            _root.destroy()
        except Exception:
            pass
        import sys

        sys.exit(1)
