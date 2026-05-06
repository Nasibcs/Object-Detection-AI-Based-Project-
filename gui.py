"""
Modern Tkinter desktop UI for real-time YOLOv8 webcam detection.

Threading model (required for stable Tkinter + OpenCV):
  • Main thread: Tk event loop only — Canvas/Label updates, ``after()`` polling.
  • Daemon worker thread: ``cv2.VideoCapture``, Ultralytics inference, queue push.
  • Never call ``cv2.imshow`` from GUI mode; never block the main thread with a capture loop.

Tcl ``invalid command name "200"`` / ``"198"`` on Windows:
  • **Scale:** never ``command=`` on ``tk.Scale``; use ``DoubleVar.trace_add("write", ...)``.
  • **Buttons:** avoid ``Canvas(width=N)`` PIL fake buttons (numbers surfaced as Tcl errors); use
    ``tk.Button`` / ``tk.Label``.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from detection import ObjectDetector
from utils import (
    FPSCounter,
    DetectionHistory,
    counts_from_yolo_result,
    draw_fps_and_stats,
    ensure_output_dir,
    format_counts_line,
    merge_counts,
    timestamp_suffix,
)

# --- Theme (dark, high contrast) ---
BG_ROOT = "#0f1419"
BG_PANEL = "#1a2332"
BG_ELEVATED = "#243447"
FG = "#e7ecf3"
FG_MUTED = "#8b9cb3"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#60a5fa"
DANGER = "#ef4444"
SUCCESS = "#22c55e"


def _flat_button(
    parent: tk.Widget,
    text: str,
    command,
    *,
    bg: str = ACCENT,
    active_bg: str = ACCENT_HOVER,
) -> tk.Button:
    """
    Stable flat button using ``tk.Button`` — avoids ``Canvas(width=…)`` which on some
    Windows Tcl/Tk builds triggered ``invalid command name "198"`` / ``200`` (numeric Tcl IDs).
    """
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Segoe UI", 10, "bold"),
        bg=bg,
        fg="#ffffff",
        activebackground=active_bg,
        activeforeground="#ffffff",
        relief=tk.FLAT,
        borderwidth=0,
        highlightthickness=0,
        cursor="hand2",
        padx=18,
        pady=10,
    )


def _camera_icon(parent: tk.Widget, command) -> tk.Label:
    """Large clickable camera emoji — Label + binds (no Canvas pixel width pitfalls)."""
    lab = tk.Label(
        parent,
        text="\U0001f4f7",
        font=("Segoe UI Emoji", 52),
        bg=BG_ELEVATED,
        fg=FG,
        cursor="hand2",
        highlightthickness=2,
        highlightbackground=ACCENT,
    )

    def _click(_e=None) -> None:
        if callable(command):
            command()

    def _enter(_e=None) -> None:
        lab.configure(bg="#2d3f56")

    def _leave(_e=None) -> None:
        lab.configure(bg=BG_ELEVATED)

    lab.bind("<Button-1>", _click)
    lab.bind("<Enter>", _enter)
    lab.bind("<Leave>", _leave)
    return lab


class DetectionApp(tk.Tk):
    """Main application: welcome screen → live detection workspace."""

    def __init__(self) -> None:
        super().__init__()
        self.title("YOLO Vision — Object Detection")
        self.minsize(960, 640)
        self.geometry("1040x700")
        self.configure(bg=BG_ROOT)

        ensure_output_dir(config.OUTPUT_DIR)

        self.detector = ObjectDetector()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._fps = FPSCounter()
        self._cumulative_events: dict[str, int] = {}
        self._cum_lock = threading.Lock()
        self._history = DetectionHistory()
        self._photo_ref: ImageTk.PhotoImage | None = None
        self._last_frame: np.ndarray | None = None

        # Lifecycle: stop scheduling ``after()`` callbacks after destroy begins
        self._closing = False
        self._poll_after_id: str | None = None
        self._conf_trace_id: str | None = None

        self._apply_theme()
        self._welcome_container = ttk.Frame(self)
        self._main_container = ttk.Frame(self)

        self._build_welcome()
        self._build_main()

        self._welcome_container.pack(fill=tk.BOTH, expand=True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_preview_poll()

    # --- Theme -----------------------------------------------------------------
    def _apply_theme(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=BG_ROOT, foreground=FG, fieldbackground=BG_ELEVATED)
        style.configure("TFrame", background=BG_ROOT)
        style.configure("Card.TFrame", background=BG_PANEL)
        style.configure("TLabel", background=BG_ROOT, foreground=FG, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG_PANEL, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 22, "bold"),
            foreground=FG,
            background=BG_PANEL,
        )
        style.configure("TLabelframe", background=BG_PANEL, foreground=FG)
        style.configure(
            "TLabelframe.Label",
            background=BG_PANEL,
            foreground=ACCENT,
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "TCombobox",
            fieldbackground=BG_ELEVATED,
            background=BG_ELEVATED,
            foreground=FG,
            arrowcolor=FG,
            borderwidth=0,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_ELEVATED)],
            selectbackground=[("readonly", BG_ELEVATED)],
        )
        style.configure(
            "Horizontal.TScale",
            background=BG_PANEL,
            troughcolor=BG_ELEVATED,
            sliderrelief=tk.FLAT,
        )
        style.configure("Status.TLabel", background=BG_ELEVATED, foreground=SUCCESS, font=("Segoe UI", 10))
        style.configure("Hist.TLabel", background=BG_PANEL, foreground=FG, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG_PANEL, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("TCheckbutton", background=BG_PANEL, foreground=FG)

    # --- Welcome screen --------------------------------------------------------
    def _build_welcome(self) -> None:
        outer = ttk.Frame(self._welcome_container, style="TFrame", padding=48)
        outer.pack(fill=tk.BOTH, expand=True)

        card = ttk.Frame(outer, style="Card.TFrame", padding=40)
        card.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        tit = ttk.Label(card, text="YOLO Vision", style="Title.TLabel")
        tit.pack(pady=(0, 8))
        ttk.Label(
            card,
            text="Real-time object detection with Ultralytics YOLOv8\nOpenCV + Tkinter — university AI project",
            justify=tk.CENTER,
            style="Hist.TLabel",
            font=("Segoe UI", 11),
        ).pack(pady=(0, 28))

        intro_canvas = tk.Canvas(
            card,
            width=120,
            height=120,
            highlightthickness=0,
            bg=BG_PANEL,
            cursor="hand2",
        )
        intro_canvas.pack(pady=(0, 20))
        cx, cy = 60, 60
        intro_canvas.create_oval(10, 10, 110, 110, fill=BG_ELEVATED, outline=ACCENT, width=2)
        intro_canvas.create_text(cx, cy, text="\U0001f4f7", font=("Segoe UI Emoji", 44))
        intro_canvas.bind("<Button-1>", lambda e: self._go_main())

        go_btn = _flat_button(card, "  Get Started  ", self._go_main)
        go_btn.pack(pady=8)
        ttk.Label(
            card,
            text="Tip: use the large camera on the next screen to start",
            style="Muted.TLabel",
        ).pack(pady=(16, 0))

    def _go_main(self) -> None:
        self._welcome_container.pack_forget()
        self._main_container.pack(fill=tk.BOTH, expand=True)

    # --- Main workspace --------------------------------------------------------
    def _build_main(self) -> None:
        root = ttk.Frame(self._main_container, padding=(16, 12))
        root.pack(fill=tk.BOTH, expand=True)

        # Top toolbar
        bar = ttk.Frame(root, style="Card.TFrame", padding=(16, 12))
        bar.pack(fill=tk.X, pady=(0, 12))

        ttk.Label(bar, text="Model", style="TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self.model_var = tk.StringVar(value=config.DEFAULT_MODEL)
        self.model_combo = ttk.Combobox(
            bar,
            textvariable=self.model_var,
            values=config.YOLO_MODEL_CHOICES,
            width=14,
            state="readonly",
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 24))

        ttk.Label(bar, text="Confidence", style="TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self.conf_var = tk.DoubleVar(value=config.DEFAULT_CONFIDENCE)
        # CRITICAL: do not set ``command=`` on tk.Scale — on some Windows Tcl/Tk versions that
        # registers a Tcl callback that collides with ``-length`` and raises invalid command "200".
        # Only use ``variable=`` + trace_add on the DoubleVar (runs in Python, not as Tcl script).
        self.conf_scale = tk.Scale(
            bar,
            from_=config.CONFIDENCE_MIN,
            to=config.CONFIDENCE_MAX,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.conf_var,
            length=180,
            showvalue=0,
            bg=BG_ELEVATED,
            fg=FG,
            troughcolor=BG_PANEL,
            highlightthickness=0,
        )
        self.conf_scale.pack(side=tk.LEFT, padx=(0, 8))
        self.conf_label = ttk.Label(bar, text=self._conf_text(), style="TLabel")
        self.conf_label.pack(side=tk.LEFT, padx=(0, 16))
        self._conf_trace_id = self.conf_var.trace_add("write", self._on_confidence_var_write)

        self.status_var = tk.StringVar(value="Stopped — press Start or tap the camera icon")
        ttk.Label(bar, textvariable=self.status_var, style="Status.TLabel", padding=(12, 6)).pack(
            side=tk.RIGHT
        )

        body = ttk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True)

        # Video + history
        video_wrap = ttk.Frame(body, style="Card.TFrame", padding=8)
        video_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.preview_canvas = tk.Canvas(
            video_wrap,
            bg="#0a0e14",
            highlightthickness=1,
            highlightbackground=BG_ELEVATED,
            height=420,
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.create_text(
            10,
            10,
            anchor=tk.NW,
            text="Live feed",
            fill=FG_MUTED,
            font=("Segoe UI", 10),
            tags="placeholder",
        )

        hist = ttk.LabelFrame(body, text=" Detection history ", padding=12, style="TLabelframe")
        hist.pack(side=tk.RIGHT, fill=tk.Y)
        hist.configure(width=240)
        self.history_frames_var = tk.StringVar(value="Frames: 0")
        self.history_total_var = tk.StringVar(value="Total boxes (session): 0")
        ttk.Label(hist, textvariable=self.history_frames_var, style="Hist.TLabel").pack(anchor=tk.W)
        ttk.Label(hist, textvariable=self.history_total_var, style="Hist.TLabel").pack(
            anchor=tk.W,
            pady=(8, 4),
        )
        self.history_text = tk.Text(
            hist,
            width=28,
            height=22,
            wrap=tk.WORD,
            bg=BG_ELEVATED,
            fg=FG,
            insertbackground=FG,
            font=("Consolas", 9),
            relief=tk.FLAT,
            borderwidth=0,
            state=tk.DISABLED,
        )
        self.history_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        # Controls: big camera + start / stop / snapshot + record
        ctrl = ttk.Frame(root, style="Card.TFrame", padding=(20, 16))
        ctrl.pack(fill=tk.X, pady=(12, 0))

        row1 = ttk.Frame(ctrl, style="Card.TFrame")
        row1.pack()
        self.camera_icon = _camera_icon(row1, self._start_camera)
        self.camera_icon.pack(ipadx=20, ipady=20)

        row2 = ttk.Frame(ctrl, style="Card.TFrame")
        row2.pack(pady=(16, 0))

        self.start_btn = _flat_button(row2, " \u25b6  Start camera ", self._start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=8)

        self.stop_btn = _flat_button(
            row2,
            " \u25a0  Stop camera ",
            self._stop_camera,
            bg=DANGER,
            active_bg="#f87171",
        )
        self.stop_btn.pack(side=tk.LEFT, padx=8)

        snap_btn = _flat_button(
            row2,
            " \U0001f4f8  Snapshot ",
            self._save_snapshot,
            bg="#6366f1",
            active_bg="#818cf8",
        )
        snap_btn.pack(side=tk.LEFT, padx=8)

        rec_frame = ttk.Frame(row2, style="Card.TFrame")
        rec_frame.pack(side=tk.LEFT, padx=(24, 0))
        self.record_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            rec_frame,
            text="Save MP4 to outputs",
            variable=self.record_var,
            style="TCheckbutton",
        ).pack(side=tk.LEFT)

    def _conf_text(self) -> str:
        return f"{self.conf_var.get():.2f}"

    def _on_confidence_var_write(self, *_args: object) -> None:
        """Fired when the user moves the slider (``DoubleVar`` updates). Main thread only."""
        if self._closing:
            return
        try:
            self._sync_thresholds()
        except tk.TclError:
            pass

    def _sync_thresholds(self) -> None:
        if self._closing:
            return
        self.conf_label.configure(text=self._conf_text())
        self.detector.set_thresholds(float(self.conf_var.get()), config.DEFAULT_IOU)

    def _safe_ui(self, fn) -> None:
        """Run ``fn`` on the Tk main thread; no-op if the window is closing / destroyed."""
        if self._closing:
            return

        def _run() -> None:
            if self._closing:
                return
            try:
                fn()
            except tk.TclError:
                pass

        try:
            self.after(0, _run)
        except tk.TclError:
            pass

    def _schedule_preview_poll(self) -> None:
        """Recurring UI poll for frames queued by the worker (main thread only)."""
        if self._closing:
            return
        try:
            self._poll_after_id = self.after(30, self._drain_preview_queue)
        except tk.TclError:
            self._poll_after_id = None

    def _reload_model(self) -> None:
        name = self.model_var.get().strip()
        if not name:
            return
        self.status_var.set(f"Loading {name}…")
        self.update_idletasks()
        try:
            self.detector.load_model(name)
            self.status_var.set(f"Model ready: {name}")
        except Exception as e:
            messagebox.showerror("Model error", str(e))
            self.status_var.set("Model load failed")

    def _start_camera(self) -> None:
        """Begin webcam capture + inference on a worker thread (same as large camera icon)."""
        if self._worker and self._worker.is_alive():
            self.status_var.set("Already running")
            return

        self._reload_model()
        self._sync_thresholds()
        self._stop_event.clear()
        self._fps.reset()
        with self._cum_lock:
            self._cumulative_events.clear()
        self._history.reset()
        self._update_history_panel()

        self._worker = threading.Thread(target=self._capture_loop, daemon=True)
        self._worker.start()
        self.status_var.set("Running")
        self.preview_canvas.delete("placeholder")

    def _stop_camera(self) -> None:
        self._stop_event.set()
        self.status_var.set("Stopping…")

    def _capture_loop(self) -> None:
        """
        Open default webcam (index 0), run YOLO each frame, push RGB-sized frames to GUI queue.
        Safe shutdown via ``self._stop_event``; always releases the capture device.

        Per-frame ``DetectionHistory`` updates run on the UI thread when frames are dequeued.
        Cumulative overlay totals are merged under ``_cum_lock`` in this thread.
        """
        cam_idx = config.DEFAULT_CAMERA_INDEX
        cap = cv2.VideoCapture(cam_idx)
        writer: cv2.VideoWriter | None = None
        out_path: str | None = None
        # Snapshot checkbox at start so behaviour is stable for the whole session
        record_session = self.record_var.get()

        if not cap.isOpened():
            self._safe_ui(
                lambda: messagebox.showerror("Camera", f"Could not open webcam index {cam_idx}."),
            )
            self._safe_ui(lambda: self._capture_thread_finished(None))
            return

        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break

                annotated, r = self.detector.predict_frame(frame)
                frame_counts = counts_from_yolo_result(r)

                fps_val = self._fps.tick()
                with self._cum_lock:
                    merge_counts(self._cumulative_events, frame_counts)
                    cum_copy = dict(self._cumulative_events)
                display = draw_fps_and_stats(
                    annotated,
                    fps_val,
                    frame_counts,
                    cum_copy,
                )

                if record_session:
                    if writer is None:
                        ensure_output_dir(config.OUTPUT_DIR)
                        out_path = str(config.OUTPUT_DIR / f"session_{timestamp_suffix()}.mp4")
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(out_path, fourcc, min(fps_src, 30.0), (w, h))
                    writer.write(display)

                try:
                    self._frame_queue.put_nowait((display, frame_counts))
                except queue.Full:
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._frame_queue.put_nowait((display, frame_counts))
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            saved = out_path if record_session and out_path else None
            self._safe_ui(lambda s=saved: self._capture_thread_finished(s))

    def _capture_thread_finished(self, recording_path: str | None) -> None:
        """UI refresh after the capture thread exits (stop, error, or end of stream)."""
        if recording_path:
            self.status_var.set(f"Stopped — video saved: {recording_path}")
        else:
            self.status_var.set("Stopped")

    def _drain_preview_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                display, frame_counts = self._frame_queue.get_nowait()
                self._last_frame = display.copy()
                self._history.record_frame(frame_counts)
                self._show_frame(display)
                self._update_history_panel()
        except queue.Empty:
            pass
        self._schedule_preview_poll()

    def _show_frame(self, frame_bgr: np.ndarray) -> None:
        if self._closing:
            return
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.preview_canvas.update_idletasks()
            cw = max(self.preview_canvas.winfo_width(), 320)
            ch = max(self.preview_canvas.winfo_height(), 240)
            scale = min(cw / w, ch / h, 1.0)
            nw, nh = int(w * scale), int(h * scale)
            if nw < 1 or nh < 1:
                return
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            img = Image.fromarray(rgb)
            self._photo_ref = ImageTk.PhotoImage(image=img)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)
        except tk.TclError:
            pass

    def _update_history_panel(self) -> None:
        if self._closing:
            return
        try:
            self.history_frames_var.set(f"Frames: {self._history.frames_processed}")
            self.history_total_var.set(f"Total boxes (session): {self._history.total_instances}")
            lines = [
                f"{name}: {c}"
                for name, c in sorted(self._history.per_class.items(), key=lambda x: (-x[1], x[0]))
            ]
            text = "\n".join(lines) if lines else "(no detections yet)"
            self.history_text.configure(state=tk.NORMAL)
            self.history_text.delete("1.0", tk.END)
            self.history_text.insert(tk.END, text)
            self.history_text.configure(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _save_snapshot(self) -> None:
        if self._last_frame is None:
            messagebox.showinfo("Snapshot", "Start the camera first, or wait for a frame.")
            return
        ensure_output_dir(config.OUTPUT_DIR)
        path = config.OUTPUT_DIR / f"snapshot_{timestamp_suffix()}.jpg"
        cv2.imwrite(str(path), self._last_frame)
        self.status_var.set(f"Snapshot saved: {path.name}")

    def _on_close(self) -> None:
        self._closing = True
        if self._conf_trace_id is not None:
            try:
                self.conf_var.trace_remove("write", self._conf_trace_id)
            except (tk.TclError, ValueError):
                pass
            self._conf_trace_id = None
        self._stop_event.set()
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except (tk.TclError, ValueError):
                pass
            self._poll_after_id = None
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=4.0)
        try:
            self.destroy()
        except tk.TclError:
            pass


def run_gui() -> None:
    app = DetectionApp()
    app.mainloop()
