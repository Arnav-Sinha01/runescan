"""
screen_grabber.py - Screen selection and capture utilities for MangaLens.
"""

from __future__ import annotations

import ctypes
import os
import tempfile
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageGrab

from mangalens_types import CaptureBounds

try:
    import mss  # type: ignore
except ImportError:
    mss = None


def _virtual_screen_bounds() -> CaptureBounds:
    if os.name == "nt":
        user32 = ctypes.windll.user32
        left = int(user32.GetSystemMetrics(76))
        top = int(user32.GetSystemMetrics(77))
        width = int(user32.GetSystemMetrics(78))
        height = int(user32.GetSystemMetrics(79))
        if width > 0 and height > 0:
            return CaptureBounds(x=left, y=top, width=width, height=height)

    image = ImageGrab.grab(all_screens=True)
    width, height = image.size
    return CaptureBounds(x=0, y=0, width=width, height=height)


def logical_space_bounds() -> CaptureBounds:
    return _virtual_screen_bounds()


def capture_space_bounds() -> CaptureBounds:
    if mss is not None:
        with mss.mss() as sct:
            virtual = sct.monitors[0]
            return CaptureBounds(
                x=int(virtual["left"]),
                y=int(virtual["top"]),
                width=int(virtual["width"]),
                height=int(virtual["height"]),
            )

    image = ImageGrab.grab(all_screens=True)
    width, height = image.size
    return CaptureBounds(x=0, y=0, width=width, height=height)


class RegionSelector:
    """
    Drag-select a screen area. When attached to an existing Tk root, it uses
    a temporary Toplevel so the main app can stay alive.
    """

    def __init__(self, master: tk.Misc | None = None) -> None:
        self.master = master
        self.result: CaptureBounds | None = None
        self._start: tuple[int, int] | None = None
        self._rect_id: int | None = None
        self._owns_root = master is None

    def run(self) -> CaptureBounds | None:
        overlay = tk.Tk() if self._owns_root else tk.Toplevel(self.master)
        bounds = _virtual_screen_bounds()
        overlay.overrideredirect(True)
        overlay.attributes("-alpha", 0.25)
        overlay.attributes("-topmost", True)
        overlay.configure(bg="black")
        overlay.geometry(f"{bounds.width}x{bounds.height}+{bounds.x}+{bounds.y}")
        overlay.title("Drag to select a reading region - ESC to cancel")
        overlay.lift()
        overlay.focus_force()

        canvas = tk.Canvas(overlay, cursor="crosshair", bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        def on_press(event: tk.Event) -> None:
            self._start = (event.x_root, event.y_root)
            if self._rect_id is not None:
                canvas.delete(self._rect_id)
                self._rect_id = None

        def on_drag(event: tk.Event) -> None:
            if not self._start:
                return
            x0, y0 = self._start
            cx0 = x0 - overlay.winfo_rootx()
            cy0 = y0 - overlay.winfo_rooty()
            cx1 = event.x_root - overlay.winfo_rootx()
            cy1 = event.y_root - overlay.winfo_rooty()
            if self._rect_id is not None:
                canvas.delete(self._rect_id)
            self._rect_id = canvas.create_rectangle(
                cx0,
                cy0,
                cx1,
                cy1,
                outline="#30d5ff",
                width=2,
            )

        def on_release(event: tk.Event) -> None:
            if not self._start:
                overlay.destroy()
                return
            x0, y0 = self._start
            x1, y1 = event.x_root, event.y_root
            x = min(x0, x1)
            y = min(y0, y1)
            width = abs(x1 - x0)
            height = abs(y1 - y0)
            if width > 10 and height > 10:
                self.result = CaptureBounds(x=x, y=y, width=width, height=height)
            overlay.destroy()

        overlay.bind("<ButtonPress-1>", on_press)
        overlay.bind("<B1-Motion>", on_drag)
        overlay.bind("<ButtonRelease-1>", on_release)
        overlay.bind("<Escape>", lambda _event: overlay.destroy())

        if self._owns_root:
            overlay.mainloop()
        else:
            overlay.grab_set()
            overlay.wait_window()
        return self.result


def _allocate_output_path(out_path: str | None = None) -> str:
    if out_path:
        return str(Path(out_path).resolve())
    fd, temp_path = tempfile.mkstemp(suffix=".png", prefix="mangalens_capture_")
    os.close(fd)
    return str(Path(temp_path).resolve())


def _save_monitor_capture(bounds: CaptureBounds, out_path: str | None = None) -> str:
    target = _allocate_output_path(out_path)
    if mss is not None:
        with mss.mss() as sct:
            raw = sct.grab(bounds.as_mss_monitor())
            image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            image.save(target, format="PNG", optimize=False, compress_level=1)
        return target

    image = ImageGrab.grab(bbox=bounds.as_bbox(), all_screens=True)
    image.save(target, format="PNG", optimize=False, compress_level=1)
    return target


def capture_region(
    x: int | CaptureBounds,
    y: int | None = None,
    w: int | None = None,
    h: int | None = None,
    out_path: str | None = None,
) -> str:
    if isinstance(x, CaptureBounds):
        bounds = x
    else:
        if y is None or w is None or h is None:
            raise ValueError("capture_region requires either CaptureBounds or x/y/w/h.")
        bounds = CaptureBounds(x=int(x), y=int(y), width=int(w), height=int(h))
    return _save_monitor_capture(bounds, out_path=out_path)


def capture_primary_monitor(out_path: str | None = None) -> tuple[str, CaptureBounds]:
    if mss is not None:
        with mss.mss() as sct:
            monitors = sct.monitors[1:] or [sct.monitors[0]]
            primary = next(
                (monitor for monitor in monitors if int(monitor.get("left", 0)) == 0 and int(monitor.get("top", 0)) == 0),
                monitors[0],
            )
            bounds = CaptureBounds(
                x=int(primary["left"]),
                y=int(primary["top"]),
                width=int(primary["width"]),
                height=int(primary["height"]),
            )
    else:
        bounds = capture_space_bounds()
    return _save_monitor_capture(bounds, out_path=out_path), bounds


def capture_full_desktop(out_path: str | None = None) -> tuple[str, CaptureBounds]:
    bounds = capture_space_bounds()
    return _save_monitor_capture(bounds, out_path=out_path), bounds


def grab_screen_region_interactive(master: tk.Misc | None = None) -> tuple[str, CaptureBounds] | None:
    selector = RegionSelector(master=master)
    bounds = selector.run()
    if bounds is None:
        return None
    return capture_region(bounds), bounds


if __name__ == "__main__":
    result = grab_screen_region_interactive()
    if result is None:
        print("[Grabber] Selection cancelled.")
    else:
        img_path, bounds = result
        print(f"[Grabber] Saved {img_path}")
        print(f"[Grabber] Bounds {bounds.label()}")
