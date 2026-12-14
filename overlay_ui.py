"""
overlay_ui.py - Translation overlays that preserve the detected text area.
"""

from __future__ import annotations

import tkinter as tk

from mangalens_types import TextRegion


def _justify_from_alignment(alignment: str) -> str:
    return "left" if alignment == "left" else "center"


def _anchor_from_alignment(alignment: str) -> str:
    return "nw" if alignment == "left" else "center"


def _best_font_size(
    root: tk.Misc,
    text: str,
    box_w: int,
    box_h: int,
    padding: int,
    family: str,
    alignment: str,
    weight: str = "bold",
    min_size: int = 8,
    max_size: int = 34,
) -> int:
    probe = tk.Label(root)
    justify = _justify_from_alignment(alignment)
    wrap = max(box_w - (padding * 2), 24)
    lo, hi, best = min_size, max_size, min_size

    while lo <= hi:
        mid = (lo + hi) // 2
        probe.config(
            text=text,
            font=(family, mid, weight),
            wraplength=wrap,
            justify=justify,
        )
        probe.update_idletasks()
        if probe.winfo_reqheight() <= max(box_h - (padding * 2), 20):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    probe.destroy()
    return best


class TranslationOverlayManager:
    def __init__(self, root: tk.Tk | None = None) -> None:
        self._owns_root = root is None
        self.root = root or tk.Tk()
        if self._owns_root:
            self.root.withdraw()
        self._active: dict[str, tk.Toplevel] = {}
        self._last_regions: dict[str, TextRegion] = {}
        self._visible = True

    def update_regions(self, regions: list[TextRegion], grid: int = 12) -> None:
        current_keys: set[str] = set()
        for region in regions:
            key = region.key(grid=grid)
            matched_key = key if key in self._active else self._find_similar_key(region, grid=grid)
            current_keys.add(key)
            if matched_key and matched_key in self._active:
                window = self._active.pop(matched_key)
                self._last_regions.pop(matched_key, None)
                self._refresh_window(window, region)
                self._active[key] = window
                self._last_regions[key] = region
                continue
            self._active[key] = self._build_window(region)
            self._last_regions[key] = region

        stale = set(self._active) - current_keys
        for key in stale:
            window = self._active.pop(key)
            self._last_regions.pop(key, None)
            try:
                window.destroy()
            except Exception:
                pass

        self.show()

    def clear(self) -> None:
        for key, window in list(self._active.items()):
            try:
                window.destroy()
            except Exception:
                pass
            self._active.pop(key, None)
            self._last_regions.pop(key, None)

    def has_active(self) -> bool:
        return bool(self._active)

    def hide(self) -> None:
        self._visible = False
        for window in self._active.values():
            try:
                window.withdraw()
            except Exception:
                pass

    def show(self) -> None:
        self._visible = True
        for window in self._active.values():
            try:
                window.deiconify()
                window.lift()
            except Exception:
                pass

    def is_visible(self) -> bool:
        return self._visible and self.has_active()

    def destroy(self) -> None:
        self.clear()
        if self._owns_root:
            try:
                self.root.destroy()
            except Exception:
                pass

    def _find_similar_key(self, region: TextRegion, grid: int = 12) -> str | None:
        anchor = (region.translation or region.source_text).strip().lower()[:40]
        if not anchor:
            return None
        max_shift = max(24, grid * 3)
        max_size_delta = max(24, grid * 3)
        for key, previous in self._last_regions.items():
            previous_anchor = (previous.translation or previous.source_text).strip().lower()[:40]
            if previous_anchor != anchor:
                continue
            if abs(previous.x - region.x) > max_shift or abs(previous.y - region.y) > max_shift:
                continue
            if abs(previous.width - region.width) > max_size_delta or abs(previous.height - region.height) > max_size_delta:
                continue
            return key
        return None

    def run(self) -> None:
        self.root.mainloop()

    def _build_window(self, region: TextRegion) -> tk.Toplevel:
        window = tk.Toplevel(self.root)
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.attributes("-alpha", region.style.opacity)
        self._refresh_window(window, region)
        if not self._visible:
            try:
                window.withdraw()
            except Exception:
                pass
        return window

    def _refresh_window(self, window: tk.Toplevel, region: TextRegion) -> None:
        for child in window.winfo_children():
            child.destroy()

        style = region.style
        width = max(region.width, 30)
        height = max(region.height, 20)
        padding = max(style.padding, 2)
        justify = _justify_from_alignment(style.alignment)
        anchor = _anchor_from_alignment(style.alignment)
        wrap = max(width - (padding * 2), 24)
        font_weight = "normal" if region.kind == "novel_text" else "bold"
        font_size = _best_font_size(
            self.root,
            region.translation,
            width,
            height,
            padding,
            style.font_family,
            style.alignment,
            weight=font_weight,
            min_size=10 if region.kind == "novel_text" else 8,
            max_size=30 if region.kind == "novel_text" else 34,
        )

        window.configure(bg=style.bg_color)
        window.attributes("-alpha", style.opacity)
        window.geometry(f"{width}x{height}+{region.x}+{region.y}")

        frame = tk.Frame(window, bg=style.bg_color)
        frame.pack(fill="both", expand=True)

        label = tk.Label(
            frame,
            text=region.translation,
            font=(style.font_family, font_size, font_weight),
            fg=style.text_color,
            bg=style.bg_color,
            wraplength=wrap,
            justify=justify,
            anchor=anchor,
            padx=padding,
            pady=padding,
        )
        label.pack(fill="both", expand=True)


class BlockMarkerManager:
    """Tiny numbered badges drawn next to detected paragraph blocks.

    Used by panel mode so a user can match a side-panel card ("Block 3")
    back to the Japanese paragraph it came from — they see badge "3" on
    the screen and look up Block 3 in the panel. Markers are small
    (28×24 px), high-contrast, and positioned just left of each block's
    top-left corner.
    """

    _BADGE_BG = "#1f6feb"
    _BADGE_FG = "#ffffff"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self._active: list[tk.Toplevel] = []
        self._visible = True

    def update(self, regions: list) -> None:
        """Replace the visible badge set with one badge per region.

        ``regions`` is iterable of TextRegion-shaped objects (we read
        ``.x`` and ``.y``); the badge label is the 1-based index in
        reading-order (regions should already be sorted top→bottom by
        the caller).
        """
        self.clear()
        if not self._visible:
            return
        for index, region in enumerate(regions, start=1):
            try:
                win = tk.Toplevel(self.root)
                win.overrideredirect(True)
                win.attributes("-topmost", True)
                try:
                    win.attributes("-alpha", 0.92)
                except tk.TclError:
                    pass
                badge_w, badge_h = 28, 24
                # Anchor badge to the LEFT of the block so it doesn't
                # cover the source text. If the block hugs the left edge,
                # tuck the badge inside instead.
                offset_x = max(0, int(region.x) - badge_w - 6)
                if offset_x < 4:
                    offset_x = max(0, int(region.x) + 4)
                offset_y = max(0, int(region.y))
                win.geometry(f"{badge_w}x{badge_h}+{offset_x}+{offset_y}")
                label = tk.Label(
                    win,
                    text=str(index),
                    bg=self._BADGE_BG,
                    fg=self._BADGE_FG,
                    font=("Segoe UI", 11, "bold"),
                    padx=0,
                    pady=0,
                    borderwidth=0,
                    highlightthickness=0,
                )
                label.pack(fill="both", expand=True)
                self._active.append(win)
            except Exception:
                # A single failed badge should never abort the rest.
                continue

    def clear(self) -> None:
        for win in self._active:
            try:
                win.destroy()
            except Exception:
                pass
        self._active = []

    def hide(self) -> None:
        self._visible = False
        for win in self._active:
            try:
                win.withdraw()
            except Exception:
                pass

    def show(self) -> None:
        self._visible = True
        for win in self._active:
            try:
                win.deiconify()
                win.lift()
            except Exception:
                pass


def spawn_multiple_bubbles(bubble_data_list: list[dict]) -> None:
    regions = []
    for bubble in bubble_data_list:
        regions.append(
            TextRegion(
                source_text=str(bubble.get("source_text", "")),
                translation=str(bubble.get("translation", "")),
                x=int(bubble["x"]),
                y=int(bubble["y"]),
                width=int(bubble["width"]),
                height=int(bubble["height"]),
            )
        )

    manager = TranslationOverlayManager()
    manager.update_regions(regions)
    manager.run()
