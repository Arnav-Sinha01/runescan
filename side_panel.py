"""Docked side panel that lists translations alongside the scanned content.

For long-form scrolling content (web novels, light novels) pixel-anchored
overlays fight the scroll: by the time the pipeline catches up, the
underlying text has moved. The side panel renders translations in a
fixed-position window the user reads independently — no alignment
problem because the panel doesn't try to anchor to anything.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

from mangalens_types import TextRegion

_PANEL_BG = "#0f1217"
_PANEL_BORDER = "#1f242e"
_CARD_BG = "#161b22"
_CARD_BORDER = "#283041"
_TEXT_PRIMARY = "#e6edf3"
_TEXT_MUTED = "#8b949e"
_HEADER_BG = "#161b22"
# Match BlockMarkerManager._BADGE_BG in overlay_ui.py so the on-screen
# badge "3" and the card's badge "3" share the same colour.
_BADGE_COLOR = "#1f6feb"


class TranslationSidePanel:
    """A Toplevel scrollable list of translation cards.

    Lifetime: created with the main app, kept hidden until ``show()`` is
    called (typically when entering panel mode). ``update_regions()``
    replaces the visible card list with fresh translations from the
    current scan cycle. ``clear()`` empties the list. ``hide()`` retracts
    the window without destroying it so the same instance can be re-shown
    when the user toggles modes.
    """

    def __init__(self, root: tk.Tk, on_close=None) -> None:
        self._root = root
        self._on_close = on_close
        self._window: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._inner_frame: tk.Frame | None = None
        self._status_label: tk.Label | None = None
        self._scrollbar: tk.Scrollbar | None = None
        self._last_regions: list[TextRegion] = []
        # Accumulating session history: every unique source paragraph
        # gets one card that survives scrolls / re-scans. Keyed on a
        # normalised source-text fingerprint so we dedupe re-encounters
        # of the same paragraph from a slightly shifted capture.
        self._history: list[TextRegion] = []
        self._history_keys: set[str] = set()

    # ---- lifecycle ---------------------------------------------------

    def _ensure_window(self) -> None:
        if self._window is not None:
            return
        win = tk.Toplevel(self._root)
        win.title("RuneScan — Translations")
        win.configure(bg=_PANEL_BG)
        win.protocol("WM_DELETE_WINDOW", self._on_user_close)
        # Dock to the right edge of the primary monitor at startup; user
        # can drag it elsewhere afterwards. 420×800 is roomy enough for
        # paragraphs without forcing wrap on every line.
        try:
            screen_w = self._root.winfo_screenwidth()
            screen_h = self._root.winfo_screenheight()
            width, height = 420, min(820, screen_h - 80)
            x = max(0, screen_w - width - 24)
            y = 40
            win.geometry(f"{width}x{height}+{x}+{y}")
        except Exception:
            win.geometry("420x800")

        header = tk.Frame(win, bg=_HEADER_BG, padx=14, pady=10)
        header.pack(fill=tk.X, side=tk.TOP)

        title_row = tk.Frame(header, bg=_HEADER_BG)
        title_row.pack(fill=tk.X)
        title = tk.Label(
            title_row,
            text="Translations",
            bg=_HEADER_BG,
            fg=_TEXT_PRIMARY,
            font=tkfont.Font(family="Segoe UI", size=13, weight="bold"),
        )
        title.pack(side=tk.LEFT, anchor=tk.W)
        clear_btn = tk.Button(
            title_row,
            text="Clear",
            command=self.reset_history,
            bg=_CARD_BG,
            fg=_TEXT_PRIMARY,
            activebackground=_BADGE_COLOR,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            borderwidth=0,
            padx=10,
            pady=2,
            cursor="hand2",
            font=tkfont.Font(family="Segoe UI", size=9),
        )
        clear_btn.pack(side=tk.RIGHT)

        self._status_label = tk.Label(
            header,
            text="First scan can take 5-10s (cold OCR + LM warmup)...",
            bg=_HEADER_BG,
            fg=_TEXT_MUTED,
            font=tkfont.Font(family="Segoe UI", size=9),
            wraplength=380,
            anchor="w",
            justify="left",
        )
        self._status_label.pack(anchor=tk.W, pady=(2, 0))

        body = tk.Frame(win, bg=_PANEL_BG)
        body.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(
            body,
            bg=_PANEL_BG,
            highlightthickness=0,
            borderwidth=0,
        )
        scrollbar = tk.Scrollbar(body, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        inner = tk.Frame(canvas, bg=_PANEL_BG)
        canvas_window = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_configure(_event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event):
            canvas.itemconfigure(canvas_window, width=event.width)

        inner.bind("<Configure>", _on_inner_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        self._window = win
        self._canvas = canvas
        self._inner_frame = inner
        self._scrollbar = scrollbar
        win.withdraw()

    def show(self) -> None:
        self._ensure_window()
        if self._window is None:
            return
        self._window.deiconify()
        self._window.lift()

    def hide(self) -> None:
        if self._window is not None:
            self._window.withdraw()

    def destroy(self) -> None:
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception:
                pass
            self._window = None
        self._canvas = None
        self._inner_frame = None
        self._scrollbar = None
        self._status_label = None

    def is_visible(self) -> bool:
        return self._window is not None and self._window.state() != "withdrawn"

    # ---- content updates --------------------------------------------

    def set_status(self, text: str) -> None:
        """Update the panel header status line — call from main thread."""
        self._ensure_window()
        if self._status_label is not None:
            try:
                self._status_label.config(text=text)
            except Exception:
                pass

    @staticmethod
    def _dedupe_key(region: TextRegion) -> str:
        """Stable identity for a translated paragraph across re-scans.

        Uses the source text (case-folded, whitespace-collapsed) so a
        paragraph encountered at slightly shifted screen coordinates on
        a later scroll still resolves to the same card. Falls back to
        the translation if there's no source text.
        """
        anchor = (region.source_text or region.translation or "").strip().lower()
        return " ".join(anchor.split())

    def update_regions(self, regions: list[TextRegion]) -> None:
        """Merge the current scan's regions into the accumulating history.

        Every unique source paragraph survives across scrolls and re-scans
        — the user explicitly wanted nothing to be silently nuked when
        the next cycle finishes. Dedupe is by source text fingerprint so
        the same paragraph encountered at slightly different coordinates
        on the next capture doesn't produce a duplicate card.
        """
        self._ensure_window()
        if self._inner_frame is None:
            return

        added = 0
        for region in regions:
            translation = (region.translation or "").strip()
            if not translation:
                continue
            key = self._dedupe_key(region)
            if not key:
                continue
            if key in self._history_keys:
                continue
            self._history_keys.add(key)
            self._history.append(region)
            added += 1

        self._last_regions = list(regions)

        # Always re-render; cheap (a few dozen labels even on long sessions).
        for child in self._inner_frame.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass

        if not self._history:
            tk.Label(
                self._inner_frame,
                text="No translations yet — scroll the page or start scanning.",
                bg=_PANEL_BG,
                fg=_TEXT_MUTED,
                font=tkfont.Font(family="Segoe UI", size=10, slant="italic"),
                padx=18,
                pady=18,
                anchor="w",
                justify="left",
            ).pack(fill=tk.X)
        else:
            for index, region in enumerate(self._history, start=1):
                self._render_card(index, region)

        if self._status_label is not None:
            visible_now = len([
                region for region in regions
                if (region.translation or "").strip()
            ])
            self._status_label.config(
                text=f"{len(self._history)} total — +{added} new, {visible_now} on screen now"
            )

        if added > 0 and self._canvas is not None:
            # Scroll to the bottom so the user can see the cards that
            # just arrived rather than the older history at the top.
            self._canvas.update_idletasks()
            self._canvas.yview_moveto(1.0)

    def reset_history(self) -> None:
        """Wipe the accumulating card list — bound to the Clear button."""
        self._history = []
        self._history_keys.clear()
        self._last_regions = []
        if self._inner_frame is not None:
            for child in self._inner_frame.winfo_children():
                try:
                    child.destroy()
                except Exception:
                    pass
            tk.Label(
                self._inner_frame,
                text="Cleared. New translations will appear here.",
                bg=_PANEL_BG,
                fg=_TEXT_MUTED,
                font=tkfont.Font(family="Segoe UI", size=10, slant="italic"),
                padx=18,
                pady=18,
                anchor="w",
                justify="left",
            ).pack(fill=tk.X)
        if self._status_label is not None:
            self._status_label.config(text="History cleared.")

    def _render_card(self, index: int, region: TextRegion) -> None:
        if self._inner_frame is None:
            return
        card = tk.Frame(
            self._inner_frame,
            bg=_CARD_BG,
            highlightbackground=_CARD_BORDER,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        card.pack(fill=tk.X, padx=12, pady=(10 if index == 1 else 6, 0))

        # The badge here mirrors the on-screen marker the overlay layer
        # paints next to each detected block - same blue, same number -
        # so the user can scan the page, find badge "3", and look up
        # the matching card here without guessing.
        header_row = tk.Frame(card, bg=_CARD_BG)
        header_row.pack(fill=tk.X)
        badge = tk.Label(
            header_row,
            text=f" {index} ",
            bg=_BADGE_COLOR,
            fg="#ffffff",
            font=tkfont.Font(family="Segoe UI", size=10, weight="bold"),
            padx=4,
            pady=0,
        )
        badge.pack(side=tk.LEFT)
        order_hint = tk.Label(
            header_row,
            text=f"  Block {index} (top→bottom)",
            bg=_CARD_BG,
            fg=_TEXT_MUTED,
            font=tkfont.Font(family="Segoe UI", size=8),
            anchor="w",
        )
        order_hint.pack(side=tk.LEFT)

        translation_text = tk.Label(
            card,
            text=region.translation.strip(),
            bg=_CARD_BG,
            fg=_TEXT_PRIMARY,
            font=tkfont.Font(family="Segoe UI", size=11),
            anchor="w",
            justify="left",
            wraplength=360,
        )
        translation_text.pack(fill=tk.X, pady=(4, 0))

        if region.source_text and region.source_text.strip():
            source_label = tk.Label(
                card,
                text=region.source_text.strip(),
                bg=_CARD_BG,
                fg=_TEXT_MUTED,
                font=tkfont.Font(family="Segoe UI", size=9),
                anchor="w",
                justify="left",
                wraplength=360,
            )
            source_label.pack(fill=tk.X, pady=(6, 0))

    def clear(self) -> None:
        """Pause-state acknowledgement — keep accumulated cards visible.

        The user explicitly asked that translations don't get nuked when
        scanning stops. Use ``reset_history`` (or the Clear button) to
        wipe; this method only updates the status banner.
        """
        if self._status_label is not None:
            self._status_label.config(
                text=f"Paused. {len(self._history)} card(s) preserved — press Clear to reset."
            )
        self._last_regions = []

    def _on_user_close(self) -> None:
        self.hide()
        if callable(self._on_close):
            try:
                self._on_close()
            except Exception:
                pass
