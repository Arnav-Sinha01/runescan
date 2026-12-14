"""
app_controller.py - Desktop controller for RuneScan.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw

from mangalens_types import CaptureBounds, TextRegion
from ocr_backends import has_ocr_support
from overlay_ui import TranslationOverlayManager
from screen_grabber import (
    RegionSelector,
    capture_full_desktop,
    capture_region,
    capture_space_bounds,
    logical_space_bounds,
)
from translator_core import (
    LMStudioModelNotLoadedError,
    LMStudioModelRegistry,
    LMStudioUnavailableError,
    TranslationBackendError,
    VramBudgetExceededError,
    choose_preferred_model,
    estimate_vram_footprint,
    inspect_lmstudio_backend,
    invalidate_translation_caches,
    invalidate_vram_check_cache,
    is_likely_vision_model,
    lmstudio_load_model,
    lmstudio_unload_all,
    load_config,
    lookup_model_size_bytes,
    pre_flight_vram_check,
    resolve_model_name,
    save_config,
    translate_image,
    warm_translation_pipeline,
)

THEME = {
    "bg": "#08111f",
    "panel": "#121c2e",
    "panel_alt": "#0d1626",
    "border": "#23324c",
    "accent": "#3bd7ff",
    "accent_soft": "#1e90c2",
    "text": "#edf5ff",
    "muted": "#91a5c8",
    "success": "#35d07f",
    "warning": "#f4b54a",
    "danger": "#ff6b88",
    "button": "#17253b",
    "button_active": "#213552",
}

HUD_PLAY = "▶ Start"
HUD_STOP = "■ Stop"
HUD_OPEN = "▢ Open"
HUD_CLOSE = "✕ Close"
HUD_DOT = "\u25cf"

# Override mojibake-prone literals with explicit escapes so the HUD renders consistently.
HUD_PLAY = "\u25b6 Start"
HUD_STOP = "\u25a0 Stop"
HUD_OPEN = "\u25a2 Open"
HUD_CLOSE = "\u2715 Close"


class MiniHUD(tk.Toplevel):
    EXPANDED_WIDTH = 352
    EXPANDED_HEIGHT = 124
    COMPACT_WIDTH = 220
    COMPACT_HEIGHT = 56
    HEADER_HEIGHT = 22

    # Icon-only glyphs used in compact mode (single-character labels keep the
    # button targets large enough to click cleanly on the small footprint).
    COMPACT_PLAY = "▶"
    COMPACT_STOP = "■"
    COMPACT_OPEN = "▢"
    COMPACT_CLOSE = "✕"
    CHEVRON_DOWN = "▾"  # ▾ — collapse (expanded → compact)
    CHEVRON_UP = "▴"    # ▴ — expand (compact → expanded)

    def __init__(self, app: "RuneScanApp") -> None:
        super().__init__(app.root)
        self.app = app
        self._drag_start_x = 0
        self._drag_start_y = 0
        self._compact = bool(app.config.hud_compact)
        self._scanning = False
        self._status_state = "idle"

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.configure(bg=THEME["border"])
        self.withdraw()

        self._build()
        self._apply_layout()
        self._place_bottom_right()

    def _build(self) -> None:
        self.shell = tk.Frame(self, bg=THEME["panel"])
        self.shell.pack(fill="both", expand=True, padx=1, pady=1)

        # Header strip — the ONLY drag target. Buttons get their own clicks back
        # because they live outside this frame.
        self.header = tk.Frame(self.shell, bg=THEME["panel_alt"], height=self.HEADER_HEIGHT)
        self.header.pack(fill="x", side="top")
        self.header.pack_propagate(False)

        self.status_dot = tk.Label(
            self.header,
            text=HUD_DOT,
            bg=THEME["panel_alt"],
            fg=THEME["muted"],
            font=("Segoe UI", 11, "bold"),
            padx=8,
        )
        self.status_dot.pack(side="left")

        self.title_label = tk.Label(
            self.header,
            text="RuneScan",
            bg=THEME["panel_alt"],
            fg=THEME["accent"],
            font=("Segoe UI", 9, "bold"),
        )
        self.title_label.pack(side="left")

        self.chevron_label = tk.Label(
            self.header,
            text=self.CHEVRON_UP if self._compact else self.CHEVRON_DOWN,
            bg=THEME["panel_alt"],
            fg=THEME["muted"],
            font=("Segoe UI", 11, "bold"),
            padx=10,
            cursor="hand2",
        )
        self.chevron_label.pack(side="right")
        self.chevron_label.bind("<ButtonPress-1>", lambda _e: self._toggle_compact())

        # Body — only shown in expanded mode. Holds status + detail labels.
        self.body = tk.Frame(self.shell, bg=THEME["panel"])

        self.status_label = tk.Label(
            self.body,
            text="Idle",
            bg=THEME["panel"],
            fg=THEME["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.status_label.pack(fill="x", padx=10, pady=(6, 0))

        self.detail_label = tk.Label(
            self.body,
            text="No backend check yet",
            bg=THEME["panel"],
            fg=THEME["muted"],
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
        )
        self.detail_label.pack(fill="x", padx=10, pady=(0, 6))

        # Buttons row — always visible. Rebuilt by _apply_layout based on mode.
        self.buttons = tk.Frame(self.shell, bg=THEME["panel"])
        self.buttons.pack(fill="x", side="bottom", padx=6, pady=(2, 6))
        for index in range(4):
            self.buttons.columnconfigure(index, weight=1, uniform="hud")

        self.start_btn: tk.Button | None = None
        self.stop_btn: tk.Button | None = None
        self.open_btn: tk.Button | None = None
        self.close_btn: tk.Button | None = None

        # Restrict drag to the header strip — labels inside it inherit the bind
        # but interactive widgets (buttons, chevron) explicitly do not.
        for widget in (self.header, self.status_dot, self.title_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._drag)

    def _build_buttons(self) -> None:
        for child in self.buttons.winfo_children():
            child.destroy()

        if self._compact:
            self.start_btn = self._icon_button(
                self.buttons, self.COMPACT_PLAY, self.app.start_scan, icon_only=True
            )
            self.stop_btn = self._icon_button(
                self.buttons, self.COMPACT_STOP, self.app.pause_scan,
                fg=THEME["danger"], icon_only=True,
            )
            self.open_btn = self._icon_button(
                self.buttons, self.COMPACT_OPEN, self.app.show_main,
                fg=THEME["accent"], icon_only=True,
            )
            self.close_btn = self._icon_button(
                self.buttons, self.COMPACT_CLOSE, self.app._on_close,
                fg=THEME["danger"], icon_only=True,
            )
        else:
            self.start_btn = self._icon_button(self.buttons, HUD_PLAY, self.app.start_scan)
            self.stop_btn = self._icon_button(
                self.buttons, HUD_STOP, self.app.pause_scan, fg=THEME["danger"]
            )
            self.open_btn = self._icon_button(
                self.buttons, HUD_OPEN, self.app.show_main, fg=THEME["accent"]
            )
            self.close_btn = self._icon_button(
                self.buttons, HUD_CLOSE, self.app._on_close, fg=THEME["danger"]
            )

        self.start_btn.grid(row=0, column=0, padx=3, sticky="ew")
        self.stop_btn.grid(row=0, column=1, padx=3, sticky="ew")
        self.open_btn.grid(row=0, column=2, padx=3, sticky="ew")
        self.close_btn.grid(row=0, column=3, padx=3, sticky="ew")
        # Re-apply current scan tint to the freshly built buttons.
        self.set_scanning(self._scanning)

    def _apply_layout(self) -> None:
        """Show/hide the body frame and rebuild buttons for the current mode."""
        if self._compact:
            self.body.pack_forget()
            self.chevron_label.configure(text=self.CHEVRON_UP)
            width, height = self.COMPACT_WIDTH, self.COMPACT_HEIGHT
        else:
            # Re-pack body between header and buttons.
            self.body.pack(fill="both", expand=True, side="top", after=self.header)
            self.chevron_label.configure(text=self.CHEVRON_DOWN)
            width, height = self.EXPANDED_WIDTH, self.EXPANDED_HEIGHT

        self._build_buttons()
        try:
            self.update_idletasks()
            x = max(0, self.winfo_x())
            y = max(0, self.winfo_y())
            self.geometry(f"{width}x{height}+{x}+{y}")
        except tk.TclError:
            pass

    def _toggle_compact(self) -> None:
        self._compact = not self._compact
        self.app.config.hud_compact = self._compact
        try:
            save_config(self.app.config)
        except Exception:
            pass
        self._apply_layout()

    def _icon_button(
        self,
        parent: tk.Misc,
        text: str,
        command,
        fg: str | None = None,
        icon_only: bool = False,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=THEME["button"],
            activebackground=THEME["button_active"],
            fg=fg or THEME["text"],
            activeforeground=fg or THEME["text"],
            relief="flat",
            bd=0,
            font=("Segoe UI", 13 if icon_only else 9, "bold"),
            padx=2 if icon_only else 4,
            pady=2 if icon_only else 7,
            cursor="hand2",
        )

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_start_x = event.x_root - self.winfo_x()
        self._drag_start_y = event.y_root - self.winfo_y()

    def _drag(self, event: tk.Event) -> None:
        x = event.x_root - self._drag_start_x
        y = event.y_root - self._drag_start_y
        self.geometry(f"+{x}+{y}")

    def _place_bottom_right(self) -> None:
        self.update_idletasks()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = self.COMPACT_WIDTH if self._compact else self.EXPANDED_WIDTH
        height = self.COMPACT_HEIGHT if self._compact else self.EXPANDED_HEIGHT
        x = screen_w - width - 18
        y = screen_h - height - 58
        self.geometry(f"{width}x{height}+{x}+{y}")

    def show(self, reposition: bool = True) -> None:
        if reposition:
            self._place_bottom_right()
        self.deiconify()
        self.lift()

    def hide(self) -> None:
        self.withdraw()

    def is_visible(self) -> bool:
        try:
            return self.state() != "withdrawn"
        except Exception:
            return False

    def set_status(self, text: str, state: str = "idle") -> None:
        self._status_state = state
        try:
            self.status_label.configure(text=text)
        except tk.TclError:
            pass
        color = THEME["muted"]
        if state == "active":
            color = THEME["success"]
        elif state == "busy":
            color = THEME["warning"]
        elif state == "error":
            color = THEME["danger"]
        try:
            self.status_dot.configure(fg=color)
        except tk.TclError:
            pass

    def set_detail(self, text: str) -> None:
        shortened = text if len(text) <= 90 else text[:87] + "..."
        try:
            self.detail_label.configure(text=shortened)
        except tk.TclError:
            pass

    def set_scanning(self, scanning: bool) -> None:
        self._scanning = scanning
        if self.start_btn is not None:
            try:
                self.start_btn.configure(fg=THEME["success"] if scanning else THEME["text"])
            except tk.TclError:
                pass
        if self.stop_btn is not None:
            try:
                self.stop_btn.configure(fg=THEME["danger"] if scanning else THEME["muted"])
            except tk.TclError:
                pass


class RuneScanApp:
    def __init__(self) -> None:
        self.config = load_config()
        self.root = tk.Tk()
        self.root.title("RuneScan")
        self.root.configure(bg=THEME["bg"])
        self.root.geometry("1120x760")
        self.root.minsize(960, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.root.state("zoomed")
        except Exception:
            pass

        self.overlay_manager = TranslationOverlayManager(self.root)
        from overlay_ui import BlockMarkerManager
        from side_panel import TranslationSidePanel
        self.side_panel = TranslationSidePanel(self.root)
        self.block_markers = BlockMarkerManager(self.root)
        self._selected_region: CaptureBounds | None = None
        self._stop_event = threading.Event()
        self._ui_queue: queue.Queue = queue.Queue()
        self._scan_thread: threading.Thread | None = None
        self._is_scanning = False
        self._is_translating_once = False
        self._overlay_count = 0
        self._last_logged_error = ""
        self._available_models: list[str] = []
        self._lms_busy = False
        self._lms_busy_widgets: list[tk.Widget] = []
        self._last_render_signature: tuple = ()
        self._last_persisted_model: str = self.config.translator_model.strip()
        self._main_hidden_to_hud = False
        self._main_geometry = "1120x760"
        self._main_zoomed = False
        self._capture_mode = "selected_region"
        self._last_capture_signature = b""
        self._last_no_output_signature = b""
        self._last_display_regions: list[TextRegion] = []
        self._consecutive_no_output_cycles = 0
        self._no_output_started_at = 0.0
        self._vram_popup_shown = False
        self._logical_space_bounds = logical_space_bounds()
        self._capture_space_bounds = capture_space_bounds()
        self._logical_screen_width = max(1, self._logical_space_bounds.width)
        self._logical_screen_height = max(1, self._logical_space_bounds.height)
        self._capture_scale_x = self._capture_space_bounds.width / float(self._logical_screen_width)
        self._capture_scale_y = self._capture_space_bounds.height / float(self._logical_screen_height)

        self.model_var = tk.StringVar(value=self.config.translator_model)
        self.mode_var = tk.StringVar(value="selected_region")
        self.status_var = tk.StringVar(value="Idle")
        self.region_var = tk.StringVar(value="No region selected")
        self.counter_var = tk.StringVar(value="0 overlays rendered")
        self.backend_var = tk.StringVar(value="Checking LM Studio status...")
        self.detected_models_var = tk.StringVar(value="No models discovered yet.")
        self.vram_var = tk.StringVar(value="VRAM check: pending model selection.")
        self._vram_label: tk.Label | None = None

        # Settings tab bindings — kept as StringVars so partial typing in Entry
        # widgets does not raise TclError. Coerced into AppConfig fields by
        # _persist_settings when the user commits the value.
        self.num_ctx_var = tk.StringVar(value=str(self.config.num_ctx))
        self.temperature_var = tk.StringVar(value=f"{self.config.temperature:.2f}")
        self.max_tokens_var = tk.StringVar(value=str(self.config.max_tokens))
        self.scan_interval_var = tk.StringVar(value=f"{self.config.scan_interval_sec:.2f}")
        self.capture_max_width_var = tk.StringVar(value=str(self.config.capture_max_width))
        self.force_ocr_only_var = tk.BooleanVar(value=self.config.force_ocr_only)
        self.region_cache_max_var = tk.StringVar(value=str(self.config.region_cache_max))
        self.content_type_var = tk.StringVar(value=self.config.content_type_mode)
        self.scan_mode_var = tk.StringVar(value=self.config.scan_mode)
        self.ocr_quality_var = tk.StringVar(value=self.config.ocr_quality)

        self.notebook: ttk.Notebook | None = None
        self._tab_index_by_name: dict[str, int] = {}

        self.hud = MiniHUD(self)
        self._build_ui()
        self.root.after(30, self._drain_ui_queue)
        self.refresh_models(log_result=False)
        self._log("Ready.")
        self._log(
            "Display scaling: "
            f"logical={self._logical_screen_width}x{self._logical_screen_height}, "
            f"capture={self._capture_space_bounds.width}x{self._capture_space_bounds.height}, "
            f"scale=({self._capture_scale_x:.3f},{self._capture_scale_y:.3f})"
        )
        self._log(self.backend_var.get())
        self._start_background_warmup()

    def _start_background_warmup(self) -> None:
        def worker() -> None:
            self._log_from_worker("Warming OCR reader in the background...")
            warm_translation_pipeline(log=self._log_from_worker)

        threading.Thread(target=worker, daemon=True).start()

    def _build_ui(self) -> None:
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        self._build_menubar()
        self._bind_hotkeys()

        header = tk.Frame(self.root, bg=THEME["bg"], padx=24, pady=18)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="RuneScan",
            bg=THEME["bg"],
            fg=THEME["text"],
            font=("Segoe UI", 24, "bold"),
        ).grid(row=0, column=0, sticky="w")

        tk.Label(
            header,
            text="Live translation overlays for manga, manhwa, manhua, light novels, and web novels",
            bg=THEME["bg"],
            fg=THEME["muted"],
            font=("Segoe UI", 10),
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        header_actions = tk.Frame(header, bg=THEME["bg"])
        header_actions.grid(row=0, column=1, rowspan=2, sticky="e")

        self._action_button(header_actions, "Minimize To Corner", self.minimize_to_hud).pack(side="left")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "RuneScan.TNotebook",
            background=THEME["bg"],
            borderwidth=0,
            tabmargins=(24, 8, 24, 0),
        )
        style.configure(
            "RuneScan.TNotebook.Tab",
            background=THEME["panel_alt"],
            foreground=THEME["muted"],
            padding=(20, 8),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "RuneScan.TNotebook.Tab",
            background=[
                ("selected", THEME["panel"]),
                ("active", THEME["button_active"]),
            ],
            foreground=[
                ("selected", THEME["accent"]),
                ("active", THEME["text"]),
            ],
        )

        self.notebook = ttk.Notebook(self.root, style="RuneScan.TNotebook")
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=0, pady=(0, 16))

        scan_tab = tk.Frame(self.notebook, bg=THEME["bg"])
        settings_tab = tk.Frame(self.notebook, bg=THEME["bg"])
        logs_tab = tk.Frame(self.notebook, bg=THEME["bg"])
        self.notebook.add(scan_tab, text="Scan")
        self.notebook.add(settings_tab, text="Settings")
        self.notebook.add(logs_tab, text="Logs")
        self._tab_index_by_name = {"scan": 0, "settings": 1, "logs": 2}

        self._build_scan_tab(scan_tab)
        self._build_settings_tab(settings_tab)
        self._build_logs_tab(logs_tab)

    def _card(self, parent: tk.Misc, title: str) -> tk.Frame:
        outer = tk.Frame(
            parent,
            bg=THEME["panel"],
            padx=16,
            pady=14,
            bd=0,
            highlightthickness=1,
            highlightbackground=THEME["border"],
            highlightcolor=THEME["border"],
        )
        outer.grid_columnconfigure(0, weight=1)
        tk.Label(
            outer,
            text=title,
            bg=THEME["panel"],
            fg=THEME["text"],
            font=("Segoe UI", 12, "bold"),
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 12))
        return outer

    def _field_label(self, parent: tk.Misc, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=THEME["panel"],
            fg=THEME["muted"],
            font=("Segoe UI", 9, "bold"),
        )

    def _action_button(
        self,
        parent: tk.Misc,
        text: str,
        command,
        accent: bool = False,
        danger: bool = False,
    ) -> tk.Button:
        bg = THEME["button"]
        fg = THEME["text"]
        active = THEME["button_active"]
        if accent:
            bg = THEME["accent"]
            fg = THEME["bg"]
            active = THEME["accent_soft"]
        elif danger:
            bg = THEME["danger"]
            fg = "#ffffff"
            active = "#e25574"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground=fg,
            relief="flat",
            bd=0,
            padx=10,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )

    def _build_scan_tab(self, parent: tk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=3)
        parent.grid_columnconfigure(1, weight=2)
        parent.grid_rowconfigure(0, weight=1)

        controls = self._card(parent, "Controls")
        controls.grid(row=0, column=0, sticky="nsew", padx=(24, 8), pady=16)
        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(2, weight=0)

        self._field_label(controls, "Translator model").grid(row=1, column=0, sticky="w", pady=(0, 8))
        self.model_combo = ttk.Combobox(controls, textvariable=self.model_var, state="normal")
        self.model_combo.grid(row=1, column=1, sticky="ew", pady=(0, 8))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_changed)
        self.model_combo.bind("<FocusOut>", self._on_model_changed)
        self._use_model_button = self._action_button(controls, "Use Model", self._on_model_changed)
        self._use_model_button.grid(row=1, column=2, sticky="ew", padx=(8, 0), pady=(0, 8))

        lms_row = tk.Frame(controls, bg=THEME["panel"])
        lms_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        lms_row.grid_columnconfigure(0, weight=1)
        lms_row.grid_columnconfigure(1, weight=1)
        self._load_model_button = self._action_button(
            lms_row, "Load in LM Studio", self.load_selected_model, accent=True
        )
        self._load_model_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._unload_models_button = self._action_button(
            lms_row, "Unload all", self.unload_all_models
        )
        self._unload_models_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self._lms_busy_widgets = [
            self.model_combo,
            self._use_model_button,
            self._load_model_button,
            self._unload_models_button,
        ]

        self._field_label(controls, "VRAM check").grid(row=3, column=0, sticky="nw", pady=(0, 8))
        self._vram_label = tk.Label(
            controls,
            textvariable=self.vram_var,
            bg=THEME["panel"],
            fg=THEME["muted"],
            font=("Segoe UI", 9, "bold"),
            justify="left",
            wraplength=460,
            anchor="w",
        )
        self._vram_label.grid(row=3, column=1, columnspan=2, sticky="w", pady=(0, 8))

        self._field_label(controls, "Capture mode").grid(row=4, column=0, sticky="w", pady=(0, 8))
        self.mode_combo = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            state="readonly",
            values=("selected_region", "full_screen"),
        )
        self.mode_combo.grid(row=4, column=1, sticky="ew", pady=(0, 8))
        self._action_button(controls, "Pick Region", self.pick_region).grid(
            row=4, column=2, sticky="ew", padx=(8, 0), pady=(0, 8)
        )

        self._field_label(controls, "Region").grid(row=5, column=0, sticky="nw", pady=(0, 10))
        tk.Label(
            controls,
            textvariable=self.region_var,
            bg=THEME["panel"],
            fg=THEME["text"],
            font=("Segoe UI", 9),
            justify="left",
            wraplength=460,
            anchor="w",
        ).grid(row=5, column=1, columnspan=2, sticky="w", pady=(0, 10))

        buttons_row = tk.Frame(controls, bg=THEME["panel"])
        buttons_row.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 10))
        for index in range(4):
            buttons_row.grid_columnconfigure(index, weight=1)
        self._action_button(buttons_row, "Translate Once", self.translate_once).grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        self._action_button(buttons_row, "Snap (F9)", self.snap_translate).grid(
            row=0, column=1, sticky="ew", padx=6
        )
        self._action_button(buttons_row, "Start Live Scan", self.start_scan, accent=True).grid(
            row=0, column=2, sticky="ew", padx=6
        )
        self._action_button(buttons_row, "Stop Scan", self.pause_scan, danger=True).grid(
            row=0, column=3, sticky="ew", padx=(6, 0)
        )

        session = self._card(parent, "Session")
        session.grid(row=0, column=1, sticky="nsew", padx=(8, 24), pady=16)
        session.grid_columnconfigure(0, weight=1)

        self._field_label(session, "Status").grid(row=1, column=0, sticky="w")
        tk.Label(
            session,
            textvariable=self.status_var,
            bg=THEME["panel"],
            fg=THEME["accent"],
            font=("Segoe UI", 16, "bold"),
            anchor="w",
        ).grid(row=2, column=0, sticky="w", pady=(4, 12))

        self._field_label(session, "Backend").grid(row=3, column=0, sticky="w")
        tk.Label(
            session,
            textvariable=self.backend_var,
            bg=THEME["panel"],
            fg=THEME["muted"],
            justify="left",
            wraplength=320,
            font=("Segoe UI", 9),
            anchor="w",
        ).grid(row=4, column=0, sticky="w", pady=(4, 12))

        self._field_label(session, "Overlay count").grid(row=5, column=0, sticky="w")
        tk.Label(
            session,
            textvariable=self.counter_var,
            bg=THEME["panel"],
            fg=THEME["text"],
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).grid(row=6, column=0, sticky="w", pady=(4, 12))

        self._field_label(session, "Corner HUD").grid(row=7, column=0, sticky="w")
        tk.Label(
            session,
            text="Live scan collapses into the corner HUD. Use Open there to return to the full RuneScan window.",
            bg=THEME["panel"],
            fg=THEME["muted"],
            wraplength=320,
            justify="left",
            font=("Segoe UI", 9),
            anchor="w",
        ).grid(row=8, column=0, sticky="w")

    def _build_settings_tab(self, parent: tk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=1)

        models_card = self._card(parent, "Models")
        models_card.grid(row=0, column=0, sticky="ew", padx=24, pady=(16, 8))
        models_card.grid_columnconfigure(0, weight=0)
        models_card.grid_columnconfigure(1, weight=1)

        models_row = tk.Frame(models_card, bg=THEME["panel"])
        models_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        models_row.grid_columnconfigure(0, weight=1)
        models_row.grid_columnconfigure(1, weight=1)
        self._action_button(models_row, "Refresh Models", self.refresh_models).grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        self._action_button(models_row, "Auto Select Model", self.auto_select_model).grid(
            row=0, column=1, sticky="ew", padx=(6, 0)
        )

        self._field_label(models_card, "Detected models").grid(
            row=2, column=0, sticky="nw", pady=(0, 8), padx=(0, 12)
        )
        tk.Label(
            models_card,
            textvariable=self.detected_models_var,
            bg=THEME["panel"],
            fg=THEME["muted"],
            font=("Segoe UI", 9),
            justify="left",
            wraplength=620,
            anchor="w",
        ).grid(row=2, column=1, sticky="w", pady=(0, 8))

        fields_card = self._card(parent, "Translation Settings")
        fields_card.grid(row=1, column=0, sticky="nsew", padx=24, pady=(8, 16))
        fields_card.grid_columnconfigure(0, weight=0)
        fields_card.grid_columnconfigure(1, weight=1)

        self._setting_entry(fields_card, 1, "Context window (num_ctx)", self.num_ctx_var, "num_ctx")
        self._setting_entry(fields_card, 2, "Temperature", self.temperature_var, "temperature")
        self._setting_entry(fields_card, 3, "Max output tokens", self.max_tokens_var, "max_tokens")
        self._setting_entry(fields_card, 4, "Scan interval (sec)", self.scan_interval_var, "scan_interval_sec")
        self._setting_entry(fields_card, 5, "Capture max width (px)", self.capture_max_width_var, "capture_max_width")
        self._setting_entry(fields_card, 6, "Per-region cache size", self.region_cache_max_var, "region_cache_max")

        self._field_label(fields_card, "Content type").grid(
            row=7, column=0, sticky="w", pady=(8, 4), padx=(0, 12)
        )
        content_combo = ttk.Combobox(
            fields_card,
            textvariable=self.content_type_var,
            state="readonly",
            values=("auto", "manga", "novel"),
        )
        content_combo.grid(row=7, column=1, sticky="ew", pady=(8, 4))
        content_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._persist_settings("content_type_mode"),
        )

        self._field_label(fields_card, "Scan mode").grid(
            row=8, column=0, sticky="w", pady=(8, 4), padx=(0, 12)
        )
        scan_mode_combo = ttk.Combobox(
            fields_card,
            textvariable=self.scan_mode_var,
            state="readonly",
            values=("live", "snap", "panel"),
        )
        scan_mode_combo.grid(row=8, column=1, sticky="ew", pady=(8, 4))
        scan_mode_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._persist_settings("scan_mode"),
        )

        self._field_label(fields_card, "OCR quality").grid(
            row=9, column=0, sticky="w", pady=(8, 4), padx=(0, 12)
        )
        ocr_quality_combo = ttk.Combobox(
            fields_card,
            textvariable=self.ocr_quality_var,
            state="readonly",
            values=("quality", "balanced", "fast"),
        )
        ocr_quality_combo.grid(row=9, column=1, sticky="ew", pady=(8, 4))
        ocr_quality_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._persist_settings("ocr_quality"),
        )

        self._field_label(fields_card, "Force OCR-only").grid(
            row=10, column=0, sticky="w", pady=(8, 4), padx=(0, 12)
        )
        tk.Checkbutton(
            fields_card,
            variable=self.force_ocr_only_var,
            text="Skip whole-page VLM fallback (manga mode only)",
            command=lambda: self._persist_settings("force_ocr_only"),
            bg=THEME["panel"],
            fg=THEME["text"],
            activebackground=THEME["panel"],
            activeforeground=THEME["text"],
            selectcolor=THEME["panel_alt"],
            font=("Segoe UI", 9),
            anchor="w",
        ).grid(row=10, column=1, sticky="w", pady=(8, 4))

    def _build_logs_tab(self, parent: tk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        log_card = self._card(parent, "Log")
        log_card.grid(row=0, column=0, sticky="nsew", padx=24, pady=16)
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(1, weight=1)

        self.log_text = tk.Text(
            log_card,
            wrap="word",
            state="disabled",
            font=("Consolas", 10),
            bg=THEME["panel_alt"],
            fg=THEME["text"],
            insertbackground=THEME["text"],
            relief="flat",
            bd=0,
            padx=8,
            pady=8,
        )
        self.log_text.grid(row=1, column=0, sticky="nsew")
        scroll = tk.Scrollbar(log_card, command=self.log_text.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)

    def _build_menubar(self) -> None:
        menubar = tk.Menu(self.root, tearoff=0)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open Image…\tCtrl+O", command=self.analyze_saved_image)
        file_menu.add_command(label="Pick Region", command=self.pick_region)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Toggle HUD\tCtrl+Shift+H", command=self._toggle_hud)
        view_menu.add_command(label="Show Logs Tab", command=self._show_logs_tab)
        menubar.add_cascade(label="View", menu=view_menu)

        scan_menu = tk.Menu(menubar, tearoff=0)
        scan_menu.add_command(label="Start Live Scan\tF5", command=self.start_scan)
        scan_menu.add_command(label="Stop Scan\tF6", command=self.pause_scan)
        scan_menu.add_command(label="Snap & Translate\tF9", command=self.snap_translate)
        scan_menu.add_command(label="Translate Once", command=self.translate_once)
        menubar.add_cascade(label="Scan", menu=scan_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About RuneScan", command=self._show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        try:
            self.root.config(menu=menubar)
        except tk.TclError:
            pass

    def _bind_hotkeys(self) -> None:
        # bind_all so hotkeys fire regardless of focused child widget.
        self.root.bind_all("<F5>", lambda _e: self.start_scan())
        self.root.bind_all("<F6>", lambda _e: self.pause_scan())
        self.root.bind_all("<F9>", lambda _e: self.snap_translate())
        self.root.bind_all("<Control-o>", lambda _e: self.analyze_saved_image())
        self.root.bind_all("<Control-O>", lambda _e: self.analyze_saved_image())
        self.root.bind_all("<Control-Shift-H>", lambda _e: self._toggle_hud())
        self.root.bind_all("<Control-Shift-h>", lambda _e: self._toggle_hud())

    def _toggle_hud(self) -> None:
        if self._main_hidden_to_hud:
            self.show_main()
        else:
            self.minimize_to_hud()

    def _show_logs_tab(self) -> None:
        self.show_main()
        if self.notebook is None:
            return
        index = self._tab_index_by_name.get("logs")
        if index is None:
            return
        try:
            self.notebook.select(index)
        except tk.TclError:
            pass

    def _show_about(self) -> None:
        messagebox.showinfo(
            "About RuneScan",
            "RuneScan — Universal On-Screen Translator\n\n"
            "Privacy-first, locally hosted translation overlays for\n"
            "manga, manhwa, manhua, light novels, and web novels.\n\n"
            "Backend: LM Studio (local HTTP API)\n"
            "VRAM budget: 4 GB (pre-flight checked)",
        )

    def _setting_entry(
        self,
        parent: tk.Misc,
        row: int,
        label: str,
        var: tk.StringVar,
        field: str,
    ) -> None:
        self._field_label(parent, label).grid(
            row=row, column=0, sticky="w", pady=(4, 4), padx=(0, 12)
        )
        entry = tk.Entry(
            parent,
            textvariable=var,
            bg=THEME["panel_alt"],
            fg=THEME["text"],
            insertbackground=THEME["text"],
            relief="flat",
            bd=4,
            font=("Segoe UI", 9),
        )
        entry.grid(row=row, column=1, sticky="ew", pady=(4, 4))
        entry.bind("<FocusOut>", lambda _e: self._persist_settings(field))
        entry.bind("<Return>", lambda _e: self._persist_settings(field))

    def _persist_settings(self, field: str) -> None:
        """Validate the bound StringVar/BooleanVar, write into AppConfig, and save."""
        try:
            if field == "num_ctx":
                value = max(256, int(self.num_ctx_var.get().strip()))
                self.config.num_ctx = value
                self.num_ctx_var.set(str(value))
            elif field == "temperature":
                value = max(0.0, min(1.5, float(self.temperature_var.get().strip())))
                self.config.temperature = value
                self.temperature_var.set(f"{value:.2f}")
            elif field == "max_tokens":
                value = max(64, int(self.max_tokens_var.get().strip()))
                self.config.max_tokens = value
                self.max_tokens_var.set(str(value))
            elif field == "scan_interval_sec":
                value = max(0.25, float(self.scan_interval_var.get().strip()))
                self.config.scan_interval_sec = value
                self.scan_interval_var.set(f"{value:.2f}")
            elif field == "capture_max_width":
                value = max(320, int(self.capture_max_width_var.get().strip()))
                self.config.capture_max_width = value
                self.capture_max_width_var.set(str(value))
            elif field == "force_ocr_only":
                self.config.force_ocr_only = bool(self.force_ocr_only_var.get())
            elif field == "region_cache_max":
                value = max(8, int(self.region_cache_max_var.get().strip()))
                self.config.region_cache_max = value
                self.region_cache_max_var.set(str(value))
            elif field == "content_type_mode":
                raw = (self.content_type_var.get() or "auto").strip().lower()
                if raw not in ("auto", "manga", "novel"):
                    raw = "auto"
                self.config.content_type_mode = raw
                self.content_type_var.set(raw)
            elif field == "scan_mode":
                raw = (self.scan_mode_var.get() or "live").strip().lower()
                if raw not in ("live", "snap", "panel"):
                    raw = "live"
                self.config.scan_mode = raw
                self.scan_mode_var.set(raw)
                # Switching modes mid-session: tear down whichever surface
                # the previous mode used so its overlays don't ghost.
                self._safe_after(self.overlay_manager.clear)
                if raw == "panel":
                    self._safe_after(self.side_panel.show)
                else:
                    self._safe_after(self.side_panel.hide)
            elif field == "ocr_quality":
                raw = (self.ocr_quality_var.get() or "quality").strip().lower()
                if raw not in ("quality", "balanced", "fast"):
                    raw = "quality"
                self.config.ocr_quality = raw
                self.ocr_quality_var.set(raw)
            else:
                return
        except (ValueError, tk.TclError):
            # Snap the displayed value back to the stored config on parse failure.
            self._sync_settings_from_config()
            return
        save_config(self.config)
        if field == "num_ctx":
            # num_ctx changes the VRAM footprint estimate — refresh the badge.
            invalidate_vram_check_cache()
            self._refresh_vram_badge()
        # Settings that change what translation output looks like must clear
        # the region/translation caches, otherwise the next scan tick returns
        # the previous setting's cached result and the UI looks broken.
        if field in {
            "content_type_mode",
            "ocr_quality",
            "force_ocr_only",
            "capture_max_width",
            "temperature",
            "max_tokens",
            "num_ctx",
        }:
            invalidate_translation_caches()
            # Force the next cycle to re-render even if the new regions match
            # the old ones positionally — translations may have changed text.
            self._last_render_signature = ()
            self._last_display_regions = []

    def _sync_settings_from_config(self) -> None:
        self.num_ctx_var.set(str(self.config.num_ctx))
        self.temperature_var.set(f"{self.config.temperature:.2f}")
        self.max_tokens_var.set(str(self.config.max_tokens))
        self.scan_interval_var.set(f"{self.config.scan_interval_sec:.2f}")
        self.capture_max_width_var.set(str(self.config.capture_max_width))
        self.force_ocr_only_var.set(bool(self.config.force_ocr_only))
        self.region_cache_max_var.set(str(self.config.region_cache_max))
        self.scan_mode_var.set(self.config.scan_mode)
        self.ocr_quality_var.set(self.config.ocr_quality)
        self.content_type_var.set(self.config.content_type_mode)

    def refresh_models(self, log_result: bool = True) -> None:
        self._persist_model_selection()
        invalidate_vram_check_cache()
        self._available_models = LMStudioModelRegistry.list_models()
        if self._available_models:
            self.model_combo["values"] = self._available_models
            current_choice = self.model_var.get().strip()
            if not current_choice:
                # First-run / empty selection: auto-pick a sensible default from the live list.
                selected = choose_preferred_model(self._available_models, self.config.translator_model)
                self.model_var.set(selected)
                self._persist_model_selection()
                if log_result:
                    self._log(f"Auto-selected detected model: {selected}")
            elif not resolve_model_name(self._available_models, current_choice):
                # User has an explicit choice that is not currently registered in LM Studio.
                # Do NOT silently overwrite it — surface a warning instead.
                preview = ", ".join(self._available_models[:6])
                if log_result:
                    self._log(
                        f"Selected model '{current_choice}' is not currently registered "
                        f"in LM Studio. Available: {preview}. Click 'Load in LM Studio' "
                        "to load it, or 'Auto-Select' to pick from the live list."
                    )
            selected_label = self.model_var.get().strip()
            self.detected_models_var.set(
                f"Selected: {selected_label}\nAvailable: {', '.join(self._available_models[:12])}"
            )
        else:
            current = self.model_var.get().strip()
            self.model_combo["values"] = [current] if current else []
            self.detected_models_var.set("No installed/downloaded models were discovered yet.")

        status = inspect_lmstudio_backend(self.model_var.get().strip() or self.config.translator_model)
        self._set_backend_status(status.message)
        self._refresh_vram_badge()
        if log_result:
            self._log(status.message)

    def _refresh_vram_badge(self) -> None:
        """Recompute and display the pre-flight VRAM estimate for the selected model."""
        model_name = (self.model_var.get() or self.config.translator_model).strip()
        if not model_name:
            self.vram_var.set("VRAM check: pending model selection.")
            self._apply_vram_badge_color(state="idle")
            return

        size_bytes = lookup_model_size_bytes(model_name)
        if size_bytes <= 0:
            self.vram_var.set(
                f"VRAM check: cannot read size for '{model_name}'. "
                "Open LM Studio (Developer tab → Start Server) and load the model into VRAM."
            )
            self._apply_vram_badge_color(state="warning")
            return

        estimate = estimate_vram_footprint(
            model_name=model_name,
            model_size_bytes=size_bytes,
            num_ctx=self.config.num_ctx,
            is_vision_model=is_likely_vision_model(model_name),
        )
        if estimate.fits():
            headroom_gb = estimate.headroom_bytes() / (1024.0 ** 3)
            self.vram_var.set(
                f"✓ Fits: '{model_name}' ≈ {estimate.total_gb:.2f} GB / "
                f"{estimate.budget_gb:.2f} GB (headroom {headroom_gb:.2f} GB, "
                f"num_ctx={estimate.num_ctx})"
            )
            self._apply_vram_badge_color(state="ok")
        else:
            self.vram_var.set(
                f"✕ Exceeds budget: '{model_name}' needs ≈ "
                f"{estimate.total_gb:.2f} GB > {estimate.budget_gb:.2f} GB. "
                f"Try a smaller model, lower num_ctx, or a deeper quantization."
            )
            self._apply_vram_badge_color(state="error")

    def _apply_vram_badge_color(self, *, state: str) -> None:
        if self._vram_label is None:
            return
        color_map = {
            "ok": THEME["success"],
            "warning": THEME["warning"],
            "error": THEME["danger"],
            "idle": THEME["muted"],
        }
        try:
            self._vram_label.configure(fg=color_map.get(state, THEME["muted"]))
        except tk.TclError:
            pass

    def auto_select_model(self) -> None:
        invalidate_vram_check_cache()
        self._available_models = LMStudioModelRegistry.list_models()
        if not self._available_models:
            self.refresh_models(log_result=True)
            return
        selected = choose_preferred_model(self._available_models, self.model_var.get() or self.config.translator_model)
        self.model_var.set(selected)
        self._persist_model_selection()
        self._set_backend_status(inspect_lmstudio_backend(selected).message)
        self._refresh_vram_badge()
        self._log(f"Selected model: {selected}")

    def _persist_model_selection(self) -> None:
        selected = self.model_var.get().strip()
        if not selected:
            return
        self.config.translator_model = selected
        save_config(self.config)
        self._last_persisted_model = selected

    def _on_model_changed(self, _event: object | None = None) -> None:
        selected = self.model_var.get().strip()
        # Tk fires <FocusOut> every time focus moves off the combobox (which
        # happens constantly during a scan as overlay windows pop in). Without
        # this debounce, every focus tick would re-save the config, hit LM
        # Studio's /api/v0/models, and spam the log. Only act on real changes.
        if selected and selected == self._last_persisted_model:
            return
        self._persist_model_selection()
        self._last_persisted_model = self.config.translator_model
        invalidate_vram_check_cache()
        # Different model = different translation style; drop stale cache hits
        # so the next cycle calls the new model instead of replaying the old
        # one's output.
        invalidate_translation_caches()
        self._last_render_signature = ()
        self._last_display_regions = []
        status = inspect_lmstudio_backend(self.config.translator_model)
        self._set_backend_status(status.message)
        self._refresh_vram_badge()
        if status.selected_model_loaded:
            self._log(f"Model set to {self.config.translator_model} (loaded in LM Studio).")
        elif status.selected_model_present:
            self._log(
                f"Model set to {self.config.translator_model}. Not yet loaded in LM Studio — "
                "click 'Load in LM Studio' to swap."
            )
        elif status.server_reachable:
            available = ", ".join(status.available_models[:6]) or "(none)"
            self._log(
                f"Model set to {self.config.translator_model}. Not registered in LM Studio. "
                f"Available: {available}."
            )
        else:
            self._log(
                f"Model set to {self.config.translator_model}. LM Studio server is not reachable."
            )

    def _set_lms_busy(self, busy: bool) -> None:
        """Enable/disable the model controls while an `lms` CLI call is running."""
        self._lms_busy = busy
        state = "disabled" if busy else "normal"
        for widget in self._lms_busy_widgets:
            try:
                widget.configure(state=state)
            except tk.TclError:
                continue

    def load_selected_model(self) -> None:
        """Load the model currently selected in the combobox into LM Studio."""
        if self._lms_busy:
            return
        self._persist_model_selection()
        model_id = self.config.translator_model.strip()
        if not model_id:
            self._log("Pick a model first, then click 'Load in LM Studio'.")
            return

        # HARD CONSTRAINT: never ask LM Studio to load a model that
        # will exceed the 4 GB VRAM budget.
        try:
            pre_flight_vram_check(model_id, num_ctx=self.config.num_ctx)
        except VramBudgetExceededError as exc:
            self._log(str(exc))
            self._refresh_vram_badge()
            return

        self._set_lms_busy(True)
        self._log(f"LM Studio: loading {model_id}... (this can take 10-30s)")

        def worker() -> None:
            ok, message = lmstudio_load_model(model_id)

            def finalize() -> None:
                self._log(message)
                self._set_lms_busy(False)
                if ok:
                    status = inspect_lmstudio_backend(model_id)
                    self._set_backend_status(status.message)
                self._refresh_vram_badge()

            self._safe_after(finalize)

        threading.Thread(target=worker, daemon=True).start()

    def unload_all_models(self) -> None:
        """Tell LM Studio to unload every resident model."""
        if self._lms_busy:
            return
        self._set_lms_busy(True)
        self._log("LM Studio: unloading all models...")

        def worker() -> None:
            ok, message = lmstudio_unload_all()

            def finalize() -> None:
                self._log(message)
                self._set_lms_busy(False)
                if ok:
                    status = inspect_lmstudio_backend(self.config.translator_model)
                    self._set_backend_status(status.message)
                self._refresh_vram_badge()

            self._safe_after(finalize)

        threading.Thread(target=worker, daemon=True).start()

    def _logical_to_capture_bounds(self, bounds: CaptureBounds) -> CaptureBounds:
        logical_x = bounds.x - self._logical_space_bounds.x
        logical_y = bounds.y - self._logical_space_bounds.y
        return CaptureBounds(
            x=self._capture_space_bounds.x + int(round(logical_x * self._capture_scale_x)),
            y=self._capture_space_bounds.y + int(round(logical_y * self._capture_scale_y)),
            width=max(1, int(round(bounds.width * self._capture_scale_x))),
            height=max(1, int(round(bounds.height * self._capture_scale_y))),
        )

    def _capture_to_logical_regions(self, regions):
        if (
            abs(self._capture_scale_x - 1.0) < 0.01
            and abs(self._capture_scale_y - 1.0) < 0.01
            and self._capture_space_bounds.x == self._logical_space_bounds.x
            and self._capture_space_bounds.y == self._logical_space_bounds.y
        ):
            return list(regions)
        scale_x = 1.0 / self._capture_scale_x
        scale_y = 1.0 / self._capture_scale_y
        output = []
        for region in regions:
            output.append(
                region.scaled(scale_x, scale_y).with_offset(
                    self._logical_space_bounds.x - int(round(self._capture_space_bounds.x * scale_x)),
                    self._logical_space_bounds.y - int(round(self._capture_space_bounds.y * scale_y)),
                )
            )
        return output

    def pick_region(self) -> None:
        if self._is_scanning:
            self.pause_scan()
        bounds: CaptureBounds | None = None
        try:
            self._main_geometry = self.root.winfo_geometry()
        except Exception:
            pass
        try:
            self._main_zoomed = self.root.state() == "zoomed"
        except Exception:
            self._main_zoomed = False

        self._log("Pick Region: drag over the target text area, then release.")
        try:
            self.hud.hide()
            try:
                self.root.withdraw()
            except Exception:
                try:
                    self.root.iconify()
                except Exception:
                    pass

            selector = RegionSelector(master=None)
            bounds = selector.run()
        finally:
            self.show_main()

        if bounds is None:
            self._log("Region selection cancelled.")
            return
        self._selected_region = bounds
        self._last_capture_signature = b""
        self._last_no_output_signature = b""
        self._last_display_regions = []
        self._last_render_signature = ()
        self._consecutive_no_output_cycles = 0
        self._no_output_started_at = 0.0
        self._vram_popup_shown = False
        self.region_var.set(bounds.label())
        self._log(f"Selected region {bounds.label()}")

    def analyze_saved_image(self) -> None:
        self.show_main()
        image_path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp"), ("All files", "*.*")],
        )
        if not image_path:
            return
        if not self._ensure_backend_ready(show_main=False):
            return

        def worker() -> None:
            try:
                self._set_status("Analyzing", "busy")
                regions = translate_image(image_path, config=self.config, log=self._log_from_worker)
                if not regions:
                    self._log_from_worker("No non-English text detected in image.")
                else:
                    self._log_from_worker("Detected regions:")
                    for region in regions:
                        self._log_from_worker(
                            f"  {region.kind} | {region.source_text or '[no source text]'} -> {region.translation}"
                        )
            except VramBudgetExceededError as exc:
                self._handle_backend_failure(str(exc))
                self._safe_after(self._refresh_vram_badge)
            except TranslationBackendError as exc:
                self._handle_backend_failure(str(exc))
            except Exception as exc:
                self._log_from_worker(f"Image analysis failed: {exc}")
                self._set_status("Error", "error")
            else:
                self._set_status("Idle", "idle")

        threading.Thread(target=worker, daemon=True).start()

    def translate_once(self) -> None:
        if self._is_translating_once or self._is_scanning:
            return
        if self.mode_var.get() == "selected_region" and self._selected_region is None:
            self.pick_region()
            if self._selected_region is None:
                return
        self._capture_mode = self.mode_var.get()
        if not self._ensure_backend_ready(show_main=True):
            return
        self._is_translating_once = True
        self._last_capture_signature = b""
        self._last_no_output_signature = b""
        self._last_display_regions = []
        self._last_render_signature = ()
        self._consecutive_no_output_cycles = 0
        self._no_output_started_at = 0.0
        self._vram_popup_shown = False
        self._set_status("Queued", "busy")
        self.hud.set_scanning(True)
        self.minimize_to_hud()
        try:
            self.root.update()
        except Exception:
            pass

        def worker() -> None:
            try:
                self._run_capture_cycle(show_no_text_message=True, final_status="Idle")
            finally:
                def finalize() -> None:
                    self._is_translating_once = False
                    self.hud.set_scanning(False)
                    self._set_backend_status(self.backend_var.get())

                self._safe_after(finalize)

        threading.Thread(target=worker, daemon=True).start()

    def start_scan(self) -> None:
        # Snap mode never starts a continuous loop — it's hotkey/button driven.
        scan_mode = (self.config.scan_mode or "live").strip().lower()
        if scan_mode == "snap":
            self.snap_translate()
            return
        if self._is_scanning:
            return
        if self.mode_var.get() == "selected_region" and self._selected_region is None:
            self.pick_region()
            if self._selected_region is None:
                return
        self._capture_mode = self.mode_var.get()
        if not self._ensure_backend_ready(show_main=True):
            return

        if scan_mode == "panel":
            self._safe_after(self.side_panel.show)
            self._safe_after(self.overlay_manager.clear)

        self._stop_event.clear()
        self._is_scanning = True
        self._last_capture_signature = b""
        self._last_logged_error = ""
        self._last_no_output_signature = b""
        self._last_display_regions = []
        self._last_render_signature = ()
        self._consecutive_no_output_cycles = 0
        self._no_output_started_at = 0.0
        self._vram_popup_shown = False
        self._set_status("Scanning", "active")
        if scan_mode == "panel":
            self._log("Panel-mode scanning started (translations render in the side panel).")
        else:
            self._log("Live scanning started.")
        self.hud.set_scanning(True)
        self.minimize_to_hud()
        self._scan_thread = threading.Thread(target=self._scan_loop, daemon=True)
        self._scan_thread.start()

    def snap_translate(self) -> None:
        """Take one screenshot, translate it, and keep the overlays up.

        Snap mode bypasses the continuous scan loop: a single capture →
        pipeline → overlay render. The overlays persist until the user
        presses the snap hotkey again (which re-snaps with the current
        screen) or clicks Stop (which clears them). Sidesteps scroll-
        tracking issues for content that moves faster than the pipeline.
        """
        if self._is_translating_once:
            return
        if self.mode_var.get() == "selected_region" and self._selected_region is None:
            self.pick_region()
            if self._selected_region is None:
                return
        self._capture_mode = self.mode_var.get()
        if not self._ensure_backend_ready(show_main=True):
            return

        self._is_translating_once = True
        self._last_capture_signature = b""
        self._last_logged_error = ""
        self._last_no_output_signature = b""
        self._last_display_regions = []
        self._last_render_signature = ()
        self._set_status("Snap-translating", "busy")
        self._log("Snap translate triggered.")
        self.hud.set_scanning(True)

        def worker() -> None:
            try:
                self._run_capture_cycle(show_no_text_message=False, final_status="Snap")
            finally:
                self._is_translating_once = False
                self._safe_after(lambda: self.hud.set_scanning(False))
                self._safe_after(lambda: self._set_status("Snap", "active"))

        threading.Thread(target=worker, daemon=True).start()

    def pause_scan(self, reason: str | None = None, show_main: bool = False) -> None:
        self._stop_event.set()
        self._is_scanning = False
        self._last_no_output_signature = b""
        self._last_display_regions = []
        self._last_render_signature = ()
        self._consecutive_no_output_cycles = 0
        self._no_output_started_at = 0.0
        self._vram_popup_shown = False

        def apply() -> None:
            self.overlay_manager.clear()
            self.block_markers.clear()
            self.side_panel.clear()
            self._set_status("Paused", "idle")
            self.hud.set_scanning(False)
            if reason:
                self._log_once(reason)
                self._set_backend_status(reason)
            if show_main:
                self.show_main()

        self._safe_after(apply)

    def minimize_to_hud(self) -> None:
        if not self._main_hidden_to_hud:
            try:
                self._main_geometry = self.root.winfo_geometry()
            except Exception:
                pass
            try:
                self._main_zoomed = self.root.state() == "zoomed"
            except Exception:
                self._main_zoomed = False
        self.hud.show(reposition=not self.hud.is_visible())
        try:
            self.root.update_idletasks()
            self.root.attributes("-alpha", 0.0)
            self.root.overrideredirect(True)
            self.root.geometry("1x1+-32000+-32000")
            self._main_hidden_to_hud = True
        except Exception:
            try:
                self.root.iconify()
            except Exception:
                pass

    def show_main(self) -> None:
        try:
            self.root.overrideredirect(False)
            self.root.attributes("-alpha", 1.0)
            self.root.deiconify()
            if self._main_zoomed:
                self.root.state("zoomed")
            else:
                self.root.geometry(self._main_geometry)
            self.root.lift()
            self.root.focus_force()
            self._main_hidden_to_hud = False
        except Exception:
            pass
        self.hud.hide()

    def _call_on_ui_thread_and_wait(self, fn, timeout: float = 0.75) -> None:
        if threading.current_thread() is threading.main_thread():
            fn()
            return

        done = threading.Event()

        def wrapped() -> None:
            try:
                fn()
            finally:
                done.set()

        try:
            self._ui_queue.put_nowait(wrapped)
            done.wait(timeout)
        except Exception:
            pass

    def _prepare_clean_capture(self) -> tuple[bool, bool]:
        previous_overlays_visible = self.overlay_manager.is_visible()
        previous_hud_visible = self.hud.is_visible()
        # Live-mode screen overlays MUST be hidden — otherwise the band
        # detector would see the English overlay text instead of the
        # Japanese underneath when the user scrolls.
        #
        # Panel-mode surfaces (side panel + numbered badges) and the mini-HUD
        # are KEPT visible and masked out of the captured PNG instead —
        # see _mask_own_windows_in_capture. Hiding-then-showing them each
        # cycle was the source of the visible blink.

        def apply() -> None:
            self.overlay_manager.hide()
            try:
                self.root.update_idletasks()
            except Exception:
                pass

        self._call_on_ui_thread_and_wait(apply)
        return previous_overlays_visible, previous_hud_visible

    def _restore_after_capture(self, restore_overlays: bool, restore_hud: bool) -> None:
        del restore_hud  # HUD is never hidden now; kept in signature for callers.

        def apply() -> None:
            if restore_overlays:
                self.overlay_manager.show()
            try:
                self.root.update_idletasks()
            except Exception:
                pass

        self._call_on_ui_thread_and_wait(apply)

    def _collect_own_window_capture_rects(self) -> list[CaptureBounds]:
        """Bounding rects of RuneScan's own visible windows in capture-pixel space.

        Used to paint-over the side panel, numbered badges, and mini-HUD in
        the captured PNG before the band detector sees it, so we don't have
        to hide-then-show those windows (the source of the visible blink).
        The overlay manager is excluded because it's already hidden during
        the capture window.
        """
        rects: list[CaptureBounds] = []

        def collect() -> None:
            # Side panel.
            try:
                if (
                    self.side_panel is not None
                    and self.side_panel.is_visible()
                    and self.side_panel._window is not None
                ):
                    win = self.side_panel._window
                    win.update_idletasks()
                    width = max(1, win.winfo_width())
                    height = max(1, win.winfo_height())
                    logical = CaptureBounds(
                        x=max(0, win.winfo_x() - 4),
                        y=max(0, win.winfo_y() - 4),
                        width=width + 8,
                        height=height + 8,
                    )
                    rects.append(self._logical_to_capture_bounds(logical))
            except Exception:
                pass
            # Numbered badges.
            try:
                for badge in self.block_markers._active:
                    try:
                        badge.update_idletasks()
                        width = max(1, badge.winfo_width())
                        height = max(1, badge.winfo_height())
                        logical = CaptureBounds(
                            x=max(0, badge.winfo_x() - 2),
                            y=max(0, badge.winfo_y() - 2),
                            width=width + 4,
                            height=height + 4,
                        )
                        rects.append(self._logical_to_capture_bounds(logical))
                    except Exception:
                        continue
            except Exception:
                pass
            # Mini-HUD.
            try:
                if self.hud.is_visible():
                    self.hud.update_idletasks()
                    width = max(1, self.hud.winfo_width())
                    height = max(1, self.hud.winfo_height())
                    logical = CaptureBounds(
                        x=max(0, self.hud.winfo_x() - 8),
                        y=max(0, self.hud.winfo_y() - 8),
                        width=width + 16,
                        height=height + 16,
                    )
                    rects.append(self._logical_to_capture_bounds(logical))
            except Exception:
                pass

        self._call_on_ui_thread_and_wait(collect)
        return rects

    def _mask_own_windows_in_capture(self, image_path: str) -> None:
        """Paint white over RuneScan's panel + badges in the captured PNG.

        Called between _capture_target and the translation pipeline.
        The pipeline sees uniform white where our own windows sit, so
        the band detector's variance pass produces zero bands there —
        equivalent to hiding the windows during capture, but without
        the visible blink. Failures are silently ignored: if anything
        goes wrong, the worst case is the band detector picking up our
        own window as a "text band", which would then OCR to nothing
        usable and be dropped a step later anyway.
        """
        rects = self._collect_own_window_capture_rects()
        if not rects:
            return
        try:
            with Image.open(image_path) as handle:
                rgb = handle.convert("RGB")
            drawer = ImageDraw.Draw(rgb)
            img_w, img_h = rgb.size
            for bounds in rects:
                left = max(0, bounds.x)
                top = max(0, bounds.y)
                right = min(img_w, bounds.x + bounds.width)
                bottom = min(img_h, bounds.y + bounds.height)
                if right > left and bottom > top:
                    drawer.rectangle((left, top, right, bottom), fill=(255, 255, 255))
            rgb.save(image_path)
        except Exception:
            pass

    def _capture_target(self) -> tuple[str, CaptureBounds]:
        if self._capture_mode == "full_screen":
            return capture_full_desktop()
        if self._selected_region is None:
            raise RuntimeError("No region selected.")
        capture_bounds = self._logical_to_capture_bounds(self._selected_region)
        return capture_region(capture_bounds), capture_bounds

    def _ensure_backend_ready(self, show_main: bool) -> bool:
        self._persist_model_selection()
        if not has_ocr_support():
            message = (
                "OCR runtime is unavailable in this Python interpreter. "
                "Start RuneScan with the interpreter that has EasyOCR and MangaOCR installed."
            )
            self._set_backend_status(message)
            self._set_status("OCR not ready", "error")
            self._log_once(message)
            if show_main:
                self.show_main()
            return False
        status = inspect_lmstudio_backend(self.config.translator_model)
        self._set_backend_status(status.message)
        if not status.ready:
            self._set_status("Backend not ready", "error")
            self._log_once(status.message)
            if show_main:
                self.show_main()
            return False

        # HARD CONSTRAINT: pre-flight the VRAM budget before any
        # generation request hits LM Studio. Intercept oversized models here so we
        # never trigger CUDA out of memory in the worker thread.
        try:
            estimate = pre_flight_vram_check(
                self.config.translator_model,
                num_ctx=self.config.num_ctx,
            )
        except VramBudgetExceededError as exc:
            message = str(exc)
            self._set_backend_status(message)
            self._set_status("VRAM check failed", "error")
            self._log_once(message)
            self._refresh_vram_badge()
            if show_main:
                self.show_main()
            return False

        self._log_once(
            f"VRAM pre-flight OK: ~{estimate.total_gb:.2f} GB / "
            f"{estimate.budget_gb:.2f} GB ({estimate.breakdown()})"
        )
        self._refresh_vram_badge()
        return True

    def _handle_backend_failure(self, message: str) -> None:
        self.pause_scan(reason=message, show_main=True)
        self._set_status("Backend error", "error")

    @staticmethod
    def _estimate_scroll_dy(
        prev_signature: bytes,
        current_signature: bytes,
        capture_height_pixels: int,
        *,
        confidence_margin: float = 6.0,
    ) -> int:
        """Approximate vertical scroll between two 24x24 capture signatures.

        Returns Δy in capture-space pixels (positive = scrolled down, content
        moved up). Returns 0 when the row-shift correlation cannot find a
        confident match — that "I don't know" answer is preferable to a
        speculative shift since callers can fall back to a full capture.

        Pure stdlib helper, currently used as a building block; the scan loop
        does not gate capture strategy on it yet because the per-region cache
        already skips LM work for repeated bubbles regardless of position.
        """
        if len(prev_signature) != 24 * 24 or len(current_signature) != 24 * 24:
            return 0
        if capture_height_pixels <= 0:
            return 0

        def row_brightness(sig: bytes) -> list[float]:
            return [
                sum(sig[r * 24 + c] for c in range(24)) / 24.0
                for r in range(24)
            ]

        prev_rows = row_brightness(prev_signature)
        cur_rows = row_brightness(current_signature)

        best_shift = 0
        best_score = float("inf")
        second_best = float("inf")
        for shift in range(-12, 13):
            if shift >= 0:
                pairs = [(prev_rows[i + shift], cur_rows[i]) for i in range(24 - shift)]
            else:
                pairs = [(prev_rows[i], cur_rows[i - shift]) for i in range(24 + shift)]
            if len(pairs) < 8:
                continue
            score = sum(abs(p - c) for p, c in pairs) / len(pairs)
            if score < best_score:
                second_best = best_score
                best_score = score
                best_shift = shift
            elif score < second_best:
                second_best = score

        if best_shift == 0:
            return 0
        if second_best - best_score < confidence_margin:
            return 0
        return int(round(best_shift * capture_height_pixels / 24))

    def _capture_signature(self, image_path: str) -> bytes:
        try:
            with Image.open(image_path) as handle:
                grayscale = handle.convert("L")
                mask_bounds = self._signature_mask_capture_bounds()
                if mask_bounds:
                    drawer = ImageDraw.Draw(grayscale)
                    for bounds in mask_bounds:
                        left = max(0, bounds.x)
                        top = max(0, bounds.y)
                        right = max(left + 1, bounds.x + bounds.width)
                        bottom = max(top + 1, bounds.y + bounds.height)
                        drawer.rectangle((left, top, right, bottom), fill=255)
                width, height = grayscale.size
                if width >= 900 and height >= 700:
                    left = int(width * 0.20)
                    top = int(height * 0.16)
                    right = int(width * 0.80)
                    bottom = int(height * 0.94)
                    grayscale = grayscale.crop((left, top, right, bottom))
                thumb = grayscale.resize((24, 24), Image.BILINEAR)
                return bytes(thumb.tobytes())
        except Exception:
            return b""

    def _capture_changed(self, signature: bytes) -> bool:
        if not signature:
            return False
        if not self._last_capture_signature:
            return False
        if len(signature) != len(self._last_capture_signature):
            return True
        total = 0
        for current, previous in zip(signature, self._last_capture_signature, strict=False):
            total += abs(current - previous)
        mean_delta = total / float(len(signature))
        # Threshold tuned for scroll detection: a mean per-pixel luminance
        # delta of >=2.5 (out of 255, ~1% change) on the 24×24 masked thumb
        # corresponds to a few text rows shifting under the camera — small
        # enough to catch a single mouse-wheel tick, large enough that
        # cursor blinking / GPU jitter doesn't trigger spurious re-scans.
        return mean_delta >= 2.5

    def _probe_frame_signature(self) -> tuple[bytes, CaptureBounds | None]:
        probe_path = ""
        try:
            probe_path, probe_bounds = self._capture_target()
            return self._capture_signature(probe_path), probe_bounds
        finally:
            if probe_path:
                try:
                    Path(probe_path).unlink(missing_ok=True)
                except OSError:
                    pass

    def _signature_mask_capture_bounds(self) -> list[CaptureBounds]:
        bounds: list[CaptureBounds] = []

        for region in self._last_display_regions:
            logical = CaptureBounds(
                x=max(0, region.x - 4),
                y=max(0, region.y - 4),
                width=max(1, region.width + 8),
                height=max(1, region.height + 8),
            )
            bounds.append(self._logical_to_capture_bounds(logical))

        hud_bounds: list[CaptureBounds] = []

        def capture_hud_bounds() -> None:
            if not self.hud.is_visible():
                return
            try:
                self.hud.update_idletasks()
                width = max(1, self.hud.winfo_width())
                height = max(1, self.hud.winfo_height())
                hud_bounds.append(
                    CaptureBounds(
                        x=max(0, self.hud.winfo_x() - 8),
                        y=max(0, self.hud.winfo_y() - 8),
                        width=width + 16,
                        height=height + 16,
                    )
                )
            except Exception:
                pass

        self._call_on_ui_thread_and_wait(capture_hud_bounds)
        for logical in hud_bounds:
            bounds.append(self._logical_to_capture_bounds(logical))
        return bounds

    def _run_capture_cycle(self, show_no_text_message: bool = False, final_status: str = "Idle") -> bool:
        path = ""
        previous_overlays_visible = False
        previous_hud_visible = False
        effective_signature = b""
        frame_changed = True
        translation_elapsed = 0.0
        try:
            if final_status == "Scanning":
                probe_signature, _probe_bounds = self._probe_frame_signature()
                if probe_signature:
                    effective_signature = probe_signature
                    frame_changed = self._capture_changed(probe_signature)
                    if (
                        self._last_capture_signature
                        and not frame_changed
                        and self.overlay_manager.has_active()
                    ):
                        self._set_status(final_status, "active")
                        return True
                    if self._last_no_output_signature and probe_signature == self._last_no_output_signature:
                        self._set_status(final_status, "active")
                        return True
                    if frame_changed and self._last_capture_signature:
                        self._log_from_worker("Frame changed (scroll/typing); re-scanning.")

            self._set_status("Capturing", "busy")
            if (self.config.scan_mode or "live").strip().lower() == "panel":
                self._safe_after(lambda: self.side_panel.set_status("Capturing the screen..."))
            previous_overlays_visible, previous_hud_visible = self._prepare_clean_capture()
            path, bounds = self._capture_target()
            # Paint white over our own panel + badges in the captured PNG
            # so the band detector doesn't see them as content. Equivalent
            # to hiding the windows during capture, without the visible
            # blink the user complained about.
            self._mask_own_windows_in_capture(path)
            clean_signature = self._capture_signature(path)
            if not effective_signature:
                effective_signature = clean_signature
            if final_status != "Scanning":
                frame_changed = self._capture_changed(effective_signature)
            if effective_signature:
                self._last_capture_signature = effective_signature
            self._restore_after_capture(
                restore_overlays=previous_overlays_visible and not frame_changed,
                restore_hud=previous_hud_visible,
            )
            if (
                not frame_changed
                and final_status == "Scanning"
                and previous_overlays_visible
                and self.overlay_manager.has_active()
            ):
                self._set_status(final_status, "active")
                return True
            self._set_status("Translating", "busy")
            if (self.config.scan_mode or "live").strip().lower() == "panel":
                self._safe_after(lambda: self.side_panel.set_status("Translating current capture..."))
            translation_started = time.monotonic()
            cycle_stats: dict[str, object] = {}
            regions = translate_image(
                path,
                capture_bounds=bounds,
                config=self.config,
                log=self._log_from_worker,
                known_regions=self._last_display_regions or None,
                stats_out=cycle_stats,
            )
            translation_elapsed = time.monotonic() - translation_started
            saved = int(cycle_stats.get("lm_calls_saved", 0) or 0)
            if saved:
                self._log_from_worker(
                    f"Per-region cache skipped {saved} LM call(s) this cycle."
                )
            display_regions = self._capture_to_logical_regions(regions)
            scan_mode = (self.config.scan_mode or "live").strip().lower()
            if display_regions:
                self._last_no_output_signature = b""
                self._consecutive_no_output_cycles = 0
                self._no_output_started_at = 0.0
                self._vram_popup_shown = False
                self._last_display_regions = list(display_regions)
                # Skip the re-render + log when this cycle's output matches the
                # last one we drew. translate_image cache-hits return the same
                # regions for identical captures, and probe-signature noise
                # (e.g. panel pixels) can cause the cycle to fire repeatedly on
                # a static page. Without this dedupe the side panel and HUD
                # flicker, and the log spams "Rendered N region(s)" every tick.
                render_signature = tuple(
                    (r.x, r.y, r.width, r.height, r.translation or "", r.source_text or "")
                    for r in display_regions
                )
                if render_signature == self._last_render_signature:
                    self._set_status(final_status, "active" if final_status == "Scanning" else "idle")
                    return True
                self._last_render_signature = render_signature
                if scan_mode == "panel":
                    # Panel mode: translations go to the docked panel as
                    # ordered cards, and we paint small numbered badges
                    # (1, 2, 3...) on screen at each block's position so
                    # the user can map a card back to its source paragraph.
                    sorted_regions = sorted(display_regions, key=lambda r: (r.y, r.x))
                    self._safe_after(self.overlay_manager.clear)
                    self._safe_after(lambda regs=sorted_regions: self.side_panel.update_regions(regs))
                    self._safe_after(lambda regs=sorted_regions: self.block_markers.update(regs))
                else:
                    self._safe_after(self.block_markers.clear)
                    self._safe_after(lambda: self.overlay_manager.update_regions(display_regions, self.config.dedupe_grid))
                self._overlay_count += len(display_regions)
                self._safe_after(lambda: self.counter_var.set(f"{self._overlay_count} overlays rendered"))
            else:
                if effective_signature:
                    self._last_no_output_signature = effective_signature
                if self._consecutive_no_output_cycles == 0:
                    self._no_output_started_at = time.monotonic()
                self._consecutive_no_output_cycles += 1
            if not display_regions and frame_changed:
                self._last_display_regions = []
                self._last_render_signature = ()
                if scan_mode == "panel":
                    self._safe_after(lambda: self.side_panel.update_regions([]))
                    self._safe_after(self.block_markers.clear)
                else:
                    self._safe_after(self.overlay_manager.clear)
            # Suppress the modal warning until we've genuinely stalled. The
            # earlier 4-cycle / 12-second threshold fired too eagerly during
            # legitimate slow first scans, and the modal itself ends up in the
            # next capture — corrupting subsequent cycles in a feedback loop.
            # Bumped to 8 cycles / 30 s and 30 s single-cycle stall.
            if (
                not display_regions
                and not self._vram_popup_shown
                and (
                    translation_elapsed >= 30.0
                    or (
                        final_status == "Scanning"
                        and self._consecutive_no_output_cycles >= 8
                        and self._no_output_started_at
                        and (time.monotonic() - self._no_output_started_at) >= 30.0
                    )
                )
            ):
                self._vram_popup_shown = True
                self._safe_after(
                    lambda: messagebox.showwarning(
                        "RuneScan",
                        "Translation produced no overlays after multiple attempts. "
                        "The pre-flight VRAM check passed, so this is most likely "
                        "slow inference, a stuck model, or no readable non-English "
                        "text in the capture. Open the main window to inspect the log.",
                    )
                )
            if display_regions:
                self._log_from_worker(f"Rendered {len(display_regions)} region(s).")
                for region in display_regions[:3]:
                    self._log_from_worker(
                        f"Overlay box: x={region.x}, y={region.y}, w={region.width}, h={region.height}"
                    )
            elif show_no_text_message:
                self._log_from_worker("No non-English text detected in the current capture.")
            self._set_status(final_status, "active" if final_status == "Scanning" else "idle")
            return True
        except VramBudgetExceededError as exc:
            # Pre-flight tripped mid-scan (e.g. user pulled a bigger model).
            self._handle_backend_failure(str(exc))
            self._safe_after(self._refresh_vram_badge)
            return False
        except (LMStudioUnavailableError, LMStudioModelNotLoadedError) as exc:
            self._handle_backend_failure(str(exc))
            return False
        except TranslationBackendError as exc:
            self._handle_backend_failure(str(exc))
            return False
        except Exception as exc:
            self._log_from_worker(f"Capture failed: {exc}")
            self._set_status("Error", "error")
            return False
        finally:
            if path:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass

    def _scan_loop(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            keep_running = self._run_capture_cycle(show_no_text_message=False, final_status="Scanning")
            if not keep_running:
                if self._is_scanning:
                    self.pause_scan(show_main=True)
                return
            # Re-read scan_interval_sec each tick so live changes in the
            # Settings tab apply on the very next sleep, not just after a
            # scan restart.
            interval = max(1.0, float(self.config.scan_interval_sec))
            elapsed = time.monotonic() - started
            delay = max(0.0, interval - elapsed)
            self._stop_event.wait(delay)
        self.pause_scan()

    def _set_backend_status(self, text: str) -> None:
        self._safe_after(lambda: self.backend_var.set(text))
        self._safe_after(lambda: self.hud.set_detail(text))

    def _set_status(self, value: str, state: str = "idle") -> None:
        def apply() -> None:
            self.status_var.set(value)
            self.hud.set_status(value, state=state)

        self._safe_after(apply)

    def _log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _log_once(self, message: str) -> None:
        if message == self._last_logged_error:
            return
        self._last_logged_error = message
        self._log_from_worker(message)

    def _log_from_worker(self, message: str) -> None:
        self._safe_after(lambda: self._log(message))

    def _safe_after(self, fn) -> None:
        try:
            if threading.current_thread() is threading.main_thread():
                fn()
            else:
                self._ui_queue.put_nowait(fn)
        except Exception:
            pass

    def _drain_ui_queue(self) -> None:
        try:
            while True:
                fn = self._ui_queue.get_nowait()
                try:
                    fn()
                except Exception:
                    pass
        except queue.Empty:
            pass
        try:
            self.root.after(30, self._drain_ui_queue)
        except Exception:
            pass

    def _on_close(self) -> None:
        self._stop_event.set()
        self._is_scanning = False
        try:
            self.hud.destroy()
        except Exception:
            pass
        self.overlay_manager.destroy()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


MangaLensApp = RuneScanApp


def launch_app() -> None:
    RuneScanApp().run()


if __name__ == "__main__":
    launch_app()
