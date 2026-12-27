"""AI Autotyper - Studio UI & typing engine.

Two modes:
  1. Type my text     : types exactly what you paste in the box.
  2. Generate with AI : sends your prompt to Ollama, Gemini, or OpenAI and types
                        the generated reply or code into any focused window.

Press ESC at any time to stop typing.
"""
import ctypes
import json
import os
import queue
import random
import sys
import threading
import time
import traceback

import customtkinter as ctk
import requests
from pynput import keyboard
from pynput.keyboard import Controller, Key

from extras import Extras, active_window
from providers import load_key, save_key, stream_ai

# ---------- Backend configuration ----------
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"  # editable in the UI; check AI Studio for current names
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_DEFAULT_MODEL = "gpt-5.6-terra"  # editable in the UI; copy the exact name from OpenAI's models page

BACKENDS = ["Ollama (local)", "Gemini (API key)", "OpenAI (API key)", "Claude (API key)"]
BACKEND_UI_TABS = ["Ollama (Local)", "Gemini", "OpenAI", "Claude"]
BACKEND_KEYS = {
    BACKENDS[0]: "ollama",
    BACKENDS[1]: "gemini",
    BACKENDS[2]: "openai",
    BACKEND_UI_TABS[0]: "ollama",
    BACKEND_UI_TABS[1]: "gemini",
    BACKEND_UI_TABS[2]: "openai",
    BACKENDS[3]: "claude",
    BACKEND_UI_TABS[3]: "claude",
}
BACKEND_KEY_TO_TAB = {
    "ollama": BACKEND_UI_TABS[0],
    "gemini": BACKEND_UI_TABS[1],
    "openai": BACKEND_UI_TABS[2],
    "claude": BACKEND_UI_TABS[3],
}
BACKEND_KEY_TO_CFG = {
    "ollama": BACKENDS[0],
    "gemini": BACKENDS[1],
    "openai": BACKENDS[2],
    "claude": BACKENDS[3],
}
BACKEND_NAMES = {"ollama": "Ollama", "gemini": "Gemini", "openai": "OpenAI", "claude": "Claude"}
DEFAULT_MODELS = {"ollama": DEFAULT_MODEL, "gemini": GEMINI_DEFAULT_MODEL, "openai": OPENAI_DEFAULT_MODEL, "claude": "claude-sonnet-5-6"}
MODEL_PRESETS = {
    "ollama": ["llama3.2:3b", "qwen2.5-coder:7b", "deepseek-coder-v2", "llama3.1:8b"],
    "gemini": ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.5-pro"],
    "openai": ["gpt-5.6-terra", "gpt-4o", "o3-mini"],
    "claude": ["claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"],
}
ENV_VARS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}

kb = Controller()
stop_event = threading.Event()
pause_event = threading.Event()  # F8 toggles
injecting = threading.Event()  # set while WE send Esc, so it doesn't trigger Stop


# ---------- AI backend ----------
CODE_SYSTEM_PROMPT = (
    "You are an expert programmer. Reply with ONLY clean, correct, runnable code, "
    "with no explanations or markdown. Use Python unless another language is named. "
    "Indent with exactly 4 spaces, keep each statement on a single line, avoid "
    "triple-quoted strings and keep comments brief."
)

AI_ACTIONS = {
    "✦ Draft": "Write the text requested below.",
    "Improve": "Improve the clarity and flow of the text below, keeping its meaning and language.",
    "Fix grammar": "Fix only spelling, grammar and punctuation in the text below.",
    "Shorten": "Make the text below shorter while keeping the key points.",
}


def stream_from_ollama(prompt, model, code_mode=False):
    """Yield text chunks from Ollama as they are generated."""
    payload = {"model": model, "prompt": prompt, "stream": True}
    if code_mode:
        payload["system"] = CODE_SYSTEM_PROMPT
        payload["options"] = {"temperature": 0.2, "num_ctx": 4096}
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if stop_event.is_set():
                return
            if not line:
                continue
            data = json.loads(line)
            yield data.get("response", "")
            if data.get("done"):
                return


def strip_fences(chunks):
    """Drop markdown ``` lines from a stream of chunks (works line by line)."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if not line.strip().startswith("```"):
                yield line + "\n"
    if buf and not buf.strip().startswith("```"):
        yield buf


# ---------- Typing engine ----------
class Typer:
    """Types text with human-like delays.

    In code mode, leading whitespace is NOT typed as-is (editors auto-indent
    on Enter, which would double it). Instead, after each line is typed we
    select whatever indentation the editor inserted and replace it with the
    line's real indentation.
    """

    def __init__(self, cps, jitter, code_mode=False, on_char=None, target=0, on_lost=None):
        self.target = target
        self.on_lost = on_lost
        self.base = 1.0 / max(cps, 1)
        self.jitter = jitter
        self.code_mode = code_mode
        self.on_char = on_char
        self.typed_count = 0
        self.indent = ""
        self.at_line_start = True

    def _type(self, ch):
        if self.target and not pause_event.is_set() and active_window()[0] != self.target:
            pause_event.set()
            if self.on_lost:
                self.on_lost()
        while pause_event.is_set() and not stop_event.is_set():
            time.sleep(0.1)
        if stop_event.is_set():
            return
        if self.target and active_window()[0] != self.target:
            return self._type(ch)  # resumed in the wrong window: pause again
        kb.type(ch)  # handles newlines, tabs and unicode
        self.typed_count += 1
        if self.on_char is not None:
            self.on_char(self.typed_count)
        time.sleep(max(0.005, self.base * random.uniform(1 - self.jitter, 1 + self.jitter)))

    def _fix_indent(self):
        # 1. Esc closes any autocomplete popup that would swallow Home.
        injecting.set()
        kb.tap(Key.esc)
        time.sleep(0.12)
        injecting.clear()
        # 2. Home -> first non-space char; Shift+Home -> select back to column 0
        #    (this selects the editor's auto-indent); then type the real indent.
        kb.tap(Key.home)
        time.sleep(0.08)
        with kb.pressed(Key.shift):
            kb.tap(Key.home)
        time.sleep(0.08)
        kb.type(self.indent)
        time.sleep(0.08)
        kb.tap(Key.end)
        time.sleep(0.08)

    def _end_line(self):
        if self.indent and not self.at_line_start:
            self._fix_indent()
        self.indent = ""
        self.at_line_start = True

    def feed(self, text):
        """Type a chunk of text. Returns False if stopped."""
        for ch in text:
            if stop_event.is_set():
                return False
            if not self.code_mode:
                self._type(ch)
                continue
            if ch == "\r":
                continue
            if ch == "\n":
                self._end_line()
                self._type(ch)
                continue
            if self.at_line_start and ch in " \t":
                self.indent += ch  # hold back leading whitespace
                self.typed_count += 1
                if self.on_char is not None:
                    self.on_char(self.typed_count)
                continue
            self.at_line_start = False
            self._type(ch)
        return True

    def finish(self):
        if self.code_mode and not stop_event.is_set():
            self._end_line()


# ---------- Persistence & logging ----------
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".ai_autotyper.json")
LOG_PATH = os.path.join(os.path.expanduser("~"), "ai_autotyper_log.txt")


def log(msg):
    """Append a line to the log file (helps diagnose problems)."""
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


# ---------- Design tokens & OS integration ----------
PALETTE = {
    "bg_app": ("#F5F3FF", "#07060F"),
    "bg_card": ("#FFFFFF", "#110F1F"),
    "bg_inset": ("#FAF9FF", "#0B0A16"),
    "bg_pill": ("#EDE9FE", "#1C1933"),
    "bg_pill_hover": ("#DDD6FE", "#2A2550"),
    "border": ("#DDD6FE", "#2B2552"),
    "border_focus": ("#7C3AED", "#22D3EE"),
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#475569", "#94A3B8"),
    "text_muted": ("#64748B", "#64748B"),
    "accent": ("#7C3AED", "#8B5CF6"),
    "accent_hover": ("#6D28D9", "#7C3AED"),
    "accent_soft": ("#EDE9FE", "#241A4D"),
    "accent_text": ("#6D28D9", "#67E8F9"),
    "danger": ("#DC2626", "#E11D48"),
    "danger_hover": ("#B91C1C", "#BE123C"),
    "danger_soft": ("#FEE2E2", "#2D121D"),
    "danger_text": ("#B91C1C", "#FDA4AF"),
    "ok": ("#059669", "#10B981"),
    "warn": ("#D97706", "#F59E0B"),
    "err": ("#DC2626", "#F43F5E"),
    "idle_dot": ("#64748B", "#64748B"),
    "progress_track": ("#EDE9FE", "#1C1933"),
}

MODE_TYPE_LABEL = "Type My Text"
MODE_AI_LABEL = "Generate with AI"
MODE_LABELS = [MODE_TYPE_LABEL, MODE_AI_LABEL]

SPEED_PRESETS = {
    "Relaxed": (6, 30),
    "Natural": (12, 35),
    "Fast": (24, 20),
    "Turbo": (40, 5),
}


def apply_windows_titlebar(window, dark: bool):
    """Tint the native Windows title bar to match the active Dark/Light theme."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id()) or window.winfo_id()
        dwmapi = ctypes.windll.dwmapi
        use_dark = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):  # DWMWA_USE_IMMUTABLE_DARK_MODE (Win 11 / Win 10)
            dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
        # DWMWA_CAPTION_COLOR = 35, COLORREF = 0x00BBGGRR
        caption_color = ctypes.c_int(0x000F0607 if dark else 0x00FFF3F5)
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_color), ctypes.sizeof(caption_color))
    except Exception:
        pass


def build_app_icon():
    """Create a crisp indigo keycap/spark icon via Pillow if installed."""
    try:
        from PIL import Image, ImageDraw, ImageTk

        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([2, 2, size - 3, size - 3], radius=16, fill=(79, 70, 229, 255))
        draw.rounded_rectangle([6, 6, size - 7, size - 9], radius=12, fill=(99, 102, 241, 255))
        # Stylized cursor & keystroke bars
        draw.rounded_rectangle([16, 18, 22, 46], radius=3, fill=(255, 255, 255, 255))
        draw.rounded_rectangle([28, 22, 48, 28], radius=3, fill=(224, 231, 255, 245))
        draw.rounded_rectangle([28, 33, 42, 39], radius=3, fill=(165, 180, 252, 235))
        return ImageTk.PhotoImage(img)
    except Exception:
        return None


def format_duration(seconds: float) -> str:
    """Format estimated typing time cleanly."""
    if seconds <= 0:
        return "0s"
    sec = int(round(seconds))
    if sec < 60:
        return f"~{sec}s"
    mins, rem = divmod(sec, 60)
    return f"~{mins}m {rem}s" if rem else f"~{mins}m"


class LogViewerWindow(ctk.CTkToplevel):
    """Modal-style floating log viewer for quick diagnostics."""

    def __init__(self, master, dark: bool):
        super().__init__(master)
        self.title("AI Autotyper — Activity Log")
        self.geometry("540x400")
        self.minsize(420, 300)
        self.configure(fg_color=PALETTE["bg_app"])
        self.attributes("-topmost", master.is_topmost)
        self.after(60, lambda: apply_windows_titlebar(self, dark))

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(
            top,
            text="Activity Log",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=PALETTE["text_primary"],
        ).pack(side="left")
        ctk.CTkLabel(
            top,
            text=LOG_PATH,
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["text_muted"],
        ).pack(side="left", padx=(10, 0))

        self.text = ctk.CTkTextbox(
            self,
            corner_radius=10,
            border_width=1,
            border_color=PALETTE["border"],
            fg_color=PALETTE["bg_card"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="word",
        )
        self.text.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            btns,
            text="Refresh",
            width=90,
            height=32,
            corner_radius=8,
            fg_color=PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.refresh,
        ).pack(side="left")
        ctk.CTkButton(
            btns,
            text="Clear Log",
            width=90,
            height=32,
            corner_radius=8,
            fg_color=PALETTE["danger_soft"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["danger_text"],
            command=self.clear_log,
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            btns,
            text="Close",
            width=80,
            height=32,
            corner_radius=8,
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            command=self.destroy,
        ).pack(side="right")

        self.refresh()

    def refresh(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        try:
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                lines = f.readlines()[-250:]
            content = "".join(lines) if lines else "Log file is currently empty."
        except OSError:
            content = "No log file created yet."
        self.text.insert("1.0", content)
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear_log(self):
        try:
            with open(LOG_PATH, "w", encoding="utf-8") as f:
                f.write("")
        except OSError:
            pass
        self.refresh()


class App(Extras, ctk.CTk):
    def __init__(self):
        self.cfg = load_config()
        self.ui_queue = queue.Queue()
        appearance = self.cfg.get("appearance", "Dark")
        if appearance not in ("Dark", "Light"):
            appearance = "Dark"
        ctk.set_appearance_mode(appearance)
        ctk.set_default_color_theme("blue")

        super().__init__()
        self.title("AI Autotyper")
        self.normal_geometry = "610x680"
        self.geometry(self.normal_geometry)
        self.minsize(540, 560)
        self.configure(fg_color=PALETTE["bg_app"])

        self.is_topmost = bool(self.cfg.get("topmost", True))
        self.attributes("-topmost", self.is_topmost)
        self.is_mini = False
        self.is_busy = False
        self.show_api_key = False
        self.log_window = None
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self._app_icon = build_app_icon()
        if self._app_icon is not None:
            self.after(250, lambda: self._apply_icon())
        self.after(50, lambda: apply_windows_titlebar(self, self.is_dark()))

        self.models = {k: self.cfg.get(f"model_{k}", DEFAULT_MODELS[k]) for k in DEFAULT_MODELS}
        self.backend_key = BACKEND_KEYS.get(self.cfg.get("backend"), "ollama")
        self.keys = {k: load_key(k) or os.environ.get(v, "") for k, v in ENV_VARS.items()}

        self.build_header()
        self.build_mode_bar()
        self.build_footer()  # packed side="bottom" before body so dock stays pinned
        self.build_body()

        saved_mode = self.cfg.get("mode", MODE_TYPE_LABEL)
        if saved_mode not in MODE_LABELS:
            saved_mode = MODE_AI_LABEL if "ai" in str(saved_mode).lower() else MODE_TYPE_LABEL
        self.mode_btn.set(saved_mode)
        self.on_mode_change(saved_mode)
        self.apply_backend_visibility()
        self.sync_preset_highlight()
        self.apply_code_font()
        self.update_stats()

        self.bind("<Control-Return>", lambda _e: self.start() if not self.is_busy else None)
        self.bind("<Control-m>", lambda _e: self.toggle_mini_mode())
        self.actions = AI_ACTIONS
        self.start_hotkey()
        self.after(50, self.poll_queue)

    def _apply_icon(self):
        try:
            if self._app_icon is not None:
                self.iconphoto(False, self._app_icon)
        except Exception:
            pass

    def is_dark(self) -> bool:
        return self.theme_btn.get() == "Dark"

    # ----- Layout sections -----
    def build_header(self):
        self.header_wrap = ctk.CTkFrame(self, fg_color="transparent")
        self.header_wrap.pack(fill="x", padx=18, pady=(12, 6))

        top_row = ctk.CTkFrame(self.header_wrap, fg_color="transparent")
        top_row.pack(fill="x")

        # Left: Brand mark + title + pill badge
        brand = ctk.CTkFrame(top_row, fg_color="transparent")
        brand.pack(side="left")

        self.brand_badge = ctk.CTkLabel(
            brand,
            text="✦",
            width=36,
            height=36,
            corner_radius=10,
            fg_color=PALETTE["accent"],
            text_color="#FFFFFF",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.brand_badge.pack(side="left")

        title_stack = ctk.CTkFrame(brand, fg_color="transparent")
        title_stack.pack(side="left", padx=(10, 0))

        title_line = ctk.CTkFrame(title_stack, fg_color="transparent")
        title_line.pack(anchor="w")
        ctk.CTkLabel(
            title_line,
            text="AI Autotyper",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=PALETTE["text_primary"],
        ).pack(side="left")
        self.studio_pill = ctk.CTkLabel(
            title_line,
            text="✦ AI",
            corner_radius=6,
            height=20,
            padx=7,
            fg_color=PALETTE["accent_soft"],
            text_color=PALETTE["accent_text"],
            font=ctk.CTkFont(size=10, weight="bold"),
        )
        self.studio_pill.pack(side="left", padx=(8, 0))

        self.subtitle_lbl = ctk.CTkLabel(
            title_stack,
            text="Draft with AI, refine it, then type it anywhere",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE["text_secondary"],
        )
        self.subtitle_lbl.pack(anchor="w")

        # Right: Pin, Mini HUD, Dark/Light
        controls = ctk.CTkFrame(top_row, fg_color="transparent")
        controls.pack(side="right", anchor="n", pady=(2, 0))

        self.pin_btn = ctk.CTkButton(
            controls,
            text="Pinned" if self.is_topmost else "Pin",
            width=64,
            height=28,
            corner_radius=8,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["accent_soft"] if self.is_topmost else PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["accent_text"] if self.is_topmost else PALETTE["text_secondary"],
            command=self.toggle_topmost,
        )
        self.pin_btn.pack(side="left", padx=(0, 6))

        self.mini_btn = ctk.CTkButton(
            controls,
            text="Mini",
            width=54,
            height=28,
            corner_radius=8,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.toggle_mini_mode,
        )
        self.mini_btn.pack(side="left", padx=(0, 6))

        self.theme_btn = ctk.CTkSegmentedButton(
            controls,
            values=["Dark", "Light"],
            width=96,
            height=28,
            corner_radius=8,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            selected_color=PALETTE["accent"],
            selected_hover_color=PALETTE["accent_hover"],
            unselected_color=PALETTE["bg_pill"],
            unselected_hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.on_theme,
        )
        self.theme_btn.set(self.cfg.get("appearance", "Dark"))
        self.theme_btn.pack(side="left")

    def build_mode_bar(self):
        self.mode_wrap = ctk.CTkFrame(self, fg_color="transparent")
        self.mode_wrap.pack(fill="x", padx=18, pady=(0, 4))

        self.mode_btn = ctk.CTkSegmentedButton(
            self.mode_wrap,
            values=MODE_LABELS,
            height=34,
            corner_radius=10,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            selected_color=PALETTE["accent"],
            selected_hover_color=PALETTE["accent_hover"],
            unselected_color=PALETTE["bg_pill"],
            unselected_hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.on_mode_change,
        )
        self.mode_btn.pack(fill="x")

    def build_footer(self):
        self.foot_card = ctk.CTkFrame(
            self,
            corner_radius=14,
            fg_color=PALETTE["bg_card"],
            border_width=1,
            border_color=PALETTE["border"],
        )
        self.foot_card.pack(side="bottom", fill="x", padx=18, pady=(6, 12))

        inner = ctk.CTkFrame(self.foot_card, fg_color="transparent")
        inner.pack(fill="x", padx=14, pady=10)

        # Status pill + telemetry line above buttons
        status_row = ctk.CTkFrame(inner, fg_color="transparent")
        status_row.pack(fill="x", pady=(0, 6))

        self.status_dot = ctk.CTkLabel(
            status_row,
            text="●",
            width=14,
            font=ctk.CTkFont(size=12),
            text_color=PALETTE["idle_dot"],
        )
        self.status_dot.pack(side="left", anchor="n")

        self.status = ctk.CTkLabel(
            status_row,
            text="Ready — Press Start, then focus your target window.",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=PALETTE["text_secondary"],
            wraplength=420,
            justify="left",
            anchor="w",
        )
        self.status.pack(side="left", fill="x", expand=True, padx=(4, 8))

        self.progress_pct_lbl = ctk.CTkLabel(
            status_row,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=PALETTE["accent_text"],
        )
        self.progress_pct_lbl.pack(side="right")

        # Sleek progress track (always mounted at consistent height to prevent layout jump)
        self.progress = ctk.CTkProgressBar(
            inner,
            height=6,
            corner_radius=3,
            fg_color=PALETTE["progress_track"],
            progress_color=PALETTE["accent"],
        )
        self.progress.set(0)
        self.progress.pack(fill="x", pady=(0, 8))

        # Action buttons
        btn_row = ctk.CTkFrame(inner, fg_color="transparent")
        btn_row.pack(fill="x")
        btn_row.grid_columnconfigure(0, weight=3)
        btn_row.grid_columnconfigure(1, weight=1)

        self.start_btn = ctk.CTkButton(
            btn_row,
            text="▶  Start Typing",
            height=40,
            corner_radius=10,
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.start,
        )
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.stop_btn = ctk.CTkButton(
            btn_row,
            text="■  Stop (Esc)",
            height=40,
            corner_radius=10,
            fg_color=PALETTE["danger_soft"],
            hover_color=PALETTE["danger_hover"],
            text_color=PALETTE["danger_text"],
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.on_stop_clicked,
        )
        self.stop_btn.grid(row=0, column=1, sticky="ew")

        # Footer micro-hints
        self.foot_hint_row = ctk.CTkFrame(inner, fg_color="transparent")
        self.foot_hint_row.pack(fill="x", pady=(6, 0))
        ctk.CTkLabel(
            self.foot_hint_row,
            text="Ctrl+Enter start  ·  F8 pause  ·  Esc stop  ·  Ctrl+M mini",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["text_muted"],
        ).pack(side="left")
        ctk.CTkButton(
            self.foot_hint_row,
            text="View Log",
            width=64,
            height=22,
            corner_radius=6,
            font=ctk.CTkFont(size=11),
            fg_color="transparent",
            hover_color=PALETTE["bg_pill"],
            text_color=PALETTE["text_secondary"],
            command=self.open_logs,
        ).pack(side="right")

    def card(self, title: str):
        frame = ctk.CTkFrame(
            self.body,
            corner_radius=14,
            fg_color=PALETTE["bg_card"],
            border_width=1,
            border_color=PALETTE["border"],
        )
        frame.pack(fill="x", padx=10, pady=5)
        header = ctk.CTkFrame(frame, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(10, 6))
        label = ctk.CTkLabel(
            header,
            text=title,
            anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=PALETTE["text_secondary"],
        )
        label.pack(side="left")
        return frame, header, label

    def add_slider(self, parent, title: str, fmt: str, lo: int, hi: int, value: int, on_change=None):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=3)
        row.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            row,
            text=title,
            width=112,
            anchor="w",
            font=ctk.CTkFont(size=13),
            text_color=PALETTE["text_primary"],
        )
        title_lbl.grid(row=0, column=0, sticky="w")

        badge = ctk.CTkLabel(
            row,
            text=fmt.format(value),
            width=112,
            height=24,
            corner_radius=6,
            fg_color=PALETTE["bg_pill"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(size=11, weight="bold"),
        )

        def handle_slide(v):
            iv = int(round(v))
            badge.configure(text=fmt.format(iv))
            if on_change:
                on_change(iv)

        slider = ctk.CTkSlider(
            row,
            from_=lo,
            to=hi,
            number_of_steps=hi - lo,
            height=16,
            fg_color=PALETTE["bg_pill"],
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            command=handle_slide,
        )
        slider.set(value)
        slider.grid(row=0, column=1, sticky="ew", padx=(8, 10))
        badge.grid(row=0, column=2, sticky="e")
        return slider, badge

    def build_body(self):
        self.body = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=PALETTE["bg_pill"],
            scrollbar_button_hover_color=PALETTE["bg_pill_hover"],
        )
        self.body.pack(fill="both", expand=True, padx=8, pady=0)

        # 1. Text / Prompt card
        self.text_card, text_hdr, self.text_title = self.card("TEXT TO TYPE")

        actions = ctk.CTkFrame(text_hdr, fg_color="transparent")
        actions.pack(side="right")

        self.stats_pill = ctk.CTkLabel(
            actions,
            text="0 chars · ~0s",
            height=24,
            corner_radius=6,
            padx=8,
            fg_color=PALETTE["bg_pill"],
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.stats_pill.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            actions,
            text="Paste",
            width=52,
            height=24,
            corner_radius=6,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.paste_from_clipboard,
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            actions,
            text="Clear",
            width=52,
            height=24,
            corner_radius=6,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_secondary"],
            command=self.clear_text,
        ).pack(side="left")

        self.box = ctk.CTkTextbox(
            self.text_card,
            height=108,
            wrap="word",
            corner_radius=10,
            border_width=1,
            border_color=PALETTE["border"],
            fg_color=PALETTE["bg_inset"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family="Segoe UI", size=13),
        )
        self.box.pack(fill="x", padx=14, pady=(0, 12))
        self.box.bind("<FocusIn>", lambda _e: self.box.configure(border_color=PALETTE["border_focus"]))
        self.box.bind("<FocusOut>", lambda _e: self.box.configure(border_color=PALETTE["border"]))
        self.box.bind("<KeyRelease>", lambda _e: self.update_stats())

        bar = ctk.CTkFrame(self.text_card, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(0, 12))
        self.ai_buttons = []
        for name in [*AI_ACTIONS, "↶ Undo"]:
            cmd = self.undo_ai if name == "↶ Undo" else (lambda n=name: self.ai_assist(n))
            btn = ctk.CTkButton(
                bar, text=name, width=60, height=28, corner_radius=14,
                border_width=1, border_color=PALETTE["border"],
                fg_color=PALETTE["accent_soft"], hover_color=PALETTE["bg_pill_hover"],
                text_color=PALETTE["accent_text"], command=cmd,
            )
            btn.pack(side="left", expand=True, fill="x", padx=2)
            self.ai_buttons.append(btn)
        self.previous_text = None
        self.build_snippet_row(self.text_card)

        # 2. AI settings card (hidden in Type mode)
        self.ai_card, ai_hdr, _ = self.card("AI ENGINE")

        self.ai_badge = ctk.CTkLabel(
            ai_hdr,
            text="Local Runtime",
            height=22,
            corner_radius=6,
            padx=8,
            fg_color=PALETTE["accent_soft"],
            text_color=PALETTE["accent_text"],
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.ai_badge.pack(side="right")

        self.backend_tabs = ctk.CTkSegmentedButton(
            self.ai_card,
            values=BACKEND_UI_TABS,
            height=34,
            corner_radius=8,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            selected_color=PALETTE["accent"],
            selected_hover_color=PALETTE["accent_hover"],
            unselected_color=PALETTE["bg_pill"],
            unselected_hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.on_backend_change,
        )
        self.backend_tabs.set(BACKEND_KEY_TO_TAB[self.backend_key])
        self.backend_tabs.pack(fill="x", padx=14, pady=(0, 8))

        ai_grid = ctk.CTkFrame(self.ai_card, fg_color="transparent")
        ai_grid.pack(fill="x", padx=14, pady=(0, 10))
        ai_grid.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            ai_grid,
            text="Model",
            width=72,
            anchor="w",
            font=ctk.CTkFont(size=13),
            text_color=PALETTE["text_primary"],
        ).grid(row=0, column=0, sticky="w", pady=5)

        self.model = ctk.CTkComboBox(
            ai_grid,
            values=MODEL_PRESETS[self.backend_key],
            height=34,
            corner_radius=8,
            border_width=1,
            border_color=PALETTE["border"],
            fg_color=PALETTE["bg_inset"],
            button_color=PALETTE["bg_pill"],
            button_hover_color=PALETTE["bg_pill_hover"],
            dropdown_fg_color=PALETTE["bg_card"],
            dropdown_hover_color=PALETTE["bg_pill"],
            dropdown_text_color=PALETTE["text_primary"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.model.set(self.models[self.backend_key])
        self.model.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=5)

        self.key_label = ctk.CTkLabel(
            ai_grid,
            text="API Key",
            width=72,
            anchor="w",
            font=ctk.CTkFont(size=13),
            text_color=PALETTE["text_primary"],
        )
        self.key_label.grid(row=1, column=0, sticky="w", pady=5)

        self.api_key = ctk.CTkEntry(
            ai_grid,
            show="*",
            height=34,
            corner_radius=8,
            border_width=1,
            border_color=PALETTE["border"],
            fg_color=PALETTE["bg_inset"],
            text_color=PALETTE["text_primary"],
            placeholder_text="Paste API key (kept in your OS keychain)",
        )
        self.api_key.grid(row=1, column=1, sticky="ew", padx=(8, 6), pady=5)
        if self.keys.get(self.backend_key):
            self.api_key.insert(0, self.keys[self.backend_key])

        self.key_toggle_btn = ctk.CTkButton(
            ai_grid,
            text="Show",
            width=58,
            height=34,
            corner_radius=8,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=PALETTE["bg_pill"],
            hover_color=PALETTE["bg_pill_hover"],
            text_color=PALETTE["text_primary"],
            command=self.toggle_api_key_visibility,
        )
        self.key_toggle_btn.grid(row=1, column=2, sticky="e", pady=5)

        # 3. Typing dynamics card
        self.options_card, opt_hdr, _ = self.card("TYPING DYNAMICS")

        presets_bar = ctk.CTkFrame(opt_hdr, fg_color="transparent")
        presets_bar.pack(side="right")
        self.preset_buttons = {}
        for name in SPEED_PRESETS:
            btn = ctk.CTkButton(
                presets_bar,
                text=name,
                width=56,
                height=24,
                corner_radius=6,
                font=ctk.CTkFont(size=11, weight="bold"),
                fg_color=PALETTE["bg_pill"],
                hover_color=PALETTE["bg_pill_hover"],
                text_color=PALETTE["text_secondary"],
                command=lambda n=name: self.apply_speed_preset(n),
            )
            btn.pack(side="left", padx=(4, 0))
            self.preset_buttons[name] = btn

        self.delay, self.delay_badge = self.add_slider(
            self.options_card, "Start Delay", "{} s", 1, 30, self.cfg.get("delay", 5)
        )
        self.speed, self.speed_badge = self.add_slider(
            self.options_card,
            "Speed",
            "{} cps",
            2,
            40,
            self.cfg.get("speed", 10),
            on_change=self._on_speed_change,
        )
        self.jitter, self.jitter_badge = self.add_slider(
            self.options_card,
            "Rhythm Variation",
            "{} %",
            0,
            80,
            self.cfg.get("jitter", 40),
            on_change=lambda _v: self.sync_preset_highlight(),
        )
        self._format_speed_badge(int(round(self.speed.get())))

        # Code mode inset box
        code_box = ctk.CTkFrame(
            self.options_card,
            corner_radius=10,
            fg_color=PALETTE["bg_inset"],
            border_width=1,
            border_color=PALETTE["border"],
        )
        code_box.pack(fill="x", padx=14, pady=(8, 12))

        code_text = ctk.CTkFrame(code_box, fg_color="transparent")
        code_text.pack(side="left", fill="x", expand=True, padx=12, pady=8)
        ctk.CTkLabel(
            code_text,
            text="Code Mode",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE["text_primary"],
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            code_text,
            text="Corrects IDE auto-indent & strips markdown code fences",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE["text_secondary"],
            anchor="w",
        ).pack(anchor="w")

        self.code_mode = ctk.CTkSwitch(
            code_box,
            text="",
            width=46,
            progress_color=PALETTE["accent"],
            button_color="#FFFFFF",
            button_hover_color="#E2E8F0",
            command=self.apply_code_font,
        )
        if self.cfg.get("code_mode", False):
            self.code_mode.select()
        self.code_mode.pack(side="right", padx=12)

    # ----- Interactive helpers -----
    def _format_speed_badge(self, cps: int):
        wpm = cps * 12  # ~5 chars per word
        self.speed_badge.configure(text=f"{cps} cps · {wpm} wpm")

    def _on_speed_change(self, cps: int):
        self._format_speed_badge(cps)
        self.sync_preset_highlight()
        self.update_stats()

    def apply_speed_preset(self, name: str):
        cps, jit = SPEED_PRESETS[name]
        self.speed.set(cps)
        self.jitter.set(jit)
        self._format_speed_badge(cps)
        self.jitter_badge.configure(text=f"{jit} %")
        self.sync_preset_highlight()
        self.update_stats()

    def sync_preset_highlight(self):
        cur_cps = int(round(self.speed.get()))
        cur_jit = int(round(self.jitter.get()))
        for name, (cps, jit) in SPEED_PRESETS.items():
            active = cur_cps == cps and cur_jit == jit
            self.preset_buttons[name].configure(
                fg_color=PALETTE["accent_soft"] if active else PALETTE["bg_pill"],
                text_color=PALETTE["accent_text"] if active else PALETTE["text_secondary"],
            )

    def apply_code_font(self):
        family = "Consolas" if self.code_mode.get() else "Segoe UI"
        self.box.configure(font=ctk.CTkFont(family=family, size=13))

    def update_stats(self):
        raw = self.box.get("1.0", "end-1c")
        chars = len(raw)
        words = len(raw.split()) if raw.strip() else 0
        if self.mode_btn.get() == MODE_AI_LABEL:
            self.stats_pill.configure(text=f"{chars} chars · {words} words")
        else:
            cps = max(1, int(round(self.speed.get())))
            eta = format_duration(chars / cps)
            self.stats_pill.configure(text=f"{chars} chars · {eta}")

    def paste_from_clipboard(self):
        try:
            clip = self.clipboard_get()
        except Exception:
            self.set_status("Clipboard is empty or has no text.")
            return
        self.box.delete("1.0", "end")
        self.box.insert("1.0", clip)
        self.update_stats()

    def clear_text(self):
        self.box.delete("1.0", "end")
        self.update_stats()

    def toggle_api_key_visibility(self):
        self.show_api_key = not self.show_api_key
        self.api_key.configure(show="" if self.show_api_key else "*")
        self.key_toggle_btn.configure(text="Hide" if self.show_api_key else "Show")

    def toggle_topmost(self):
        self.is_topmost = not self.is_topmost
        self.attributes("-topmost", self.is_topmost)
        self.pin_btn.configure(
            text="Pinned" if self.is_topmost else "Pin",
            fg_color=PALETTE["accent_soft"] if self.is_topmost else PALETTE["bg_pill"],
            text_color=PALETTE["accent_text"] if self.is_topmost else PALETTE["text_secondary"],
        )

    def toggle_mini_mode(self):
        self.is_mini = not self.is_mini
        if self.is_mini:
            self.normal_geometry = self.geometry()
            self.mode_wrap.pack_forget()
            self.body.pack_forget()
            self.subtitle_lbl.pack_forget()
            self.foot_hint_row.pack_forget()
            self.minsize(380, 185)
            self.geometry("420x205")
            self.mini_btn.configure(
                text="Full",
                fg_color=PALETTE["accent_soft"],
                text_color=PALETTE["accent_text"],
            )
        else:
            self.subtitle_lbl.pack(anchor="w")
            self.mode_wrap.pack(fill="x", padx=18, pady=(0, 4), after=self.header_wrap)
            self.foot_hint_row.pack(fill="x", pady=(6, 0))
            self.body.pack(fill="both", expand=True, padx=8, pady=0)
            self.minsize(540, 560)
            self.geometry(self.normal_geometry)
            self.mini_btn.configure(
                text="Mini",
                fg_color=PALETTE["bg_pill"],
                text_color=PALETTE["text_primary"],
            )

    def open_logs(self):
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_window.lift()
            self.log_window.refresh()
            return
        self.log_window = LogViewerWindow(self, self.is_dark())

    # ----- Events -----
    def on_theme(self, value):
        ctk.set_appearance_mode(value)
        self.after(20, lambda: apply_windows_titlebar(self, value == "Dark"))
        if self.log_window is not None and self.log_window.winfo_exists():
            self.after(20, lambda: apply_windows_titlebar(self.log_window, value == "Dark"))

    def on_mode_change(self, value):
        if value == MODE_AI_LABEL:
            self.text_title.configure(text="AI PROBLEM / PROMPT")
            self.ai_card.pack(fill="x", padx=10, pady=5, before=self.options_card)
            if not self.is_busy:
                self.start_btn.configure(text="✨  Generate & Type")
        else:
            self.text_title.configure(text="TEXT TO TYPE")
            self.ai_card.pack_forget()
            if not self.is_busy:
                self.start_btn.configure(text="▶  Start Typing")
        self.update_stats()

    def apply_backend_visibility(self):
        if self.backend_key == "ollama":
            self.key_label.grid_remove()
            self.api_key.grid_remove()
            self.key_toggle_btn.grid_remove()
            self.ai_badge.configure(text="Local Runtime")
        else:
            self.key_label.grid()
            self.api_key.grid()
            self.key_toggle_btn.grid()
            self.api_key.configure(
                placeholder_text=f"Paste {BACKEND_NAMES[self.backend_key]} API key (kept in OS keychain)"
            )
            has_key = bool(self.api_key.get().strip())
            self.ai_badge.configure(
                text=f"{BACKEND_NAMES[self.backend_key]} · Key Loaded"
                if has_key
                else f"{BACKEND_NAMES[self.backend_key]} · Cloud API"
            )

    def on_backend_change(self, choice):
        self.models[self.backend_key] = self.model.get().strip()
        if self.backend_key in self.keys:
            self.keys[self.backend_key] = self.api_key.get().strip()
        self.remember_key()
        self.backend_key = BACKEND_KEYS[choice]
        self.model.configure(values=MODEL_PRESETS[self.backend_key])
        self.model.set(self.models[self.backend_key])
        self.api_key.delete(0, "end")
        if self.keys.get(self.backend_key):
            self.api_key.insert(0, self.keys[self.backend_key])
        self.apply_backend_visibility()

    def on_stop_clicked(self):
        stop_event.set()
        if self.is_busy:
            self.set_status("Stopping...")

    def remember_key(self):
        p = self.backend_key
        if p in ENV_VARS:
            key = self.api_key.get().strip()
            if key != os.environ.get(ENV_VARS[p]):
                save_key(p, key)

    def on_close(self):
        self.remember_key()
        self.models[self.backend_key] = self.model.get().strip()
        self.save_settings()
        stop_event.set()
        self.destroy()

    def save_settings(self):
        save_config(
            {
                "appearance": self.theme_btn.get(),
                "mode": self.mode_btn.get(),
                "backend": BACKEND_KEY_TO_CFG[self.backend_key],
                "model_ollama": self.models["ollama"],
                "model_gemini": self.models["gemini"],
                "model_openai": self.models["openai"],
                "model_claude": self.models["claude"],
                "delay": int(round(self.delay.get())),
                "speed": int(round(self.speed.get())),
                "jitter": int(round(self.jitter.get())),
                "code_mode": bool(self.code_mode.get()),
                "topmost": self.is_topmost,
            }
        )

    # ----- Thread-safe status & progress -----
    def poll_queue(self):
        """Runs on the main thread; applies UI changes requested by the worker thread."""
        try:
            while True:
                job = self.ui_queue.get_nowait()
                try:
                    job()
                except Exception:
                    log("UI update failed:\n" + traceback.format_exc())
        except queue.Empty:
            pass
        self.after(50, self.poll_queue)

    def set_status(self, msg: str):
        low = msg.lower()
        if low.startswith(("error", "can't", "network", "gemini ", "openai ")):
            color = PALETTE["err"]
            dot = PALETTE["err"]
        elif low.startswith(("paste", "enter", "stopped", "cancelled", "stopping")):
            color = PALETTE["warn"]
            dot = PALETTE["warn"]
        elif low.startswith("done"):
            color = PALETTE["ok"]
            dot = PALETTE["ok"]
        elif low.startswith(("starting", "asking", "typing", "paused")):
            color = PALETTE["text_primary"]
            dot = PALETTE["ok"] if low.startswith("typing") else PALETTE["accent"]
        else:
            color = PALETTE["text_secondary"]
            dot = PALETTE["idle_dot"]
        self.ui_queue.put(
            lambda: (
                self.status.configure(text=msg, text_color=color),
                self.status_dot.configure(text_color=dot),
            )
        )

    def set_progress(self, fraction: float | None, label: str = ""):
        def apply():
            if fraction is None:
                if self.progress.cget("mode") != "indeterminate":
                    self.progress.configure(mode="indeterminate", progress_color=PALETTE["accent"])
                    self.progress.start()
            else:
                if self.progress.cget("mode") == "indeterminate":
                    self.progress.stop()
                    self.progress.configure(mode="determinate")
                self.progress.configure(progress_color=PALETTE["ok"] if fraction >= 1.0 else PALETTE["accent"])
                self.progress.set(max(0.0, min(1.0, fraction)))
            self.progress_pct_lbl.configure(text=label)

        self.ui_queue.put(apply)

    def set_start_label(self, text: str):
        self.ui_queue.put(lambda: self.start_btn.configure(text=text))

    def set_busy(self, busy: bool):
        def apply():
            self.is_busy = busy
            for b in self.ai_buttons:
                b.configure(state="disabled" if busy else "normal")
            self.start_btn.configure(state="disabled" if busy else "normal")
            self.stop_btn.configure(
                fg_color=PALETTE["danger"] if busy else PALETTE["danger_soft"],
                text_color="#FFFFFF" if busy else PALETTE["danger_text"],
            )
            if not busy:
                self.progress.stop()
                self.progress.configure(mode="determinate", progress_color=PALETTE["accent"])
                default_cta = "✨  Generate & Type" if self.mode_btn.get() == MODE_AI_LABEL else "▶  Start Typing"
                self.start_btn.configure(text=default_cta)

        self.ui_queue.put(apply)

    # ----- AI assist (result goes into the editor for review) -----
    def ai_assist(self, action):
        text = self.box.get("1.0", "end-1c")
        if self.is_busy:
            return
        if not text.strip():
            self.set_status("Enter some text or a prompt first.")
            return
        code = bool(self.code_mode.get()) and action == "✦ Draft"
        prompt = text if code else f"{AI_ACTIONS[action]} Reply with only the result.\n\n{text}"
        def done(ok):
            if ok:
                self.previous_text = text
                if code:
                    self.replace_text("".join(strip_fences(iter([self.box.get("1.0", "end-1c")]))).rstrip())
                self.mode_btn.set(MODE_TYPE_LABEL)
                self.on_mode_change(MODE_TYPE_LABEL)
            else:
                self.replace_text(text)

        self.stream_into(self.box, prompt, done, code)

    def stream_into(self, box, prompt, done, code=False):
        """Stream a reply into a textbox. Stop / Esc cancels."""
        provider = self.backend_key
        model = self.model.get().strip()
        key = self.api_key.get().strip() if provider != "ollama" else ""
        if provider != "ollama" and not key:
            self.set_status(f"Paste your {BACKEND_NAMES[provider]} API key in Generate mode first.")
            return
        stop_event.clear()
        self.set_busy(True)
        self.set_status(f"Asking {BACKEND_NAMES[provider]}...")
        self.set_progress(None, "Writing...")
        box.delete("1.0", "end")

        def append(chunk):
            if box.winfo_exists():
                box.insert("end", chunk)
                box.see("end")

        def work():
            ok = False
            try:
                system = CODE_SYSTEM_PROMPT if code else ""
                stream = (stream_from_ollama(prompt, model, code) if provider == "ollama"
                          else stream_ai(provider, prompt, model, key, system, stop_event))
                got = False
                for chunk in stream:
                    if stop_event.is_set():
                        break
                    got = got or bool(chunk.strip())
                    self.ui_queue.put(lambda c=chunk: append(c))
                if stop_event.is_set():
                    self.set_status("Cancelled.")
                elif not got:
                    self.set_status("Error: the model returned no text.")
                else:
                    ok = True
                    if key and key != os.environ.get(ENV_VARS[provider]):
                        save_key(provider, key)
                    self.set_status("Done! Review the text before inserting or typing it.")
            except Exception as e:
                log("AI error:\n" + traceback.format_exc())
                self.set_status(f"Error: {e}  (see View Log)")
            finally:
                self.ui_queue.put(lambda: done(ok))
                self.set_progress(0.0, "")
                self.set_busy(False)

        threading.Thread(target=work, daemon=True).start()

    def type_now(self, text, hwnd):
        """Type hotkey results into the window the text came from."""
        stop_event.clear()
        pause_event.clear()
        self.set_busy(True)
        cps, jitter = int(self.speed.get()), self.jitter.get() / 100

        def work():
            try:
                Typer(cps, jitter, target=hwnd, on_lost=self.focus_lost).feed(text)
                self.set_status("Stopped by user." if stop_event.is_set() else "Done! All text typed.")
            finally:
                self.set_busy(False)

        threading.Thread(target=work, daemon=True).start()

    def focus_lost(self):
        self.set_status("Paused: window changed. Click back into it, then press F8.")

    def replace_text(self, text):
        self.box.delete("1.0", "end")
        self.box.insert("1.0", text)
        self.update_stats()

    def undo_ai(self):
        if self.previous_text is not None and not self.is_busy:
            self.replace_text(self.previous_text)
            self.previous_text = None

    # ----- Run typing job -----
    def start(self):
        if self.is_busy:
            return
        content = self.box.get("1.0", "end-1c")
        if not content.strip():
            self.set_status("Enter some text or a prompt first.")
            return
        self.models[self.backend_key] = self.model.get().strip()
        self.save_settings()
        stop_event.clear()
        pause_event.clear()
        self.set_busy(True)
        self.set_progress(0.0, "")
        mode = "ai" if self.mode_btn.get() == MODE_AI_LABEL else "type"
        backend_cfg = BACKEND_KEY_TO_CFG[self.backend_key]
        log(f"Start pressed: mode={mode}, backend={backend_cfg}, code_mode={bool(self.code_mode.get())}")
        args = (
            content,
            mode,
            self.model.get().strip(),
            int(round(self.delay.get())),
            int(round(self.speed.get())),
            self.jitter.get() / 100,
            bool(self.code_mode.get()),
            backend_cfg,
            self.api_key.get().strip(),
        )
        threading.Thread(target=self.run, args=args, daemon=True).start()

    def run(self, content, mode, model, delay, cps, jitter, code_mode, backend, api_key):
        provider = BACKEND_KEYS.get(backend, "ollama")
        cloud = provider != "ollama"
        try:
            reply = None
            if mode == "ai" and cloud:
                name = BACKEND_NAMES[provider]
                if not api_key:
                    self.set_status(f"Paste your {name} API key first.")
                    self.set_progress(0.0, "")
                    return
                self.set_status(f"Asking {name} ({model})...")
                self.set_start_label(f"Asking {name}...")
                self.set_progress(None, "Thinking...")
                system = CODE_SYSTEM_PROMPT if code_mode else ""
                reply = "".join(stream_ai(provider, content, model, api_key, system, stop_event))
                if reply and api_key != os.environ.get(ENV_VARS[provider]):
                    save_key(provider, api_key)
                if stop_event.is_set():
                    raise KeyboardInterrupt

            for i in range(delay, 0, -1):
                if stop_event.is_set():
                    raise KeyboardInterrupt
                self.set_status(f"Starting in {i}s — click into your target window.")
                self.set_start_label(f"⏳  Starting in {i}s...")
                self.set_progress((delay - i + 1) / max(delay, 1), f"{i}s")
                time.sleep(1)

            hwnd, title = active_window()
            if title.startswith("AI Autotyper"):
                self.set_status("Error: click into your target window before the countdown ends.")
                return
            self.set_status(f"Typing into {title[:40] or 'the focused window'} (F8 pause, Esc stop)")
            self.set_start_label("⌨  Typing...")
            log(f"Typing started ({len(content)} chars in prompt)")

            # Compute exact character total when known for determinate progress
            known_text = None
            if mode == "type":
                known_text = content
            elif reply is not None:
                known_text = "".join(strip_fences(iter([reply]))) if code_mode else reply

            total_chars = len(known_text) if known_text is not None else None
            last_ui = [0.0]

            def on_char(count):
                now = time.monotonic()
                if now - last_ui[0] < 0.06 and (total_chars is None or count < total_chars):
                    return
                last_ui[0] = now
                if total_chars and total_chars > 0:
                    pct = min(100, int(round((count / total_chars) * 100)))
                    self.set_progress(count / total_chars, f"{pct}% ({count}/{total_chars})")
                else:
                    self.set_progress(None, f"{count} chars")

            typer = Typer(cps, jitter, code_mode, on_char=on_char, target=hwnd, on_lost=self.focus_lost)
            if known_text is not None:
                typer.feed(known_text)
            else:
                self.set_progress(None, "Streaming...")
                stream = stream_from_ollama(content, model, code_mode)
                if code_mode:
                    stream = strip_fences(stream)
                for chunk in stream:
                    if not typer.feed(chunk):
                        break
            typer.finish()

            stopped = stop_event.is_set()
            log("Stopped by user" if stopped else "Finished typing")
            if stopped:
                self.set_status("Stopped by user.")
            else:
                self.set_status("Done! All text typed.")
                self.set_progress(1.0, "100%")
        except requests.exceptions.ConnectionError:
            self.set_status(
                "Network error - check your internet connection."
                if cloud
                else "Can't reach Ollama. Is it installed and running?"
            )
            self.set_progress(0.0, "")
        except KeyboardInterrupt:
            self.set_status("Cancelled.")
            self.set_progress(0.0, "")
        except Exception as e:
            log("Error in run():\n" + traceback.format_exc())
            self.set_status(f"Error: {e}  (see View Log)")
            self.set_progress(0.0, "")
        finally:
            self.set_busy(False)


def on_press(key):
    if key == keyboard.Key.f8:
        if pause_event.is_set():
            pause_event.clear()
        else:
            pause_event.set()
    if key == keyboard.Key.esc and not injecting.is_set():
        stop_event.set()


if __name__ == "__main__":
    threading.excepthook = lambda a: log(
        "Uncaught thread error:\n" + "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback))
    )
    log("--- AI Autotyper started ---")
    keyboard.Listener(on_press=on_press, daemon=True).start()
    App().mainloop()