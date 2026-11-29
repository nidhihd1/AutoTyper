"""AI Autotyper - v0.1 prototype.

Two modes:
  1. Type my text  : types exactly what you paste in the box.
  2. Generate (AI) : sends your prompt to Ollama (local), Gemini or OpenAI
                     (API key) and types the reply.

Press ESC at any time to stop typing.
"""
import json
import os
import random
import threading
import time

import customtkinter as ctk
import requests
from pynput import keyboard
from pynput.keyboard import Controller, Key

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"  # editable in the UI; check AI Studio for current names
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_DEFAULT_MODEL = "gpt-6.2-sol"  # editable in the UI; check OpenAI's models page for current IDs
BACKENDS = ["Ollama (local)", "Gemini (API key)", "OpenAI (API key)"]
BACKEND_KEYS = dict(zip(BACKENDS, ["ollama", "gemini", "openai"]))
API_BACKENDS = {"gemini": "Gemini", "openai": "OpenAI"}   # backends that need an API key
KEY_ENV_VARS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}

kb = Controller()
stop_event = threading.Event()
injecting = threading.Event()  # set while WE send Esc, so it doesn't trigger Stop


# ---------- AI backend (swap this function to support other providers) ----------
CODE_SYSTEM_PROMPT = (
    "You are an expert programmer. The user gives you a programming problem. "
    "Reply with ONLY the complete, correct, runnable solution code. "
    "No explanations, no markdown, no code fences. Use Python unless the user "
    "names another language. Before answering, mentally run the problem's sample "
    "inputs and make sure the output matches exactly; handle edge cases and read "
    "input exactly as the problem specifies. "
    "Formatting rules, because a keyboard simulator will type your answer into an "
    "editor: indent with exactly 4 spaces (never tabs), keep every statement on a "
    "single line (no multi-line brackets, no line continuations), no docstrings or "
    "triple-quoted strings, and keep comments to a minimum."
)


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


def generate_with_gemini(prompt, model, api_key, code_mode=False):
    """Ask Gemini and return the full reply text (typing starts once it arrives)."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if code_mode:
        body["system_instruction"] = {"parts": [{"text": CODE_SYSTEM_PROMPT}]}
        body["generationConfig"] = {"temperature": 0.2}
    r = requests.post(f"{GEMINI_URL}/{model}:generateContent", json=body,
                      headers={"x-goog-api-key": api_key}, timeout=120)
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text
        hints = {400: "Check your API key.", 403: "Key not allowed for this model.",
                 404: "Model name not found - check it in Google AI Studio.",
                 429: "Rate limit/quota reached - wait a bit."}
        raise RuntimeError(f"Gemini {r.status_code}: {msg[:150]} {hints.get(r.status_code, '')}")
    data = r.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        raise RuntimeError("Gemini returned no text (the prompt may have been blocked).")
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def generate_with_openai(prompt, model, api_key, code_mode=False):
    """Ask OpenAI (Chat Completions) and return the full reply text.

    No temperature is sent: newer reasoning models reject custom values.
    """
    messages = []
    if code_mode:
        messages.append({"role": "system", "content": CODE_SYSTEM_PROMPT})
    messages.append({"role": "user", "content": prompt})
    r = requests.post(OPENAI_URL, json={"model": model, "messages": messages},
                      headers={"Authorization": f"Bearer {api_key}"}, timeout=180)
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text
        hints = {401: "Check your API key.", 403: "Key not allowed for this model.",
                 404: "Model not found - check the name on OpenAI's models page.",
                 429: "Rate limit reached or no credits left - check your OpenAI billing."}
        raise RuntimeError(f"OpenAI {r.status_code}: {msg[:150]} {hints.get(r.status_code, '')}")
    try:
        text = r.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError):
        text = None
    if not text:
        raise RuntimeError("OpenAI returned no text (the prompt may have been blocked).")
    return text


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

    def __init__(self, cps, jitter, code_mode=False):
        self.base = 1.0 / max(cps, 1)
        self.jitter = jitter
        self.code_mode = code_mode
        self.indent = ""
        self.at_line_start = True

    def _type(self, ch):
        kb.type(ch)  # handles newlines, tabs and unicode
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
                continue
            self.at_line_start = False
            self._type(ch)
        return True

    def finish(self):
        if self.code_mode and not stop_event.is_set():
            self._end_line()


# ---------- UI ----------
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".ai_autotyper.json")
OK_COLOR = "#2fa572"
ERR_COLOR = "#e5534b"
WARN_COLOR = "#d99a2b"
MUTED = ("gray35", "gray70")
MODE_LABELS = ["Type my text", "Generate with AI"]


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


class App(ctk.CTk):
    def __init__(self):
        self.cfg = load_config()
        ctk.set_appearance_mode(self.cfg.get("appearance", "Dark"))
        ctk.set_default_color_theme("blue")
        super().__init__()
        self.title("AI Autotyper")
        self.geometry("580x800")
        self.minsize(520, 600)
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.models = {
            "ollama": self.cfg.get("model_ollama", DEFAULT_MODEL),
            "gemini": self.cfg.get("model_gemini", GEMINI_DEFAULT_MODEL),
            "openai": self.cfg.get("model_openai", OPENAI_DEFAULT_MODEL),
        }
        # API keys live in memory only (prefilled from env vars), never saved to disk
        self.keys = {k: os.environ.get(v, "") for k, v in KEY_ENV_VARS.items()}
        self.backend_key = BACKEND_KEYS.get(self.cfg.get("backend"), "ollama")

        self.build_header()
        self.build_footer()      # packed before the body so it stays pinned to the bottom
        self.build_body()
        self.mode_btn.set(self.cfg.get("mode", MODE_LABELS[0]))
        self.on_mode_change(self.mode_btn.get())
        self.apply_backend_visibility()

    # ----- layout -----
    def build_header(self):
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=20, pady=(16, 0))
        ctk.CTkLabel(head, text="AI Autotyper", font=ctk.CTkFont(size=26, weight="bold")).pack(side="left")
        self.theme_btn = ctk.CTkSegmentedButton(head, values=["Dark", "Light"], width=120,
                                                command=self.on_theme)
        self.theme_btn.set(self.cfg.get("appearance", "Dark"))
        self.theme_btn.pack(side="right")
        ctk.CTkLabel(self, text="Types text, or AI-generated code, into any window.",
                     text_color=MUTED, anchor="w").pack(fill="x", padx=22, pady=(0, 10))
        self.mode_btn = ctk.CTkSegmentedButton(self, values=MODE_LABELS, height=36,
                                               command=self.on_mode_change)
        self.mode_btn.pack(fill="x", padx=20, pady=(0, 6))

    def build_footer(self):
        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.pack(side="bottom", fill="x", padx=20, pady=(6, 16))
        self.progress = ctk.CTkProgressBar(foot, height=6)
        row = ctk.CTkFrame(foot, fg_color="transparent")
        row.pack(fill="x")
        self.progress_anchor = row
        row.grid_columnconfigure(0, weight=3)
        row.grid_columnconfigure(1, weight=1)
        self.start_btn = ctk.CTkButton(row, text="Start typing", height=44,
                                       font=ctk.CTkFont(size=15, weight="bold"), command=self.start)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row, text="Stop (Esc)", height=44, fg_color="#c0392b", hover_color="#962d22",
                      command=stop_event.set).grid(row=0, column=1, sticky="ew")
        self.status = ctk.CTkLabel(foot, text="Ready. After pressing Start, click into the target window.",
                                   text_color=MUTED, wraplength=500, justify="left", anchor="w")
        self.status.pack(fill="x", pady=(10, 0))

    def card(self, title):
        frame = ctk.CTkFrame(self.body, corner_radius=12)
        frame.pack(fill="x", padx=8, pady=6)
        label = ctk.CTkLabel(frame, text=title, anchor="w", font=ctk.CTkFont(size=13, weight="bold"))
        label.pack(fill="x", padx=14, pady=(10, 6))
        return frame, label

    def add_slider(self, parent, fmt, lo, hi, value):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=4)
        row.grid_columnconfigure(1, weight=1)
        label = ctk.CTkLabel(row, text=fmt.format(value), anchor="w", width=160)
        label.grid(row=0, column=0, sticky="w")
        slider = ctk.CTkSlider(row, from_=lo, to=hi, number_of_steps=hi - lo,
                               command=lambda v: label.configure(text=fmt.format(int(round(v)))))
        slider.set(value)
        slider.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        return slider

    def build_body(self):
        self.body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=8, pady=(0, 0))

        # text / prompt
        self.text_card, self.text_title = self.card("Text to type")
        self.box = ctk.CTkTextbox(self.text_card, height=110, wrap="word", corner_radius=8)
        self.box.pack(fill="x", padx=14, pady=(0, 12))

        # AI settings (only shown in AI mode)
        self.ai_card, _ = self.card("AI settings")
        grid = ctk.CTkFrame(self.ai_card, fg_color="transparent")
        grid.pack(fill="x", padx=14, pady=(0, 12))
        grid.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(grid, text="Backend", anchor="w").grid(row=0, column=0, sticky="w", pady=4)
        self.backend = ctk.CTkOptionMenu(grid, values=BACKENDS, command=self.on_backend_change)
        self.backend.set(next(l for l, k in BACKEND_KEYS.items() if k == self.backend_key))
        self.backend.grid(row=0, column=1, sticky="ew", padx=(12, 0), pady=4)
        self.key_label = ctk.CTkLabel(grid, text="API key", anchor="w")
        self.key_label.grid(row=1, column=0, sticky="w", pady=4)
        self.api_key = ctk.CTkEntry(grid, show="*")
        self.api_key.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=4)
        self.load_key_field()
        ctk.CTkLabel(grid, text="Model", anchor="w").grid(row=2, column=0, sticky="w", pady=4)
        self.model = ctk.CTkEntry(grid)
        self.model.insert(0, self.models[self.backend_key])
        self.model.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=4)

        # typing options
        self.options_card, _ = self.card("Typing options")
        self.delay = self.add_slider(self.options_card, "Start delay: {} s", 1, 30, self.cfg.get("delay", 5))
        self.speed = self.add_slider(self.options_card, "Speed: {} chars/sec", 2, 40,
                                     self.cfg.get("speed", 10))
        self.jitter = self.add_slider(self.options_card, "Randomness: {} %", 0, 80, self.cfg.get("jitter", 40))
        self.code_mode = ctk.CTkSwitch(self.options_card, text="Code mode (fixes auto-indent in code editors)")
        if self.cfg.get("code_mode", False):
            self.code_mode.select()
        self.code_mode.pack(anchor="w", padx=14, pady=(8, 14))

    # ----- events -----
    def on_theme(self, value):
        ctk.set_appearance_mode(value)

    def on_mode_change(self, value):
        if value == MODE_LABELS[1]:
            self.text_title.configure(text="Problem / prompt for the AI")
            self.ai_card.pack(fill="x", padx=8, pady=6, before=self.options_card)
        else:
            self.text_title.configure(text="Text to type")
            self.ai_card.pack_forget()

    def load_key_field(self):
        """Show the in-memory key for the current backend in the key box."""
        name = API_BACKENDS.get(self.backend_key, "")
        self.api_key.delete(0, "end")
        self.api_key.insert(0, self.keys.get(self.backend_key, ""))
        self.api_key.configure(placeholder_text=f"Paste {name} API key (never saved)")

    def apply_backend_visibility(self):
        if self.backend_key in API_BACKENDS:
            self.key_label.grid()
            self.api_key.grid()
        else:
            self.key_label.grid_remove()
            self.api_key.grid_remove()

    def on_backend_change(self, choice):
        self.models[self.backend_key] = self.model.get().strip()
        if self.backend_key in API_BACKENDS:
            self.keys[self.backend_key] = self.api_key.get().strip()
        self.backend_key = BACKEND_KEYS[choice]
        self.model.delete(0, "end")
        self.model.insert(0, self.models[self.backend_key])
        self.load_key_field()
        self.apply_backend_visibility()

    def on_close(self):
        self.models[self.backend_key] = self.model.get().strip()
        self.save_settings()
        stop_event.set()
        self.destroy()

    def save_settings(self):
        save_config({
            "appearance": self.theme_btn.get(), "mode": self.mode_btn.get(),
            "backend": self.backend.get(),
            "model_ollama": self.models["ollama"], "model_gemini": self.models["gemini"],
            "model_openai": self.models["openai"],
            "delay": int(round(self.delay.get())), "speed": int(round(self.speed.get())),
            "jitter": int(round(self.jitter.get())), "code_mode": bool(self.code_mode.get()),
        })

    # ----- status helpers -----
    def set_status(self, msg):
        low = msg.lower()
        if low.startswith(("error", "can't", "network", "gemini ", "openai ")):
            color = ERR_COLOR
        elif low.startswith(("paste", "enter")):
            color = WARN_COLOR
        elif low.startswith("done"):
            color = OK_COLOR
        else:
            color = MUTED
        self.after(0, lambda: self.status.configure(text=msg, text_color=color))

    def set_busy(self, busy):
        def apply():
            self.start_btn.configure(state="disabled" if busy else "normal")
            if busy:
                self.progress.configure(mode="indeterminate")
                self.progress.pack(fill="x", pady=(0, 10), before=self.progress_anchor)
                self.progress.start()
            else:
                self.progress.stop()
                self.progress.pack_forget()
        self.after(0, apply)

    # ----- run -----
    def start(self):
        content = self.box.get("1.0", "end-1c").strip()
        if not content:
            self.set_status("Enter some text or a prompt first.")
            return
        self.models[self.backend_key] = self.model.get().strip()
        self.save_settings()
        stop_event.clear()
        self.set_busy(True)
        mode = "ai" if self.mode_btn.get() == MODE_LABELS[1] else "type"
        args = (content, mode, self.model.get().strip(), int(round(self.delay.get())),
                int(round(self.speed.get())), self.jitter.get() / 100, bool(self.code_mode.get()),
                self.backend.get(), self.api_key.get().strip())
        threading.Thread(target=self.run, args=args, daemon=True).start()

    def run(self, content, mode, model, delay, cps, jitter, code_mode, backend, api_key):
        bkey = BACKEND_KEYS[backend]
        name = API_BACKENDS.get(bkey)   # None for Ollama
        try:
            reply = None
            if mode == "ai" and name:
                if not api_key:
                    self.set_status(f"Paste your {name} API key first.")
                    return
                self.set_status(f"Asking {name}...")
                generate = generate_with_gemini if bkey == "gemini" else generate_with_openai
                reply = generate(content, model, api_key, code_mode)
                if stop_event.is_set():
                    raise KeyboardInterrupt
            for i in range(delay, 0, -1):
                if stop_event.is_set():
                    raise KeyboardInterrupt
                self.set_status(f"Starting in {i}s... click where you want the text typed.")
                time.sleep(1)

            self.set_status("Typing... (Esc to stop)")
            typer = Typer(cps, jitter, code_mode)
            if mode == "type":
                typer.feed(content)
            elif reply is not None:
                stream = iter([reply])
                if code_mode:
                    stream = strip_fences(stream)
                for chunk in stream:
                    if not typer.feed(chunk):
                        break
            else:
                stream = stream_from_ollama(content, model, code_mode)
                if code_mode:
                    stream = strip_fences(stream)
                for chunk in stream:
                    if not typer.feed(chunk):
                        break
            typer.finish()
            self.set_status("Stopped." if stop_event.is_set() else "Done.")
        except requests.exceptions.ConnectionError:
            self.set_status("Network error - check your internet connection." if name
                            else "Can't reach Ollama. Is it installed and running?")
        except KeyboardInterrupt:
            self.set_status("Cancelled.")
        except Exception as e:
            self.set_status(f"Error: {e}")
        finally:
            self.set_busy(False)


def on_press(key):
    if key == keyboard.Key.esc and not injecting.is_set():
        stop_event.set()


if __name__ == "__main__":
    keyboard.Listener(on_press=on_press, daemon=True).start()
    App().mainloop()
