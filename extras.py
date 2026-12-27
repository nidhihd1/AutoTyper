"""Global hotkey, snippets and target-window tracking."""
import ctypes
import json
import os
import re
import sys
import threading

import customtkinter as ctk
from pynput import keyboard
from pynput.keyboard import Controller, Key

SNIPPETS = os.path.join(os.path.expanduser("~"), ".ai_autotyper_snippets.json")
HOTKEY = "<ctrl>+<alt>+a"
WIN = sys.platform == "win32"


def active_window():
    """(handle, title) of the focused window. Windows only; (0, '') elsewhere."""
    if not WIN:
        return 0, ""
    u = ctypes.windll.user32
    h = u.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(200)
    u.GetWindowTextW(h, buf, 200)
    return h, buf.value


def ask(title, text):
    return ctk.CTkInputDialog(title=title, text=text).get_input()


class Extras:
    def load_snippets(self):
        try:
            with open(SNIPPETS, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def build_snippet_row(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(0, 12))
        self.snippets = self.load_snippets()
        self.snippet_box = ctk.CTkComboBox(row, values=list(self.snippets) or [""])
        self.snippet_box.set("")
        self.snippet_box.pack(side="left", fill="x", expand=True)
        for text, cmd in (("Use", self.use_snippet), ("Save", self.save_snippet), ("Delete", self.delete_snippet)):
            ctk.CTkButton(row, text=text, width=60, command=cmd).pack(side="left", padx=(6, 0))

    def _store_snippets(self):
        with open(SNIPPETS, "w", encoding="utf-8") as f:
            json.dump(self.snippets, f, indent=2)
        self.snippet_box.configure(values=list(self.snippets) or [""])

    def save_snippet(self):
        text = self.box.get("1.0", "end-1c")
        name = text.strip() and ask("Save snippet", "Snippet name:")
        if name:
            self.snippets[name] = text
            self._store_snippets()
            self.snippet_box.set(name)

    def delete_snippet(self):
        if self.snippets.pop(self.snippet_box.get(), None) is not None:
            self._store_snippets()
            self.snippet_box.set("")

    def use_snippet(self):
        text = self.snippets.get(self.snippet_box.get())
        if text is None or self.is_busy:
            return
        for name in dict.fromkeys(re.findall(r"\{([A-Za-z_]\w*)\}", text)):
            value = ask("Fill in", f"{name}:")
            if value is not None:
                text = text.replace("{" + name + "}", value)
        self.replace_text(text)

    # ----- Global hotkey: select text anywhere, press Ctrl+Alt+A -----
    def start_hotkey(self):
        self.popup = None
        keyboard.GlobalHotKeys({HOTKEY: lambda: self.ui_queue.put(self.grab_selection)}).start()

    def grab_selection(self):
        if self.is_busy or (self.popup and self.popup.winfo_exists()):
            return
        hwnd = active_window()[0]
        try:
            old = self.clipboard_get()
        except Exception:
            old = ""

        def copy():
            kb = Controller()
            for k in (Key.ctrl, Key.alt):
                kb.release(k)
            self.clipboard_clear()
            with kb.pressed(Key.cmd if sys.platform == "darwin" else Key.ctrl):
                kb.tap("c")
            self.after(300, read)

        def read():
            try:
                text = self.clipboard_get()
            except Exception:
                text = ""
            self.clipboard_clear()
            self.clipboard_append(old)
            if text.strip():
                self.open_popup(text, hwnd)
            else:
                self.set_status("Select some text first, then press Ctrl+Alt+A.")

        self.after(500, copy)  # give the user time to release the keys

    def open_popup(self, source, hwnd):
        p = self.popup = ctk.CTkToplevel(self)
        p.title("✦ Quick AI")
        p.geometry("460x320")
        p.attributes("-topmost", True)
        out = ctk.CTkTextbox(p, wrap="word")
        bar = ctk.CTkFrame(p, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=10)
        out.pack(fill="both", expand=True, padx=10)
        foot = ctk.CTkFrame(p, fg_color="transparent")
        foot.pack(fill="x", padx=10, pady=10)
        insert = ctk.CTkButton(foot, text="Insert", state="disabled")

        def run(action):
            if self.is_busy:
                return
            if action == "Translate":
                lang = ask("Translate", "Into which language?")
                if not lang:
                    return
                instruction = f"Translate the text below into {lang}."
            else:
                instruction = self.actions[action]
            out.delete("1.0", "end")
            insert.configure(state="disabled")

            def done(ok):
                if ok and out.winfo_exists():
                    insert.configure(state="normal")

            self.stream_into(out, f"{instruction} Reply with only the result.\n\n{source}", done)

        for name in ("Improve", "Fix grammar", "Translate"):
            ctk.CTkButton(bar, text=name, width=100, command=lambda n=name: run(n)).pack(side="left", padx=(0, 6))

        def do_insert():
            text = out.get("1.0", "end-1c")
            p.destroy()
            if WIN:
                ctypes.windll.user32.SetForegroundWindow(hwnd)
            self.after(400, lambda: self.type_now(text, hwnd))

        def cancel():
            self.on_stop_clicked()
            p.destroy()

        insert.configure(command=do_insert)
        insert.pack(side="right")
        ctk.CTkButton(foot, text="Cancel", command=cancel).pack(side="left")
        p.protocol("WM_DELETE_WINDOW", cancel)
