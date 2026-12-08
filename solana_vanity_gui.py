"""Solana Vanity Address Generator - GPU (CUDA) accelerated, with a CPU fallback."""
import collections
import logging
import math
import os
import queue
import sys
import threading
import time
from tkinter import filedialog

import customtkinter as ctk

import vanity_engine as engine
from vanity_engine import Pattern

logging.basicConfig(
    filename=os.path.join(engine.app_dir(), "solana_vanity_gui.log"),
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

PURPLE, PURPLE_HOVER = "#8B3DFF", "#7430DB"
GREEN = "#14F195"
RED, RED_HOVER = "#E5484D", "#C93B40"
MUTED = "#8B93A1"
CARD = "#1B1E26"
TILE = "#232733"
BG = "#12141A"
MAX_SHOWN = 500          # results kept in the on-screen list (all of them are kept for saving)
GPU_LOAD = {"Balanced": 60.0, "Maximum": 150.0}   # milliseconds per kernel launch


def fmt_count(n):
    if n >= 1e18:
        return f"{n:.2e}"
    for unit, div in (("Q", 1e15), ("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n:.0f}"


def fmt_time(seconds):
    if not math.isfinite(seconds):
        return "never"
    if seconds < 1:
        return "<1s"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    if s < 86400:
        return f"{s // 3600}h {s % 3600 // 60}m"
    if s < 86400 * 365:
        return f"{s // 86400}d {s % 86400 // 3600}h"
    years = seconds / (86400 * 365)
    return f"{years:,.0f} years" if years < 1e6 else "millions of years"


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("Solana Vanity Address Generator")
        # fit the window to the screen (sizes are in DPI-scaled units)
        scale = self._get_window_scaling()
        height = int(min(860, self.winfo_screenheight() / scale - 90))
        self.geometry(f"780x{height}+{max(0, int((self.winfo_screenwidth() - 780 * scale) / 2))}+10")
        self.minsize(700, min(660, height))
        self.after(250, self._set_icon)   # customtkinter replaces the icon shortly after start-up

        self.gpu_name = engine.detect_gpu()
        self.gpu = None                   # GpuSearcher, created on first use
        self.worker = None
        self.stop_event = threading.Event()
        self.events = queue.Queue()
        self.state_name = "idle"          # idle | starting | running | stopping
        self.results = []                 # (address, private key)
        self.last_speed = None
        self._reset_counters()

        self._build()
        self._on_device_change()
        self._refresh_hint()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ layout

    def _set_icon(self):
        try:
            self.iconbitmap(os.path.join(engine.resource_dir(), "solicon.ico"))
        except Exception as exc:
            logging.error("Failed to set window icon: %s", exc)

    def _card(self, title):
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=12)
        card.pack(fill="x", padx=18, pady=(0, 10))
        ctk.CTkLabel(card, text=title.upper(), text_color=MUTED,
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=16, pady=(8, 0))
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=16, pady=(0, 12))
        return body

    def _build(self):
        mono = ctk.CTkFont(family="Consolas", size=13)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(12, 10))
        ctk.CTkLabel(head, text="Solana Vanity Address Generator",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")
        badge = f"CUDA  ·  {self.gpu_name}" if self.gpu_name else "No CUDA GPU found  ·  CPU mode"
        ctk.CTkLabel(head, text=badge, text_color=GREEN if self.gpu_name else MUTED,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(side="right")

        # --- pattern
        body = self._card("Pattern")
        body.columnconfigure((0, 1), weight=1, uniform="p")
        ctk.CTkLabel(body, text="Starts with").grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(body, text="Ends with").grid(row=0, column=1, sticky="w", padx=(12, 0))
        self.prefix_entry = ctk.CTkEntry(body, placeholder_text="e.g. Moon", font=mono, height=36)
        self.prefix_entry.grid(row=1, column=0, sticky="ew")
        self.suffix_entry = ctk.CTkEntry(body, placeholder_text="e.g. pump", font=mono, height=36)
        self.suffix_entry.grid(row=1, column=1, sticky="ew", padx=(12, 0))
        for entry in (self.prefix_entry, self.suffix_entry):
            entry.bind("<KeyRelease>", lambda _e: self._refresh_hint())
            entry.bind("<Return>", lambda _e: self.start())
        self.case_switch = ctk.CTkSwitch(body, text="Case sensitive", progress_color=PURPLE,
                                         command=self._refresh_hint)
        self.case_switch.select()
        self.case_switch.grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.hint_label = ctk.CTkLabel(body, text="", text_color=MUTED, anchor="w", justify="left")
        self.hint_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        # --- engine
        body = self._card("Engine")
        body.columnconfigure(1, weight=1)
        ctk.CTkLabel(body, text="Device").grid(row=0, column=0, sticky="w", pady=4)
        devices = ([f"GPU  ·  {self.gpu_name}"] if self.gpu_name else []) + ["CPU"]
        self.device_menu = ctk.CTkOptionMenu(body, values=devices, fg_color=TILE, button_color=PURPLE,
                                             button_hover_color=PURPLE_HOVER,
                                             command=lambda _v: self._on_device_change())
        self.device_menu.grid(row=0, column=1, sticky="ew", padx=(16, 0), pady=4)

        self.tune_label = ctk.CTkLabel(body, text="GPU load")
        self.tune_label.grid(row=1, column=0, sticky="w", pady=4)
        self.load_buttons = ctk.CTkSegmentedButton(body, values=list(GPU_LOAD), selected_color=PURPLE,
                                                   selected_hover_color=PURPLE_HOVER)
        self.load_buttons.set("Balanced")
        self.threads_row = ctk.CTkFrame(body, fg_color="transparent")
        cores = os.cpu_count() or 1
        self.threads_value = ctk.CTkLabel(self.threads_row, text=str(cores), width=30)
        self.threads_value.pack(side="right")
        self.threads_slider = ctk.CTkSlider(self.threads_row, from_=1, to=max(2, cores),
                                            number_of_steps=max(1, cores - 1), progress_color=PURPLE,
                                            button_color=PURPLE, button_hover_color=PURPLE_HOVER,
                                            command=lambda v: self.threads_value.configure(text=str(int(round(v)))))
        self.threads_slider.set(cores)
        self.threads_slider.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(body, text="Addresses to find").grid(row=2, column=0, sticky="w", pady=4)
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.grid(row=2, column=1, sticky="ew", padx=(16, 0), pady=4)
        self.count_entry = ctk.CTkEntry(row, width=90, height=32)
        self.count_entry.insert(0, "1")
        self.count_entry.pack(side="left")
        self.continuous_switch = ctk.CTkSwitch(row, text="Keep going until stopped", progress_color=PURPLE,
                                               command=self._on_continuous)
        self.continuous_switch.pack(side="left", padx=(16, 0))

        # --- stats
        body = self._card("Progress")
        body.columnconfigure((0, 1, 2), weight=1, uniform="s")
        self.tiles = {}
        for i, (key, caption) in enumerate((("speed", "Speed"), ("checked", "Keys checked"),
                                            ("difficulty", "Difficulty"), ("eta", "Average time per match"),
                                            ("elapsed", "Elapsed"), ("chance", "Chance of a match so far"))):
            tile = ctk.CTkFrame(body, fg_color=TILE, corner_radius=10)
            tile.grid(row=i // 3, column=i % 3, sticky="ew", padx=(0 if i % 3 == 0 else 8, 0), pady=(0, 8))
            ctk.CTkLabel(tile, text=caption, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(
                anchor="w", padx=12, pady=(8, 0))
            value = ctk.CTkLabel(tile, text="–", font=ctk.CTkFont(size=18, weight="bold"))
            value.pack(anchor="w", padx=12, pady=(0, 8))
            self.tiles[key] = value
        self.progress = ctk.CTkProgressBar(body, progress_color=GREEN, height=8)
        self.progress.set(0)
        self.progress.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(2, 0))

        # --- controls (packed at the bottom so the results list takes the remaining height)
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.pack(side="bottom", fill="x", padx=18, pady=(0, 12))
        self.start_button = ctk.CTkButton(controls, text="Start", width=150, height=40, fg_color=PURPLE,
                                          hover_color=PURPLE_HOVER, font=ctk.CTkFont(size=15, weight="bold"),
                                          command=self.toggle)
        self.start_button.pack(side="left")
        self.status_label = ctk.CTkLabel(controls, text="Ready", text_color=MUTED, anchor="w")
        self.status_label.pack(side="left", padx=14, fill="x", expand=True)

        # --- results
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=12)
        card.pack(fill="both", expand=True, padx=18, pady=(0, 10))
        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(8, 4))
        self.results_title = ctk.CTkLabel(top, text="RESULTS (0)", text_color=MUTED,
                                          font=ctk.CTkFont(size=11, weight="bold"))
        self.results_title.pack(side="left")
        small = dict(height=28, width=96, fg_color=TILE, hover_color="#2E3342", font=ctk.CTkFont(size=12))
        ctk.CTkButton(top, text="Clear", command=self.clear_results, **small).pack(side="right")
        ctk.CTkButton(top, text="Save…", command=self.save_results, **small).pack(side="right", padx=6)
        ctk.CTkButton(top, text="Copy key", command=lambda: self._copy_last(1), **small).pack(side="right")
        ctk.CTkButton(top, text="Copy address", command=lambda: self._copy_last(0), **small).pack(
            side="right", padx=6)
        self.results_box = ctk.CTkTextbox(card, font=mono, fg_color=BG, wrap="word", height=90)
        self.results_box.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.results_box.configure(state="disabled")

    # ------------------------------------------------------------------ small UI handlers

    def _use_gpu(self):
        return self.device_menu.get().startswith("GPU")

    def _on_device_change(self):
        if self._use_gpu():
            self.threads_row.grid_remove()
            self.tune_label.configure(text="GPU load")
            self.load_buttons.grid(row=1, column=1, sticky="ew", padx=(16, 0), pady=4)
        else:
            self.load_buttons.grid_remove()
            self.tune_label.configure(text="CPU threads")
            self.threads_row.grid(row=1, column=1, sticky="ew", padx=(16, 0), pady=4)
        self.last_speed = None
        self._refresh_hint()

    def _on_continuous(self):
        self.count_entry.configure(state="disabled" if self.continuous_switch.get() else "normal")

    def _pattern(self):
        return Pattern(self.prefix_entry.get().strip(), self.suffix_entry.get().strip(),
                       bool(self.case_switch.get()))

    def _refresh_hint(self):
        """Live validation + difficulty estimate under the pattern fields."""
        if not self.prefix_entry.get().strip() and not self.suffix_entry.get().strip():
            self.hint_label.configure(text="Letters and digits except 0, O, I and l.", text_color=MUTED)
            return
        try:
            chance = self._pattern().probability()
        except ValueError as exc:
            self.hint_label.configure(text=str(exc), text_color=RED)
            return
        if chance <= 0:
            self.hint_label.configure(text="No Solana address can match this pattern.", text_color=RED)
            return
        text = f"About 1 in {fmt_count(1 / chance)} keys match"
        if self.last_speed:
            text += f"  ·  about {fmt_time(1 / (chance * self.last_speed))} per match on this device"
        self.hint_label.configure(text=text, text_color=MUTED)

    def _set_status(self, text, color=MUTED):
        self.status_label.configure(text=text, text_color=color)

    def _copy_last(self, index):
        if self.results:
            self.clipboard_clear()
            self.clipboard_append(self.results[-1][index])
            self._set_status("Copied the latest " + ("private key" if index else "address"))

    def save_results(self):
        if not self.results:
            self._set_status("Nothing to save yet")
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".txt", initialfile="solana_vanity_keys.txt",
                                            filetypes=[("Text file", "*.txt")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                for address, secret in self.results:
                    fh.write(f"Public Address: {address}\nPrivate Key: {secret}\n\n")
            self._set_status(f"Saved {len(self.results)} key(s). Keep that file private.")
        except OSError as exc:
            self._set_status(f"Could not save: {exc}", RED)

    def clear_results(self):
        self.results = []
        self.results_box.configure(state="normal")
        self.results_box.delete("1.0", "end")
        self.results_box.configure(state="disabled")
        self.results_title.configure(text="RESULTS (0)")

    def _add_result(self, address, secret):
        self.results.append((address, secret))
        box = self.results_box
        box.configure(state="normal")
        box.insert("end", f"Public Address: {address}\nPrivate Key: {secret}\n\n")
        extra = len(self.results) - MAX_SHOWN
        if extra > 0 and extra % 50 == 0:     # trim in chunks; every entry is 3 lines
            box.delete("1.0", f"{50 * 3 + 1}.0")
        box.see("end")
        box.configure(state="disabled")
        self.results_title.configure(text=f"RESULTS ({len(self.results)})")

    # ------------------------------------------------------------------ run control

    def _reset_counters(self):
        self.total_keys = 0
        self.keys_since_match = 0
        self.started_at = None
        self.samples = collections.deque()    # (time, total_keys) for the rolling speed
        self.chance = 0.0
        self.found_this_run = 0

    def toggle(self):
        if self.state_name == "idle":
            self.start()
        elif self.state_name in ("starting", "running"):
            self.stop()

    def start(self):
        if self.state_name != "idle":
            return
        try:
            pattern = self._pattern()
            chance = pattern.probability()
            if chance <= 0:
                raise ValueError("No Solana address can match this pattern.")
            limit = None
            if not self.continuous_switch.get():
                limit = int(self.count_entry.get().strip() or "0")
                if limit < 1:
                    raise ValueError("Addresses to find must be at least 1")
        except ValueError as exc:
            message = str(exc)
            if "invalid literal" in message:
                message = "Addresses to find must be a whole number"
            self._set_status(message, RED)
            return

        self._reset_counters()
        self.chance = chance
        self.stop_event = threading.Event()
        self.events = queue.Queue()
        self.state_name = "starting"
        self.start_button.configure(text="Stop", fg_color=RED, hover_color=RED_HOVER)
        self.tiles["difficulty"].configure(text=f"1 in {fmt_count(1 / chance)}")
        for key in ("speed", "checked", "eta", "elapsed", "chance"):
            self.tiles[key].configure(text="–")
        self.progress.set(0)
        self._set_status("Starting…")
        args = (pattern, self._use_gpu(), GPU_LOAD[self.load_buttons.get()],
                int(round(self.threads_slider.get())), limit, self.stop_event, self.events)
        self.worker = threading.Thread(target=self._work, args=args, daemon=True)
        self.worker.start()
        self.after(100, self._tick)

    def stop(self):
        if self.state_name in ("starting", "running"):
            self.state_name = "stopping"
            self.stop_event.set()
            self.start_button.configure(state="disabled")
            self._set_status("Stopping…")

    def _work(self, pattern, use_gpu, target_ms, threads, limit, stop, events):
        """Background thread: runs the search and reports through the event queue."""
        found = 0

        def on_match(keypair):
            nonlocal found
            found += 1
            while events.qsize() > 2000 and not stop.is_set():   # don't flood the UI on trivial patterns
                time.sleep(0.01)
            events.put(("match", str(keypair.pubkey()), str(keypair)))
            if limit and found >= limit:
                stop.set()
                return False
            return True

        try:
            if use_gpu:
                if self.gpu is None:
                    gpu = engine.GpuSearcher(status=lambda msg: events.put(("status", msg)))
                    events.put(("status", "Verifying GPU results…"))
                    gpu.selftest(512)
                    self.gpu = gpu
                events.put(("running",))
                self.gpu.search(pattern, stop, on_match, lambda keys, _s: events.put(("progress", keys)),
                                target_ms=target_ms)
            else:
                events.put(("running",))
                engine.cpu_search(pattern, stop, on_match, lambda keys, _s: events.put(("progress", keys)),
                                  threads=threads)
            events.put(("done", None))
        except Exception as exc:
            logging.error("Search failed", exc_info=True)
            if use_gpu and self.gpu is not None:      # start from a clean GPU context next time
                self.gpu.close()
                self.gpu = None
            events.put(("done", str(exc)))

    def _tick(self):
        """UI thread: drain worker events and refresh the numbers."""
        finished = error = None
        for _ in range(400):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "status":
                if self.state_name == "starting":
                    self._set_status(event[1])
            elif kind == "running":
                self.started_at = time.perf_counter()
                self.samples.append((self.started_at, 0))
                if self.state_name == "starting":
                    self.state_name = "running"
                    self._set_status("Searching…", GREEN)
            elif kind == "progress":
                self.total_keys += event[1]
                self.keys_since_match += event[1]
            elif kind == "match":
                self._add_result(event[1], event[2])
                self.found_this_run += 1
                self.keys_since_match = 0
            elif kind == "done":
                finished, error = True, event[1]

        if self.started_at is not None:
            now = time.perf_counter()
            self.samples.append((now, self.total_keys))
            while len(self.samples) > 2 and now - self.samples[0][0] > 4.0:
                self.samples.popleft()
            t0, k0 = self.samples[0]
            speed = (self.total_keys - k0) / (now - t0) if now > t0 else 0.0
            if speed > 0:
                self.last_speed = speed
                self.tiles["speed"].configure(text=f"{fmt_count(speed)} keys/s")
                self.tiles["eta"].configure(text=fmt_time(1 / (self.chance * speed)))
            self.tiles["checked"].configure(text=fmt_count(self.total_keys))
            self.tiles["elapsed"].configure(text=fmt_time(now - self.started_at))
            luck = 1 - math.exp(-self.keys_since_match * self.chance)
            self.tiles["chance"].configure(text=f"{luck * 100:.1f}%")
            self.progress.set(luck)

        if finished:
            self.state_name = "idle"
            self.start_button.configure(text="Start", fg_color=PURPLE, hover_color=PURPLE_HOVER, state="normal")
            if error:
                self._set_status(f"Error: {error}", RED)
            elif self.found_this_run:
                self.progress.set(1)
                self._set_status(f"Done - found {self.found_this_run} address(es)", GREEN)
            else:
                self._set_status("Stopped")
            self._refresh_hint()
        else:
            self.after(100, self._tick)

    def _on_close(self):
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2.0)
        self.destroy()


def selftest():
    """`--selftest`: check the GPU engine without the UI and write a report next to the log file."""
    report = os.path.join(engine.app_dir(), "selftest.txt")
    try:
        gpu = engine.GpuSearcher()
        checked = gpu.selftest(2048, Pattern("a", "Z", False))
        stats = {"keys": 0, "secs": 0.0}
        stop = threading.Event()

        def progress(keys, secs):
            stats["keys"] += keys
            stats["secs"] += secs
            if stats["secs"] > 3:
                stop.set()

        gpu.search(Pattern("zzzzzzzzzz"), stop, lambda _k: None, progress)
        text = f"OK {gpu.name}: {checked} keys verified, {stats['keys'] / stats['secs'] / 1e6:.1f} M keys/s"
    except Exception as exc:
        logging.error("Self-test failed", exc_info=True)
        text = f"FAILED: {exc}"
    with open(report, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return 0 if text.startswith("OK") else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    try:
        ctk.set_appearance_mode("dark")
        App().mainloop()
    except Exception:
        logging.error("Unexpected error", exc_info=True)
        raise
