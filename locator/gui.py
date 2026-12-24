"""A small window around the command line: open, paste or drop a screenshot.

    grass-locator-gui            (pip install ".[gui]" adds pasting from the clipboard)

Dropping files onto the window needs the optional tkinterdnd2 package.
"""
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from . import textures

BLOCKS = ("auto", "ground", "stone", "netherrack")
PICTURES = [("Screenshots", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")]


def versions():
    """"auto" and the supported versions installed here, newest first."""
    try:
        folder = textures.minecraft_dir() / "versions"
        found = [p.name for p in folder.glob("*") if (p / f"{p.name}.jar").exists()]
    except (OSError, KeyError):
        found = []
    supported = [v for v in found if textures.version_key(v) >= (1, 13)]
    return ("auto", *sorted(supported, key=textures.version_key, reverse=True))


def command(path, version="auto", blocks="auto", radius="100000", y=("", "")):
    """The command line run for a picture."""
    # the packaged program has no "python -m": it runs itself with --cli
    run = ["--cli"] if getattr(sys, "frozen", False) else ["-u", "-m", "locator.cli"]
    args = [sys.executable, *run, str(path)]
    if version != "auto":
        args += ["--version", version]
    if blocks != "auto":
        args += ["--blocks", blocks]
    if str(radius).strip():
        args += ["--radius", str(int(radius))]
    low, high = (str(v).strip() for v in y)
    if low or high:
        # one height alone means exactly that height
        args += ["--y", str(int(low or high)), str(int(high or low))]
    return args


class Window:
    def __init__(self, root):
        self.root, self.lines, self.process = root, queue.Queue(), None
        root.title("grass-locator")
        root.geometry("900x460")
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open screenshot...", command=self.open).pack(side="left")
        ttk.Button(bar, text="Paste (Ctrl+V)", command=self.paste).pack(side="left", padx=6)
        self.stop = ttk.Button(bar, text="Stop", command=self.cancel, state="disabled")
        self.stop.pack(side="left")
        self.version = self.option(bar, "Version", versions())
        self.blocks = self.option(bar, "Ground", BLOCKS)
        self.radius = tk.StringVar(value="100000")
        ttk.Entry(bar, textvariable=self.radius, width=9).pack(side="right")
        ttk.Label(bar, text="Radius").pack(side="right", padx=(8, 4))
        self.y_high, self.y_low = tk.StringVar(), tk.StringVar()
        ttk.Entry(bar, textvariable=self.y_high, width=4).pack(side="right")
        ttk.Label(bar, text="to").pack(side="right", padx=2)
        ttk.Entry(bar, textvariable=self.y_low, width=4).pack(side="right")
        ttk.Label(bar, text="Y").pack(side="right", padx=(8, 4))
        self.text = tk.Text(root, wrap="word", font=("Consolas", 10), state="disabled")
        self.text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        root.bind("<Control-v>", lambda _: self.paste())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.write("Open, paste or drop a screenshot with some ground close to the camera.\n")
        self.enable_drop()
        self.pump()

    def option(self, bar, label, values):
        value = tk.StringVar(value=values[0])
        ttk.Combobox(bar, textvariable=value, values=values, width=10).pack(side="right")
        ttk.Label(bar, text=label).pack(side="right", padx=(8, 4))
        return value

    def enable_drop(self):
        if not hasattr(self.text, "drop_target_register"):
            return
        self.text.drop_target_register("DND_Files")
        self.text.dnd_bind("<<Drop>>",
                           lambda event: self.run(self.root.tk.splitlist(event.data)[0]))

    def write(self, message, clear=False):
        self.text.configure(state="normal")
        if clear:
            self.text.delete("1.0", "end")
        self.text.insert("end", message)
        self.text.see("end")
        self.text.configure(state="disabled")

    def open(self):
        path = filedialog.askopenfilename(filetypes=PICTURES)
        if path:
            self.run(path)

    def paste(self):
        try:
            from PIL import ImageGrab
        except ImportError:
            self.write('Pasting needs Pillow: pip install "grass-locator[gui]"\n')
            return
        content = ImageGrab.grabclipboard()
        if isinstance(content, list) and content:  # a copied file
            self.run(content[0])
        elif content is not None:
            path = Path(tempfile.gettempdir()) / "grass-locator-clipboard.png"
            content.save(path)
            self.run(path)
        else:
            self.write("There is no picture in the clipboard.\n")

    def run(self, path):
        self.cancel()
        try:
            args = command(path, self.version.get(), self.blocks.get(), self.radius.get(),
                           (self.y_low.get(), self.y_high.get()))
        except ValueError:
            self.write("Radius and Y must be whole numbers.\n")
            return
        self.write(f"{path}\n", clear=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = self.process = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            creationflags=flags, cwd=Path(__file__).resolve().parent.parent)
        self.stop.configure(state="normal")

        def follow():
            for line in process.stdout:
                self.lines.put((process, line))
            process.wait()
            self.lines.put((process, None))

        threading.Thread(target=follow, daemon=True).start()

    def pump(self):
        while not self.lines.empty():
            process, line = self.lines.get()
            if process is not self.process:
                continue  # output of a run that was replaced
            if line is None:
                self.process = None
                self.stop.configure(state="disabled")
            else:
                self.write(line)
        self.root.after(100, self.pump)

    def cancel(self):
        if self.process:
            self.process.kill()
            self.process = None
            self.stop.configure(state="disabled")
            self.write("stopped\n")

    def close(self):
        self.cancel()
        self.root.destroy()


def main():
    if sys.argv[1:2] == ["--cli"]:
        from .cli import main as cli
        sys.stdout.reconfigure(line_buffering=True)
        return cli(sys.argv[2:])
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    except ImportError:
        root = tk.Tk()
    Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()
