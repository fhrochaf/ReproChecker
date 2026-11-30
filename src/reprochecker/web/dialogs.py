"""Native dialogs opened by the local server on behalf of the page.

Browsers cannot hand a page the path of a local directory, but the UI server
runs on the same machine, so it can open the operating system's directory
picker itself. The dialog runs in a separate Python process (Tk must own its
main thread) and the chosen path is returned to the page.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

_PICKER = r"""
import sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True); root.update()
start = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
path = filedialog.askdirectory(parent=root, initialdir=start, title=sys.argv[2], mustexist=False)
root.destroy()
sys.stdout.write(path or "")
"""

_lock = threading.Lock()


class DialogUnavailable(RuntimeError):
    pass


def pick_directory(start: str | None = None, title: str = "Choose a directory") -> str | None:
    """Open the native directory picker; returns the chosen path, or None if cancelled."""
    if not _lock.acquire(blocking=False):
        raise DialogUnavailable("A directory dialog is already open.")
    try:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-c", _PICKER, start or "", title], capture_output=True,
                              env=env, timeout=600)
        if proc.returncode != 0:
            raise DialogUnavailable("The directory dialog could not be opened on this system.")
        path = proc.stdout.decode("utf-8").strip()
        return os.path.normpath(path) if path else None
    except subprocess.TimeoutExpired:
        return None
    finally:
        _lock.release()
