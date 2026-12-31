"""Close only the visible setup window belonging to the launched app."""

import ctypes
import subprocess
import sys
import time


def close_windows(pid):
    from ctypes import wintypes as w

    api = ctypes.windll.user32
    callback = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    found = []

    @callback
    def inspect(handle, _):
        owner = w.DWORD()
        hwnd = w.HWND(handle)
        api.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and api.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(256)
            api.GetWindowTextW(hwnd, title, 256)
            if "Jarvis Setup Wizard" in title.value:
                found.append(hwnd)
        return True

    api.EnumWindows(inspect, 0)
    if found:
        return api.PostMessageW(found[0], 0x0010, 0, 0)
    return False


def close_linux(pid):
    result = subprocess.run(
        [
            "xdotool",
            "search",
            "--onlyvisible",
            "--all",
            "--pid",
            str(pid),
            "--name",
            "Jarvis Setup Wizard",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        subprocess.run(
            ["xdotool", "keydown", "--window", result.stdout.splitlines()[0], "Escape"], check=True
        )
        return True
    return False


def first_launch(bundle, home, env):
    windows = sys.platform == "win32"
    close = close_windows if windows else close_linux
    app = subprocess.Popen([bundle / ("Jarvis.exe" if windows else "Jarvis")], cwd=home, env=env)
    try:
        for _ in range(160):
            if app.poll() is not None:
                raise RuntimeError("Exited before setup")
            if close(app.pid):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("No visible setup wizard")
        assert app.wait(timeout=25) == 0
        assert not (home / ".jarvis-chromium").exists()
        print("✅ Packaged desktop showed setup and exited on cancellation")
    finally:
        if app.poll() is None:
            app.terminate()
            app.wait(timeout=10)
