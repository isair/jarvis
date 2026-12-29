#!/usr/bin/env python3
"""Diagnose native KGlobalAccel availability in the current session."""
import os, shutil, sys

print("XDG_SESSION_TYPE:", os.environ.get("XDG_SESSION_TYPE"))
print("XDG_CURRENT_DESKTOP:", os.environ.get("XDG_CURRENT_DESKTOP"))
print("WAYLAND_DISPLAY:", os.environ.get("WAYLAND_DISPLAY"))
print("DBUS_SESSION_BUS_ADDRESS:", os.environ.get("DBUS_SESSION_BUS_ADDRESS"))
print("XDG_RUNTIME_DIR:", os.environ.get("XDG_RUNTIME_DIR"))
print("helper:", os.environ.get("JARVIS_KGLOBALACCEL_HELPER") or shutil.which("jarvis_kglobalaccel_helper") or "not found")
print("KF6GlobalAccel cmake:", shutil.which("cmake") is not None and os.path.exists("/usr/lib/cmake/KF6GlobalAccel") or os.path.exists("/usr/lib/x86_64-linux-gnu/cmake/KF6GlobalAccel"))
print("kglobalacceld:", shutil.which("kglobalacceld") or "not in PATH (system service)")
