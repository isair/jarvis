"""Run only on a disposable runner with an isolated copy of the package."""

from launch import first_launch
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

windows = sys.platform == "win32"
suffix = ".exe" if windows else ""
ollama = str(Path.cwd() / "runtime" / ("ollama.exe" if windows else "bin/ollama"))
root = Path.cwd()
bundle = root / "installed" / "Jarvis"
home = root / "testhome"
home.mkdir()
endpoint = "127.0.0.1:11580"
env = dict(
    os.environ,
    HOME=str(home),
    USERPROFILE=str(home),
    APPDATA=str(home / "Roaming"),
    LOCALAPPDATA=str(home / "Local"),
    XDG_CONFIG_HOME=str(home / ".config"),
    XDG_DATA_HOME=str(home / ".local" / "share"),
    XDG_CACHE_HOME=str(home / ".cache"),
    JARVIS_CONFIG_PATH=str(home / "config.json"),
    JARVIS_DAEMON_LOCK=str(home / "daemon.lock"),
    HF_HUB_OFFLINE="1",
    OLLAMA_NO_CLOUD="1",
    OLLAMA_HOST=endpoint,
    OLLAMA_MODELS=str(home / "models"),
    OLLAMA_MAX_LOADED_MODELS="1",
    OLLAMA_NUM_PARALLEL="1",
    PYTHONUTF8="1",
)
for key in ("PLAYWRIGHT_BROWSERS_PATH", "PYTHONPATH", "QT_QPA_PLATFORM"):
    env.pop(key, None)


def configure(model):
    config = dict(
        browser_enabled=True,
        web_search_enabled=True,
        dictation_enabled=False,
        tts_enabled=False,
        location_enabled=False,
        ollama_base_url="http://" + endpoint,
        llm_base_url="http://" + endpoint,
        ollama_chat_model=model,
        llm_chat_model=model,
        fast_model=model,
        voice_debug=True,
        mcps={},
        llm_provider="ollama",
        db_path=str(home / (model.split(":")[-1] + ".db")),
    )
    (home / "config.json").write_text(json.dumps(config), encoding="utf-8")


def run(name, *args, log=None, timeout=540):
    print("🧪", name, *args, flush=True)
    try:
        subprocess.run(
            [bundle / (name + suffix), *args], env=env, cwd=home, check=True, timeout=timeout
        )
    finally:
        if log and (home / log).exists():
            print((home / log).read_text(encoding="utf-8")[-12000:], flush=True)
    if log:
        result = (home / log).read_text(encoding="utf-8")
        assert {"wizard": "Setup visible", "actions": "PASS finish", "flow": "EXIT []"}[
            name
        ] in result
        (home / log).unlink()
    print("✅", name, flush=True)


def flow(model):
    configure(model)
    print("📥", model, flush=True)
    with (home / "pull.log").open("wb") as output:
        result = subprocess.run(
            [ollama, "pull", model],
            env=env,
            cwd=home,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    if result.returncode:
        raise RuntimeError((home / "pull.log").read_bytes()[-500:].decode(errors="replace"))
    request = urllib.request.Request(
        "http://" + endpoint + "/api/generate",
        data=json.dumps(dict(model=model, prompt="", keep_alive="10m")).encode(),
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        assert json.load(response)["done"]
    run("flow", log="flow-results.log", timeout=960)
    subprocess.run([ollama, "stop", model], env=env, check=True)


configure("validation-missing-model")
run("Jarvis", "--smoke-test", timeout=150)
for name in ("wizard", "actions", "flow"):
    assert not (bundle / (name + suffix)).exists()
    shutil.copy2(root / "probes" / (name + suffix), bundle)
failures = []


def check(label, fn):
    try:
        fn()
    except Exception as exc:
        if label in {"wizard", "installed first launch"}:
            for report in home.rglob("jarvis_desktop_crash.log"):
                print(report.read_text(encoding="utf-8", errors="replace")[-1500:])
        failures.append(label)
        print("❌", label, repr(exc), flush=True)


check("installed first launch", lambda: first_launch(bundle, home, env))
check("wizard", lambda: run("wizard", log="wizard.log", timeout=90))
check("actions", lambda: run("actions", log="results.log"))
if "actions" not in failures and "--browser-only" not in sys.argv:
    env["PATH"] = str(root / "runtime" / ("." if windows else "bin")) + os.pathsep + env["PATH"]
    with (home / "ollama.log").open("wb") as log:
        server = subprocess.Popen([ollama, "serve"], env=env, cwd=home, stdout=log, stderr=log)
        try:
            for attempt in range(60):
                try:
                    with urllib.request.urlopen(
                        "http://" + endpoint + "/api/version", timeout=1
                    ) as response:
                        print("🖥️", json.load(response), flush=True)
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Ollama")
            selected = os.environ.get("VALIDATION_MODEL")
            models = ("gemma4:e2b", "gemma4:e4b")
            if selected:
                assert f"gemma4:{selected}" in models
                models = (f"gemma4:{selected}",)
            for model in models:
                check(model, lambda: flow(model))
        finally:
            server.terminate()
            server.wait(timeout=20)
            if failures:
                print((home / "ollama.log").read_text(errors="replace")[-1000:])
if failures:
    sys.exit("❌ Failed " + str(failures))
