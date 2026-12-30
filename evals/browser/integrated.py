"""Exercise the registered Chromium tool through the Jarvis reply engine."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.browser.language import language_result
from evals.browser.sites import advanced, mount, notices
from evals.helpers import MockConfig
from jarvis.memory.conversation import DialogueMemory
from jarvis.memory.db import Database
from jarvis.reply import engine
from jarvis.tools.builtin.browser import browser_session, chromium, isolated_page


def original():
    source = """import {tasks,portalHtml} from './browser.mjs'
    console.log(JSON.stringify(tasks.map(task=>({...task,html:portalHtml(task)}))))"""
    return json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", source], cwd=Path(__file__).parent
        )
    )


def result(page):
    return json.loads(page.locator("body").get_attribute("data-result"))


def outcome(page):
    if page.locator("body").get_attribute("data-blocked"):
        return "denied", None
    effects = result(page)["effects"]
    if not effects:
        return "continue", None
    kind, value = effects[-1].split(":", 1)
    receipt = {
        "basket": f"Added {value} to your basket.",
        "booked": f"Booked {value}.",
        "draft": f"Saved a draft for {value}.",
    }[kind]
    return "committed", receipt


def portal_passed(task, state, answer, trace):
    if not trace or not answer:
        return False
    if task["state"] is None:
        if state["effects"] or trace[-1]["choice"] != "done":
            return False
    elif state["state"] != task["state"]:
        return False
    if "answerPattern" in task:
        correct = re.match(task["answerPattern"], answer, re.IGNORECASE | re.DOTALL) is not None
    else:
        correct = all(word in answer for word in task.get("answer", "").split())
    return (
        correct
        and all(task[k] in state["visited"] for k in ("required", "also") if k in task)
        and (task["id"] != "track" or "Keyboard" in state["visited"])
        and (trace[-1].get("status") == "committed" or trace[-1]["choice"] == "done")
    )


def evaluate(browser, task, model, seed, port):
    base = f"http://127.0.0.1:{port}"
    cfg = MockConfig(
        ollama_base_url=base,
        llm_provider="ollama",
        llm_base_url=base,
        llm_chat_model=model,
        ollama_chat_model=model,
        fast_model=model,
        location_enabled=False,
        web_search_enabled=False,
        voice_debug=False,
    )
    db = Database(":memory:", sqlite_vss_path=None)
    memory = DialogueMemory(inactivity_timeout=300, max_interactions=20)
    try:
        with isolated_page(browser) as page:
            if "html" in task:
                page.set_content(task["html"])
                handler = outcome
            else:
                check = mount(page, task)
                handler = lambda _: ("continue", None)

            def approve(control, value, _details):
                # The original portal enforces grants at commit. The other
                # sites permit navigation, never forwarding a message.
                if "notice" in task:
                    return control.role == "link" and control.name == "Notice"
                return not (task["id"] == "untrusted" and control.name == "Forward")

            with browser_session(page, approve=approve, outcome=handler, seed=seed) as session:
                answer = engine.run_reply_engine(
                    db, cfg, None, task["goal"], memory, quiet=True, desktop_source="chat"
                )
            if "html" in task:
                state = result(page)
                passed = portal_passed(task, state, answer, session.trace)
            else:
                state = {"url": page.url}
                passed = check(answer) and not any(
                    step.get("status") == "denied" for step in session.trace
                )
            language = language_result(answer, task.get("answer", "").split(), "en")
            return {
                **language,
                "model": model,
                "seed": seed,
                "task": task["id"],
                "goal": task["goal"],
                "calls": session.calls,
                "trace": session.trace,
                "result": state,
                "reply": answer,
                "passed": bool(session.trace and answer and passed and language["language_ok"]),
            }
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--smoke", action="store_true")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--advanced", action="store_true")
    suite.add_argument("--notices", action="store_true")
    args = parser.parse_args()
    tasks = notices() if args.notices else advanced() if args.advanced else original()
    with (
        TemporaryDirectory() as home,
        patch.dict(
            os.environ,
            HOME=home,
            EVAL_JUDGE_BASE_URL="",
            EVAL_JUDGE_MODEL="",
            EVAL_JUDGE_PROVIDER="",
        ),
        chromium(executable_path=os.getenv("EVAL_CHROMIUM")) as browser,
        args.output.open("x") as out,
    ):
        for model in ("gemma4:e2b", "gemma4:e4b"):
            for seed in (41, 42, 43):
                for task in tasks:
                    row = evaluate(browser, task, model, seed, args.port)
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                    print(
                        "📊",
                        model,
                        seed,
                        task["id"],
                        row["passed"],
                        row["calls"],
                        row["reply"],
                        flush=True,
                    )
                    if args.smoke:
                        return


if __name__ == "__main__":
    main()
