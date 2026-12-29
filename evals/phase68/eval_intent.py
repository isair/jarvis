"""Phase 68.3 evaluation: resolver against the real LM Studio model."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from jarvis.config import load_settings
from jarvis.llm.factory import get_llm_backend
from jarvis.tools.registry import available_builtin_tools
from jarvis.reply.intent_resolver import resolve_intent
from jarvis.reply.intent import validate_intent

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(__file__).with_name("intent_dataset.json")


def main():
    cfg = load_settings()
    backend = get_llm_backend(cfg)
    tools = available_builtin_tools(cfg)
    tool_schemas = {name: {"description": t.description, "inputSchema": t.inputSchema}
                    for name, t in tools.items()}

    cases = json.loads(DATASET.read_text())
    rows = []
    n = len(cases)
    valid_tool = 0
    correct_tool = 0
    correct_args = 0
    invalid_tool = 0
    latency_sum = 0.0
    tokens_sum = 0

    for case in cases:
        query = case["query"]
        recent = []
        # For context cases, seed a prior RAM result.
        if case["category"] == "context" and query.startswith("Und"):
            recent = [
                {"role": "user", "content": "Wie viel RAM habe ich?"},
                {"role": "assistant", "content": "RAM: 50,0% belegt (7,8 von 15,6 GB frei)."},
            ]
        started = time.monotonic()
        intent = resolve_intent(
            cfg=cfg, query=query, recent_messages=recent,
            tool_schemas=tool_schemas, llm_backend=backend,
            llm_model=cfg.llm_chat_model, timeout_sec=20.0,
            confidence_threshold=0.55,
        )
        elapsed = time.monotonic() - started
        latency_sum += elapsed

        tool_name = intent.tool if intent else None
        args = intent.args if intent else {}
        expected_tool = case["expected_tool"]

        is_valid = tool_name is None or tool_name in tool_schemas
        if tool_name is not None:
            if is_valid:
                valid_tool += 1
            else:
                invalid_tool += 1

        tool_ok = (tool_name == expected_tool)
        if tool_ok:
            correct_tool += 1

        args_ok = False
        if expected_tool is None:
            args_ok = (tool_name is None)
        elif tool_ok and case.get("expected_args") is not None:
            exp = case["expected_args"]
            args_ok = all(args.get(k) == v for k, v in exp.items())
            if args_ok:
                correct_args += 1
        elif tool_ok and case.get("expected_args") is None:
            args_ok = True
            correct_args += 1

        rows.append({
            "category": case["category"],
            "query": query,
            "expected_tool": expected_tool,
            "actual_tool": tool_name,
            "args": args,
            "valid_tool": is_valid,
            "tool_ok": tool_ok,
            "args_ok": args_ok,
            "confidence": intent.confidence if intent else 0.0,
            "kind": intent.kind if intent else None,
            "latency_s": round(elapsed, 2),
        })
        print(f"[{case['category']}] {query!r}")
        print(f"  expected={expected_tool} actual={tool_name} valid={is_valid} "
              f"tool_ok={tool_ok} args_ok={args_ok} conf={intent.confidence if intent else 0:.2f} "
              f"latency={elapsed:.2f}s")

    print("\n=== SUMMARY ===")
    print(f"cases: {n}")
    print(f"valid tool names: {valid_tool}/{n} (invalid: {invalid_tool})")
    print(f"correct tool: {correct_tool}/{n} ({100*correct_tool/n:.1f}%)")
    print(f"correct args: {correct_args}/{n} ({100*correct_args/n:.1f}%)")
    print(f"avg latency: {latency_sum/n:.2f}s")

    out = ROOT / "reports" / "phase68" / "eval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": {
        "cases": n, "valid_tool": valid_tool, "invalid_tool": invalid_tool,
        "correct_tool": correct_tool, "correct_args": correct_args,
        "avg_latency_s": round(latency_sum / n, 2),
    }, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
