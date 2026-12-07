"""Quick live check: does qwen2.5:1.5b parse a valid planner step plan?
Uses the real Planner + OllamaClient (same path run_task uses). Run, then delete.
"""
import time
from omnipilot.llm import LLMConfig, OllamaClient
from omnipilot.agents.planner import Planner

INSTR = "Visit https://en.wikipedia.org/wiki/Apple_Inc. and note the main heading"

for model in ["qwen2.5:1.5b"]:
    cfg = LLMConfig(text_model=model)
    llm = OllamaClient(cfg)
    planner = Planner(llm)
    t0 = time.time()
    try:
        task = planner.plan(INSTR)
        dt = time.time() - t0
        ok = bool(task.steps) and all(s.surface != "unknown" for s in task.steps)
        print(f"[{model}] {dt:.1f}s -> {len(task.steps)} steps "
              f"{[s.surface for s in task.steps]} all-known={ok}")
        print(f"  plan_note: {task.plan_note[:100]}")
    except Exception as e:
        print(f"[{model}] FAILED after {time.time()-t0:.1f}s: {str(e)[:200]}")
