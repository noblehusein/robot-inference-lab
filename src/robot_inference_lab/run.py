import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .policy import OpenAIPolicy, ScriptedPolicy
from .sim import Tabletop


def main():
    parser = argparse.ArgumentParser(description="Observe → infer → validate → act → verify")
    parser.add_argument("--policy", choices=["scripted", "openai"], default="scripted")
    parser.add_argument("--model", help="Explicit model ID supporting Responses function calling")
    parser.add_argument("--object", choices=["red", "blue"], default="red")
    parser.add_argument("--target", choices=["left", "right"], default="left")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.policy == "openai" and not args.model:
        parser.error("--model is required for OpenAI inference")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    output = args.output or Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    instruction = f"Put the {args.object} block in the {args.target} target. Leave the other block alone."
    policy = ScriptedPolicy(args.object, args.target) if args.policy == "scripted" else OpenAIPolicy(args.model)
    sim = Tabletop(args.seed)
    feedback, failure, latencies = None, None, []
    started = time.perf_counter()
    try:
        sim.render(output / "before.png")
        with (output / "trace.jsonl").open("w") as trace:
            for step in range(args.max_steps):
                observation = sim.observe()
                action = None
                t = time.perf_counter()
                try:
                    action = policy.decide(instruction, observation, feedback)
                    latency = time.perf_counter()-t
                    latencies.append(latency)
                    feedback = sim.execute(action)
                except Exception as exc:
                    latency = time.perf_counter()-t
                    feedback = {"status": "error", "type": type(exc).__name__, "message": str(exc)}
                    failure = feedback
                trace.write(json.dumps({"step": step, "observation": observation, "action": action, "decision_seconds": latency, "result": feedback, "usage": getattr(policy, "usage", None)})+"\n")
                trace.flush()
                if failure or feedback["status"] == "done":
                    break
        sim.render(output / "after.png")
        success = not failure and sim.success(args.object, args.target)
        summary = {"instruction": instruction, "policy": args.policy, "model": args.model, "seed": args.seed, "success": bool(success), "failure": failure, "decision_seconds": latencies, "wall_seconds": time.perf_counter()-started, "final_state": sim.observe(), "limitations": ["ground-truth observations", "kinematic IK motion", "simplified suction grasp", "no learned motor policy"]}
        (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps({"success": bool(success), "output": str(output.resolve()), "policy": args.policy}, indent=2))
    finally:
        sim.close()
    raise SystemExit(0 if success else 1)
