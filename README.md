# Robot Inference Lab

A simulated robotic manipulation pipeline with interchangeable decision policies, validated actions, and state-based task evaluation.

**Task:** “Put the red block in the left target. Leave the other block alone.”

```text
Instruction + observed state → policy → typed action → validation
              ↑                                  ↓
        observe again ← simulated arm executes skill
```

## Current milestone

A headless PyBullet KUKA arm, two colored blocks, two destination markers, and three skills: `pick`, `place`, `done`. The same environment supports a scripted oracle baseline and an OpenAI Responses tool-calling adapter. Every step records its observation, requested action, decision time, result, and available token usage. A separate geometric evaluator checks placement and preservation of the other block.

Observations come from simulator ground truth. Arm motion is kinematic inverse kinematics using joint resets, and grasping is a simplified suction attachment. There is no learned motor policy, camera-based perception, collision-free path planner, or physically validated gripper. Model outputs never directly specify joint commands. Runtime failures stop the episode; automatic recovery is a later experiment.

The scripted policy is not AI inference. Passing its tests verifies the execution pipeline, not LLM capability. A real model run requires an API key and an explicitly selected model; hosted inference runs remotely, not on your machine.

## Run locally

Python 3.11 and [uv](https://docs.astral.sh/uv/) are recommended. No GPU or display is required for the baseline.

```bash
uv sync --extra dev --locked
uv run robot-lab
uv run robot-lab --object blue --target right --seed 7
uv run pytest -q
```

Each run creates a timestamped directory under `runs/` with `before.png`, `after.png`, `trace.jsonl`, and `summary.json`. Exit status is zero only when the evaluator reports success.

For hosted LLM inference, set `OPENAI_API_KEY` in your shell locally (never commit it), then run:

```bash
uv run robot-lab --policy openai --model YOUR_MODEL_ID
```

Choose a model supporting Responses function calling. The adapter requests one strict-schema action per decision, then sends the fresh observation and previous execution result in the next request. Each request is stateless and `store=False`. The default episode limit is eight decisions. API calls can incur charges. Nothing loads `.env` files automatically.

## Source layout

- `src/robot_inference_lab/sim.py`: simulator, action validation, motion skills, and success checks.
- `src/robot_inference_lab/policy.py`: scripted baseline and hosted model adapter.
- `src/robot_inference_lab/run.py`: bounded execution loop, timing, traces, and artifacts.
- `tests/test_pipeline.py`: task completion and invalid-action checks.

## Collaborating

Use feature branches and pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md). The baseline tests run locally without credentials or model charges.

## References

- [PyBullet quickstart](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html)
- [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling)

