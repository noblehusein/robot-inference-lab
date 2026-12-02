# Contributing

Use Python 3.11 and `uv sync --extra dev --locked`. Run `uv run pytest -q` before submitting a change.

Create a branch for one small experiment, describe the question it answers, and open a pull request. Include the command, seed, policy/model configuration, observed result, and any changed simulator assumptions. Never include API keys or private employer code/data.

Keep the policy/environment boundary stable: a policy receives an instruction, observation, and prior result, and returns one action with `skill`, `object`, and `target`. Validate actions in the environment even when model output uses a strict schema. Evaluate success from state, not the model's claim of completion.

Model-backed tests must be opt-in. Default tests must work without credentials or external inference calls.
