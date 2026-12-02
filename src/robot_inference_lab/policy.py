"""Swap scripted and hosted inference behind one action interface."""
import json
import math

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "skill": {"type": "string", "enum": ["pick", "place", "done"]},
        "object": {"type": ["string", "null"], "enum": ["red", "blue", None]},
        "target": {"type": ["string", "null"], "enum": ["left", "right", None]},
    },
    "required": ["skill", "object", "target"], "additionalProperties": False,
}


class ScriptedPolicy:
    """Oracle baseline, explicitly NOT LLM inference."""
    def __init__(self, obj, target):
        self.obj, self.target = obj, target

    def decide(self, instruction, observation, feedback):
        if observation["held"]:
            return {"skill": "place", "object": None, "target": self.target}
        if math.dist(observation["objects"][self.obj], observation["targets"][self.target]) < 0.045:
            return {"skill": "done", "object": None, "target": None}
        return {"skill": "pick", "object": self.obj, "target": None}


class OpenAIPolicy:
    def __init__(self, model):
        from openai import OpenAI
        self.client = OpenAI(timeout=30, max_retries=0)
        self.model = model
        self.usage = None

    def decide(self, instruction, observation, feedback):
        response = self.client.responses.create(
            model=self.model,
            instructions=("Control a simulated arm. Choose one action using robot_action. "
                          "pick needs object and null target. place needs target and null object. "
                          "done needs both null. Never pick while holding an object. "
                          "Verify positions before done. Leave other objects unchanged. "
                          "Coordinates are meters; target tolerance is 0.045m."),
            input=json.dumps({"instruction": instruction, "observation": observation, "previous_result": feedback}),
            tools=[{"type": "function", "name": "robot_action", "description": "Request one validated robot skill", "parameters": ACTION_SCHEMA, "strict": True}],
            tool_choice={"type": "function", "name": "robot_action"},
            parallel_tool_calls=False,
            store=False,
        )
        self.usage = response.usage.model_dump() if response.usage else None
        calls = [item for item in response.output if item.type == "function_call" and item.name == "robot_action"]
        if len(calls) != 1:
            raise ValueError("Expected exactly one robot action")
        return json.loads(calls[0].arguments)
