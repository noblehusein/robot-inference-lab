import pytest
from robot_inference_lab.policy import ScriptedPolicy
from robot_inference_lab.sim import Tabletop


@pytest.mark.parametrize("obj,target,seed", [("red", "left", 0), ("red", "right", 7), ("blue", "left", 4), ("blue", "right", 11)])
def test_closed_loop_preserves_other_object(obj, target, seed):
    sim = Tabletop(seed)
    try:
        policy = ScriptedPolicy(obj, target)
        result = None
        for _ in range(4):
            result = sim.execute(policy.decide("", sim.observe(), result))
            if result["status"] == "done":
                break
        assert result["status"] == "done"
        assert sim.success(obj, target)
    finally:
        sim.close()


def test_invalid_action_cannot_move_robot():
    sim = Tabletop()
    try:
        before = sim.observe()
        with pytest.raises(ValueError):
            sim.execute({"skill": "place", "object": None, "target": "left"})
        with pytest.raises(ValueError):
            sim.execute({"skill": "pick", "object": "unknown", "target": None})
        assert sim.observe() == before
    finally:
        sim.close()
