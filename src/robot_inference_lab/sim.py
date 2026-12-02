"""PyBullet arm with an explicitly simplified kinematic suction grasp.

Object positions are privileged simulator state, not vision predictions.
Motion uses IK and joint resets: this is not a dynamics/control benchmark.
"""
import math
import random

import pybullet as p
import pybullet_data
from pybullet_utils.bullet_client import BulletClient
from PIL import Image


class Tabletop:
    def __init__(self, seed=0):
        self.p = BulletClient(connection_mode=p.DIRECT)
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.p.setGravity(0, 0, -9.81)
        self.p.loadURDF("plane.urdf")
        self.arm = self.p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
        self.orientation = p.getQuaternionFromEuler([0, math.pi, 0])
        self.targets = {"left": [0.5, 0.25, 0.026], "right": [0.5, -0.25, 0.026]}
        for pos in self.targets.values():
            visual = self.p.createVisualShape(p.GEOM_BOX, halfExtents=[0.09, 0.09, 0.001], rgbaColor=[0.3, 0.6, 0.3, 1])
            self.p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[*pos[:2], 0.002])
        rng = random.Random(seed)
        self.blocks = {}
        for name, y, color in [("red", 0.08, [0.9, 0.1, 0.1, 1]), ("blue", -0.08, [0.1, 0.2, 0.9, 1])]:
            shape = self.p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.025]*3)
            visual = self.p.createVisualShape(p.GEOM_BOX, halfExtents=[0.025]*3, rgbaColor=color)
            self.blocks[name] = self.p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=shape, baseVisualShapeIndex=visual, basePosition=[0.55+rng.uniform(-0.025, 0.025), y, 0.026])
        self.held = None
        self.move([0.45, 0, 0.45])
        for _ in range(120):
            self.p.stepSimulation()
        self.initial = {name: self.position(name) for name in self.blocks}

    def position(self, name):
        return list(self.p.getBasePositionAndOrientation(self.blocks[name])[0])

    def observe(self):
        return {"objects": {name: self.position(name) for name in self.blocks}, "targets": self.targets, "held": self.held, "observation_source": "ground_truth_simulator_state"}

    def move(self, target):
        if not (0.25 <= target[0] <= 0.75 and abs(target[1]) <= 0.4 and 0.025 <= target[2] <= 0.65):
            raise ValueError("Waypoint outside allowed workspace")
        start = self.p.getLinkState(self.arm, 6)[4]
        for step in range(1, 61):
            xyz = [a+(b-a)*step/60 for a, b in zip(start, target)]
            joints = self.p.calculateInverseKinematics(self.arm, 6, xyz, self.orientation, maxNumIterations=100, residualThreshold=1e-5)
            for joint in range(7):
                self.p.resetJointState(self.arm, joint, joints[joint])
            ee = self.p.getLinkState(self.arm, 6)[4]
            if self.held:
                self.p.resetBasePositionAndOrientation(self.blocks[self.held], [ee[0], ee[1], ee[2]-0.055], [0, 0, 0, 1])
                self.p.resetBaseVelocity(self.blocks[self.held], [0, 0, 0], [0, 0, 0])
        actual = self.p.getLinkState(self.arm, 6)[4]
        if math.dist(actual, target) > 0.015:
            raise RuntimeError("IK did not reach waypoint")

    def execute(self, action):
        if not isinstance(action, dict) or set(action) != {"skill", "object", "target"}:
            raise ValueError("Action must contain exactly skill, object, target")
        skill, obj, target = action["skill"], action["object"], action["target"]
        if skill not in ("pick", "place", "done"):
            raise ValueError("Unknown skill")
        if skill == "done":
            if obj is not None or target is not None or self.held:
                raise ValueError("done requires empty gripper and null arguments")
            return {"status": "done"}
        if skill == "pick":
            if obj not in self.blocks or target is not None or self.held:
                raise ValueError("pick needs a known object, null target, empty gripper")
            pos = self.position(obj)
            self.move([pos[0], pos[1], 0.35])
            self.move([pos[0], pos[1], pos[2]+0.055])
            self.held = obj
            self.move([pos[0], pos[1], 0.35])
        else:
            if obj is not None or target not in self.targets or not self.held:
                raise ValueError("place needs null object, known target, held block")
            pos = self.targets[target]
            self.move([pos[0], pos[1], 0.35])
            self.move([pos[0], pos[1], pos[2]+0.055])
            self.held = None
            self.move([pos[0], pos[1], 0.35])
            for _ in range(120):
                self.p.stepSimulation()
        return {"status": "executed", "state": self.observe()}

    def success(self, obj, target):
        untouched = [name for name in self.blocks if name != obj]
        return self.held is None and math.dist(self.position(obj), self.targets[target]) < 0.045 and all(math.dist(self.position(name), self.initial[name]) < 0.015 for name in untouched)

    def render(self, path):
        view = self.p.computeViewMatrix([1.3, 1, 1.2], [0.4, 0, 0.15], [0, 0, 1])
        projection = self.p.computeProjectionMatrixFOV(55, 1.4, 0.05, 4)
        rgba = self.p.getCameraImage(700, 500, view, projection, renderer=p.ER_TINY_RENDERER)[2]
        Image.frombytes("RGBA", (700, 500), bytes(rgba)).convert("RGB").save(path)

    def close(self):
        self.p.disconnect()
