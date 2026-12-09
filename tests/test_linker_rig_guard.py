"""LinkerRig's 50 Hz hand-guard backstop and the reshape-preview failure policy.

No RobotModel, no ROS: the rig is filled with fakes so the tick math (violation sign,
lift command, stale skip, branch-flip hold) and the fail-closed preview behaviour can
be checked offline.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from core.linker.linker_interface import LinkerRig, LinkerRigConfig


class _State:
    def __init__(self, q: np.ndarray, age_s: float = 0.01) -> None:
        self.q = np.asarray(q, dtype=float)
        self.age_s = age_s


class _Backend:
    def __init__(self, q: np.ndarray, age_s: float = 0.01) -> None:
        self._state = _State(q, age_s)

    def read_state(self) -> _State:
        return self._state


class _Model:
    """TCP z = first arm joint (an easy number to follow in the assertions)."""

    def fk(self, q: np.ndarray):
        return np.asarray([0.0, 0.0, float(q[0])]), np.array([0.0, 0.0, 0.0, 1.0])


class _Solver:
    def __init__(self, delta: float = 0.01) -> None:
        self.delta = float(delta)
        self.calls = 0

    def solve(self, seed: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.asarray(seed, dtype=float) + self.delta


class _Kinematics:
    def __init__(self, lowest_z: float) -> None:
        self.lowest_z_value = float(lowest_z)
        self.calls = 0

    def lowest_z(self, pose: np.ndarray, q: np.ndarray) -> float:
        self.calls += 1
        return self.lowest_z_value


def _rig(
    lowest_z_value: float,
    *,
    table_z: float = 0.0,
    clearance: float = 0.005,
    arm_age: float = 0.01,
    hand_age: float = 0.01,
    solver_delta: float = 0.01,
) -> tuple[LinkerRig, _Solver, _Kinematics]:
    rig = LinkerRig(LinkerRigConfig(preset_path="preset.json"))
    rig.config.floor_clearance_m = clearance
    rig.sides = ("right",)
    arm_q = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rig.robot = SimpleNamespace(
        config=SimpleNamespace(stale_timeout_s=1.0),
        arms={"right": _Backend(arm_q, arm_age)},
        hands={"right": _Backend(np.zeros(6), hand_age)},
        _fk={"right": _Model()},
    )
    rig._arm_target = {"right": np.zeros(7)}
    solver = _Solver(solver_delta)
    kinematics = _Kinematics(lowest_z_value)
    rig._ik = {"right": solver}
    rig._hand_kin = {"right": kinematics}
    rig._hand_table = {"right": float(table_z)}
    return rig, solver, kinematics


class HandGuardTickTests(unittest.TestCase):
    def test_violation_lifts_the_arm_target(self) -> None:
        rig, solver, kinematics = _rig(-0.02)  # 25 mm below table+clearance
        rig._hand_guard_tick()
        self.assertEqual(kinematics.calls, 1)
        self.assertEqual(solver.calls, 1)
        np.testing.assert_allclose(rig._arm_target["right"], [0.31] + [0.01] * 6)

    def test_no_violation_leaves_the_target_alone(self) -> None:
        rig, solver, _ = _rig(0.1)
        rig._hand_guard_tick()
        self.assertEqual(solver.calls, 0)
        np.testing.assert_allclose(rig._arm_target["right"], np.zeros(7))

    def test_stale_hand_feedback_skips_the_check(self) -> None:
        rig, solver, kinematics = _rig(-0.02, hand_age=10.0)
        rig._hand_guard_tick()
        self.assertEqual(kinematics.calls, 0)
        self.assertEqual(solver.calls, 0)
        np.testing.assert_allclose(rig._arm_target["right"], np.zeros(7))

    def test_branch_flip_holds_the_measured_joints(self) -> None:
        rig, solver, _ = _rig(-0.02, solver_delta=1.0)  # > ik_max_jump_rad
        rig._hand_guard_tick()
        self.assertEqual(solver.calls, 1)
        np.testing.assert_allclose(rig._arm_target["right"], [0.3] + [0.0] * 6)

    def test_suspended_guard_does_nothing(self) -> None:
        rig, solver, kinematics = _rig(-0.02)
        rig.set_hand_guard_suspended(True)
        rig._hand_guard_tick()
        self.assertEqual(kinematics.calls, 0)
        self.assertEqual(solver.calls, 0)

    def test_several_sides_are_independent(self) -> None:
        rig, solver, _ = _rig(-0.02)
        rig._hand_kin["left"] = _Kinematics(0.1)
        rig._hand_table["left"] = 0.0
        rig.robot.arms["left"] = _Backend(np.array([0.3, 0, 0, 0, 0, 0, 0]))
        rig.robot.hands["left"] = _Backend(np.zeros(6))
        rig.robot._fk["left"] = _Model()
        rig._arm_target["left"] = np.zeros(7)
        rig._ik["left"] = _Solver(0.01)
        rig._hand_guard_tick()
        np.testing.assert_allclose(rig._arm_target["right"], [0.31] + [0.01] * 6)
        np.testing.assert_allclose(rig._arm_target["left"], np.zeros(7))


class _RaisingRunner:
    def plan_static(self, name: str, q: np.ndarray):
        raise RuntimeError("planner exploded")


class PreviewFailureTests(unittest.TestCase):
    def test_preview_failure_refuses_to_reshape(self) -> None:
        rig = LinkerRig(LinkerRigConfig(preset_path="preset.json"))
        rig.robot = SimpleNamespace(
            config=SimpleNamespace(hand_for=lambda side: SimpleNamespace(model="o6"))
        )
        rig._runners = {"right": _RaisingRunner()}
        with self.assertRaisesRegex(RuntimeError, "refusing to reshape"):
            rig.hand_primitive_positions("right", "pinch", np.zeros(6))


if __name__ == "__main__":
    unittest.main()
