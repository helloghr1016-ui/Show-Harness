"""Exercise the real entry point's cleanup policy with entirely mocked hardware."""
from __future__ import annotations

import io
import unittest
from contextlib import contextmanager, redirect_stdout
from types import SimpleNamespace
from unittest import mock

from scripts import run_real_dual


@contextmanager
def _environment(hardware="linker", exit_code=2, *, mode="B", error=None):
    args = SimpleNamespace(
        robot_config="unused.yaml", prompts_dir="unused", begin_pose=None,
        mode=mode, no_show=True,
    )
    cfg = {"hardware": hardware, "move_to_begin_on_init": False, "task": "Fold shirt"}
    cfg.update({
        "motion_frame": "base",
        "view_guidance": {"profile": "linker_front_base_v1", "wrist_left": "contact_only", "wrist_right": "contact_only"},
        "linker": {"cameras": {"front": "front", "wrist_left": "left", "wrist_right": "right"}},
    })
    primitives = {"atomic_primitives": {
        "MV_FWD": [1, 0, 0], "MV_BACK": [-1, 0, 0], "MV_LEFT": [0, 1, 0],
        "MV_RIGHT": [0, -1, 0], "MV_UP": [0, 0, 1], "MV_DOWN": [0, 0, -1],
    }}
    session = mock.Mock(spec=["connect", "close", "go_begin", "rig"])
    # STILL can clear a previous batch's reason; failure cleanup must use the result.
    session.rig = SimpleNamespace(motion_block_reason=None)
    viewer = mock.Mock(spec=["close"])
    output = io.StringIO()
    with (
        mock.patch.object(run_real_dual, "parse_args", return_value=args),
        mock.patch.object(run_real_dual, "load_secrets_env"),
        mock.patch.object(run_real_dual, "load_yaml", side_effect=[cfg, primitives]),
        mock.patch.object(run_real_dual, "resolve_primitives_path", return_value="unused.yaml"),
        mock.patch.object(run_real_dual, "load_prompt_dir", return_value={}),
        mock.patch.object(run_real_dual, "arm_config", side_effect=lambda config, side: dict(config)),
        mock.patch.object(run_real_dual, "build_config", side_effect=lambda args, config: dict(config)),
        mock.patch.object(run_real_dual, "_make_session", return_value=session),
        mock.patch.object(run_real_dual, "LiveView", return_value=viewer),
        mock.patch.object(run_real_dual, "_run_mode_a", return_value=exit_code, side_effect=error),
        mock.patch.object(run_real_dual, "_run_mode_b", return_value=exit_code, side_effect=error),
        mock.patch.object(run_real_dual, "auto_home_dual") as home,
        redirect_stdout(output),
    ):
        yield SimpleNamespace(session=session, viewer=viewer, home=home, output=output, config=cfg, primitives=primitives)


class DualFailedCleanupTests(unittest.TestCase):
    def test_invalid_view_frame_is_rejected_before_connect_or_home(self):
        with _environment() as env:
            env.config["motion_frame"] = "wrist"
            with self.assertRaisesRegex(ValueError, "motion_frame: base"):
                run_real_dual.main()
        env.session.connect.assert_not_called()
        env.session.go_begin.assert_not_called()

    def test_reversed_world_primitive_is_rejected_before_connect(self):
        with _environment() as env:
            env.primitives["atomic_primitives"]["MV_FWD"] = [-1, 0, 0]
            with self.assertRaisesRegex(ValueError, "MV_FWD"):
                run_real_dual.main()
        env.session.connect.assert_not_called()

    def test_failed_linker_preserves_pose_even_after_batch_reason_clears(self):
        with _environment(exit_code=2) as env:
            self.assertEqual(run_real_dual.main(), 2)
        env.home.assert_not_called()
        env.session.go_begin.assert_not_called()
        env.session.connect.assert_called_once_with()
        env.viewer.close.assert_called_once_with()
        env.session.close.assert_called_once_with()
        self.assertIn("retaining pose", env.output.getvalue())

    def test_successful_linker_keeps_existing_home_and_cleanup(self):
        with _environment(exit_code=0) as env:
            self.assertEqual(run_real_dual.main(), 0)
        env.home.assert_called_once()
        self.assertIs(env.home.call_args.args[1], env.session)
        env.viewer.close.assert_called_once_with()
        env.session.close.assert_called_once_with()

    def test_piper_keeps_existing_home_for_success_and_failure(self):
        for code in (0, 2):
            with self.subTest(code=code), _environment(hardware="piper", exit_code=code) as env:
                self.assertEqual(run_real_dual.main(), code)
            env.home.assert_called_once()
            env.viewer.close.assert_called_once_with()
            env.session.close.assert_called_once_with()

    def test_failed_headless_mode_a_skips_entry_point_home(self):
        with _environment(mode="A") as env:
            self.assertEqual(run_real_dual.main(), 2)
        env.home.assert_not_called()
        env.viewer.close.assert_not_called()
        env.session.close.assert_called_once_with()

    def test_keyboard_interrupt_and_driver_error_still_close_without_homing(self):
        for error in (KeyboardInterrupt(), RuntimeError("driver fault")):
            with self.subTest(error=type(error).__name__), _environment(error=error) as env:
                if isinstance(error, KeyboardInterrupt):
                    self.assertEqual(run_real_dual.main(), 130)
                else:
                    with self.assertRaisesRegex(RuntimeError, "driver fault"):
                        run_real_dual.main()
            env.home.assert_not_called()
            env.viewer.close.assert_called_once_with()
            env.session.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
