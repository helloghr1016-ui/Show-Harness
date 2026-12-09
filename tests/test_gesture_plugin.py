"""Gesture words: config parsing, prompt blocks and the dual controller alphabet."""
from __future__ import annotations

import unittest

from core.action_units import is_gesture_token
from core.vlm.dual_roles import (
    DUAL_ARM_TOKENS,
    DualControllerAgent,
    _dual_cot_contract,
    _dual_decision_schema,
    _dual_output_contract,
    recover_dual_tokens,
)
from plugins.gesture import GesturePlugin

CFG = {
    "gestures": {
        "HAND_PINCH": {"primitive": "pinch", "closes": True, "hint": "grab a cloth corner"},
        "hand_open": {"primitive": "open", "closes": False, "timeout_s": 2},
        "HAND_FOLD": "named_pose:fold_clothe",
    }
}


class GesturePluginConfigTests(unittest.TestCase):
    def test_parses_tokens_specs_and_closing_words(self) -> None:
        plugin = GesturePlugin.from_config(CFG)
        self.assertEqual(plugin.action_tokens(), ("HAND_PINCH", "HAND_OPEN", "HAND_FOLD"))
        self.assertEqual(plugin.spec("hand_open").timeout_s, 2.0)
        self.assertEqual(plugin.spec("HAND_FOLD").primitive, "named_pose:fold_clothe")
        self.assertFalse(plugin.spec("HAND_FOLD").closes)
        self.assertEqual(plugin.closing_tokens(), ("HAND_PINCH",))
        self.assertTrue(plugin.is_gesture("HAND_PINCH"))
        self.assertFalse(plugin.is_gesture("GRASP"))
        self.assertTrue(is_gesture_token("HAND_PINCH"))

    def test_disabled_or_empty_offers_nothing(self) -> None:
        for plugin in (GesturePlugin.from_config(CFG, enabled=False), GesturePlugin.from_config({})):
            self.assertEqual(plugin.action_tokens(), ())
            self.assertEqual(plugin.closing_tokens(), ())
            self.assertEqual(plugin.render_prompt(), "")
            self.assertEqual(plugin.render_planner_prompt(), "")
            self.assertFalse(plugin.is_gesture("HAND_PINCH"))

    def test_rejects_bad_entries(self) -> None:
        bad = (
            {"PINCH": {"primitive": "pinch"}},           # missing HAND_ prefix
            {"HAND-PINCH": {"primitive": "pinch"}},      # illegal character
            {"HAND_PINCH": {"closes": True}},            # no primitive
            {"HAND_PINCH": "pinch", "hand_pinch": "fist"},  # declared twice
            {"HAND_PINCH": 3},                           # not a mapping
        )
        for gestures in bad:
            with self.subTest(gestures=gestures), self.assertRaises(ValueError):
                GesturePlugin.from_config({"gestures": gestures})
        with self.assertRaises(ValueError):
            GesturePlugin.from_config({"gestures": ["HAND_PINCH"]})
        with self.assertRaises(KeyError):
            GesturePlugin.from_config(CFG).spec("HAND_NOPE")

    def test_prompt_blocks_list_every_word(self) -> None:
        plugin = GesturePlugin.from_config(CFG)
        for block in (plugin.render_prompt(), plugin.render_planner_prompt()):
            self.assertIn("HAND_PINCH [close]: grab a cloth corner", block)
            self.assertIn("HAND_OPEN [open]", block)
            self.assertIn("HAND_FOLD", block)


class DualGestureAlphabetTests(unittest.TestCase):
    TOKENS = tuple(DUAL_ARM_TOKENS) + ("HAND_PINCH", "HAND_OPEN")

    def test_contracts_and_schema_carry_gesture_words(self) -> None:
        self.assertIn("HAND_PINCH", _dual_output_contract(tokens=self.TOKENS))
        self.assertIn("HAND_OPEN", _dual_cot_contract(tokens=self.TOKENS))
        schema = _dual_decision_schema(tokens=self.TOKENS)
        for side in ("left", "right"):
            self.assertIn("HAND_PINCH", schema["properties"][side]["enum"])
        self.assertNotIn("HAND_PINCH", _dual_output_contract())

    def test_recover_parses_gesture_words(self) -> None:
        text = "left corner is visible ... FINAL: LEFT=HAND_PINCH RIGHT=STILL"
        self.assertEqual(
            recover_dual_tokens(text, tokens=self.TOKENS), {"left": "HAND_PINCH", "right": "STILL"}
        )
        # Without the plugin words the gesture is not a valid action.
        self.assertIsNone(recover_dual_tokens(text))

    def test_controller_alphabet_follows_the_plugin(self) -> None:
        def make(plugin):
            return DualControllerAgent(
                client=None, prompt_template="", common_context="", gesture_plugin=plugin
            )

        self.assertEqual(make(None).tokens, tuple(DUAL_ARM_TOKENS))
        self.assertEqual(
            make(GesturePlugin.from_config(CFG, enabled=False)).tokens, tuple(DUAL_ARM_TOKENS)
        )
        self.assertEqual(
            make(GesturePlugin.from_config(CFG)).tokens[-3:], ("HAND_PINCH", "HAND_OPEN", "HAND_FOLD")
        )


if __name__ == "__main__":
    unittest.main()
