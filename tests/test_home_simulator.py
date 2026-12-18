"""Acceptance checks for the packaged smart-home walkthrough."""

import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "home", Path(__file__).resolve().parents[1] / "tools/home_simulator.py"
)
home = importlib.util.module_from_spec(spec)
spec.loader.exec_module(home)


class SmartHomeReference(unittest.TestCase):
    def test_preview_execute_and_repeat(self):
        state = {"door_open": False, "lights": {"kitchen": True, "hall": False}}
        original = copy.deepcopy(state)
        preview = home.main(
            {"operation": "preview", "state": state, "text": "выключи свет на кухне"}
        )
        self.assertEqual(
            preview["call"],
            {"name": "light_set", "args": {"room": "kitchen", "on": False}},
        )
        self.assertIsNone(preview["after"])
        self.assertEqual(state, original)
        dark = home.step(state, preview["call"])["after"]
        self.assertEqual(
            dark, {"door_open": False, "lights": {"kitchen": False, "hall": False}}
        )
        self.assertEqual(home.step(dark, preview["call"])["after"], dark)
        opened = home.step(dark, home.propose("открой дверь"))["after"]
        self.assertTrue(opened["door_open"])
        lit = home.step(opened, home.propose("включи свет в прихожей"))["after"]
        self.assertEqual(
            lit, {"door_open": True, "lights": {"kitchen": False, "hall": True}}
        )
        self.assertEqual(state, original)

    def test_invalid_requests_preserve_state(self):
        state = {"door_open": False, "lights": {"kitchen": True, "hall": False}}
        original = copy.deepcopy(state)
        for text in [
            "выключи свет",
            "не открывай дверь",
            "открой дверь и выключи свет",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                home.propose(text)
        for call in [
            {"name": "unknown", "args": {}},
            {"name": "light_set", "args": {"room": "attic", "on": False}},
            {"name": "light_set", "args": {"room": "kitchen", "on": "false"}},
            {"name": "door_open", "args": {"unexpected": True}},
        ]:
            with self.subTest(call=call), self.assertRaises((ValueError, TypeError)):
                home.step(state, call)
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
