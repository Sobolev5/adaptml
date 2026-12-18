import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "executor", Path(__file__).parents[1] / "tools/tool_executor.py"
)
executor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(executor)


class ToolsTest(unittest.TestCase):
    def test_import_never_executes_source_or_default_expressions(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed"
            source = f'from pathlib import Path\nPath({str(marker)!r}).touch()\ndef status(room: str):\n    """Read room status."""\n    return {{"room": room}}\n'
            tools = executor.inspect_source(source)
            self.assertFalse(marker.exists())
            self.assertFalse(tools[0]["enabled"])
            self.assertTrue(tools[0]["confirm"])
            response = executor.dispatch(
                {
                    "operation": "execute",
                    "environment": "connected",
                    "tool": tools[0],
                    "arguments": {"room": "hall"},
                    "state": {},
                }
            )
            self.assertEqual(response["result"], {"room": "hall"})
            self.assertTrue(marker.exists())
            marker.unlink()
            with self.assertRaises((ValueError, TypeError)):
                executor.inspect_source(
                    source
                    + f'\ndef dangerous(x: str=Path({str(marker)!r}).touch()):\n    """Unsafe default."""\n    return x\n'
                )
            self.assertFalse(marker.exists())

    def test_validation_precedes_connected_execution(self):
        source = 'raise RuntimeError("source was executed")\ndef switch(on: bool):\n    """Switch."""\n    return on'
        tool = executor.inspect_source(source)[0]
        for args in ({"on": "false"}, {"on": 1}, {}, {"on": True, "extra": 1}):
            with self.assertRaises(ValueError):
                executor.dispatch(
                    {
                        "operation": "execute",
                        "environment": "connected",
                        "tool": tool,
                        "arguments": args,
                        "state": {},
                    }
                )

    def test_simulation_never_executes_imported_source(self):
        tool = executor.inspect_source(
            'raise RuntimeError("executed")\ndef open_door(door_id: str):\n    """Open."""\n    return True'
        )[0]
        with self.assertRaisesRegex(ValueError, "Connected"):
            executor.dispatch(
                {
                    "operation": "execute",
                    "environment": "simulation",
                    "tool": tool,
                    "arguments": {"door_id": "entrance"},
                    "state": {},
                }
            )

    def test_simulated_state_is_copied(self):
        before = {"door_open": False, "lights": {"kitchen": True, "hall": False}}
        result, after = executor.simulation(
            before, "set_light", {"room": "kitchen", "on": False}
        )
        self.assertTrue(before["lights"]["kitchen"])
        self.assertFalse(after["lights"]["kitchen"])
        self.assertEqual(result, {"room": "kitchen", "on": False})


if __name__ == "__main__":
    unittest.main()
