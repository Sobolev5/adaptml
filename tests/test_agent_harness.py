import json
from pathlib import Path
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import adaptml
import agent_harness


class AgentHarnessTests(unittest.TestCase):
    def test_json_match_distinguishes_plain_text_and_json_targets(self):
        self.assertTrue(agent_harness.json_match('{"value":35}', '{"value":35}'))
        self.assertFalse(agent_harness.json_match('{"value":34}', '{"value":35}'))
        self.assertFalse(agent_harness.json_match("not json", '{"value":35}'))
        self.assertIsNone(agent_harness.json_match("plain answer", "plain answer"))

    def test_method_selection_uses_the_shared_trainer_modes(self):
        parser = agent_harness.build_parser()
        for method, quantization in (("lora", "none"), ("qlora", "nf4")):
            args = parser.parse_args(
                [
                    "train",
                    "--model",
                    "model",
                    "--dataset",
                    "data.jsonl",
                    "--method",
                    method,
                    "--output",
                    "output",
                ]
            )
            with patch.object(agent_harness, "read_records", return_value=[]):
                settings = agent_harness.dataset_settings(args)
            self.assertEqual(settings["quantization"], quantization)
            self.assertEqual(settings["scenario"], "exact")

    def test_read_records_uses_the_dataset_path(self):
        record = {"id": "one", "split": "test", "question": "Q", "answer": "A"}
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "data.jsonl"
            dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertEqual(
                agent_harness.read_records({"dataset": str(dataset)}), [record]
            )

    def test_adapter_folder_verifies_base_and_adapter_fingerprints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base"
            adapter = root / "adapter"
            base.mkdir()
            adapter.mkdir()
            (base / "config.json").write_text("{}", encoding="utf-8")
            weights = adapter / "adapter.safetensors"
            weights.write_bytes(b"adapter")
            metadata = {
                "task": "text",
                "base_files": adaptml.base_files(base),
                "adapter_sha256": adaptml.file_hash(weights),
            }
            (adapter / "adapter.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            self.assertEqual(
                agent_harness.verify_adapter_folder(adapter, base), weights
            )
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                agent_harness.verify_adapter_folder(adapter, base)

    def test_existing_output_directory_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = Namespace(model=Path("model"), output=Path(temporary))
            with self.assertRaises(FileExistsError):
                agent_harness.train_command(args)


if __name__ == "__main__":
    unittest.main()
