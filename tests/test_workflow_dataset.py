import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import workflow_dataset

workflow_dataset.emit = lambda *args: None


class FakeTokenizer:
    chat_template = "test-chat-template"
    model_max_length = 100000
    eos_token_id = 999999

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False
        assert add_generation_prompt is True
        return (
            "".join(
                f"<{item['role']}>{item['content']}</{item['role']}>"
                for item in messages
            )
            + "<assistant>"
        )

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(range(100, 100 + len(text)))


def message(text, role="user"):
    return {"role": role, "content": text}


def native_record(split="train", target='{"rules":[]}', family="hotel-a"):
    return {
        "id": split + "-id",
        "family": family,
        "split": split,
        "messages": [
            message("Extract JSON", "system"),
            message(f"Contract {family}"),
            message(target, "assistant"),
        ],
    }


class WorkflowDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "config.json").write_text(
            json.dumps({"max_position_embeddings": 100000}), encoding="utf-8"
        )
        self.tokenizer = FakeTokenizer()

    def tearDown(self):
        self.temporary.cleanup()

    def settings(self, rows, operation="train", quantization="none"):
        path = self.root / "dataset.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return dict(
            model=str(self.root),
            dataset=str(path),
            question="question",
            answer="answer",
            skip_empty=True,
            operation=operation,
            max_example_tokens=0,
            quantization=quantization,
            scenario="exact",
        )

    def test_native_messages_answer_only_and_eos(self):
        record = native_record()
        rows, _ = workflow_dataset.prepare(
            self.settings([record, native_record("test", family="hotel-b")]),
            self.tokenizer,
        )
        context, target, rendered = workflow_dataset.chat_example(
            record, self.tokenizer
        )
        self.assertEqual(context, record["messages"][:-1])
        self.assertEqual(target, '{"rules":[]}')
        self.assertIn("<system>Extract JSON</system>", rendered)
        self.assertNotIn(target, rendered)
        self.assertEqual(
            rows[0]["start"],
            len(self.tokenizer.encode(rendered, add_special_tokens=False)),
        )
        self.assertEqual(rows[0]["ids"][-1], self.tokenizer.eos_token_id)
        self.assertEqual(rows[0]["ids"].count(self.tokenizer.eos_token_id), 1)
        self.assertEqual(len(rows[0]["ids"]) - rows[0]["start"], len(target) + 1)

    def test_multiturn_only_last_assistant_is_target(self):
        record = native_record()
        record["messages"].insert(2, message("Earlier answer", "assistant"))
        record["messages"].insert(3, message("Follow-up"))
        _, target, rendered = workflow_dataset.chat_example(record, self.tokenizer)
        self.assertIn("<assistant>Earlier answer</assistant>", rendered)
        self.assertNotIn('{"rules":[]}', rendered)
        self.assertEqual(target, '{"rules":[]}')

    def test_lora_and_qlora_share_identical_prepared_rows(self):
        records = [
            native_record(),
            native_record("validation", family="hotel-v"),
            native_record("test", family="hotel-t"),
        ]
        lora, _ = workflow_dataset.prepare(
            self.settings(records, quantization="none"), self.tokenizer
        )
        qlora, _ = workflow_dataset.prepare(
            self.settings(records, quantization="nf4"), self.tokenizer
        )
        self.assertEqual(lora, qlora)
        self.assertEqual(
            [row["split"] for row in lora], ["train", "validation", "test"]
        )

    def test_bundled_smart_home_commands_support_lora_and_qlora(self):
        dataset = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "smart-home-commands.jsonl"
        )
        records = [
            json.loads(line)
            for line in dataset.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(records), 60)
        self.assertEqual(
            {
                split: sum(row["split"] == split for row in records)
                for split in ("train", "validation", "test")
            },
            {"train": 48, "validation": 6, "test": 6},
        )
        for record in records:
            command = json.loads(record["messages"][-1]["content"])
            self.assertTrue({"action", "device"}.issubset(command))
            self.assertTrue(set(command).issubset({"action", "device", "value"}))
        prepared = []
        for quantization in ("none", "nf4"):
            settings = self.settings([], quantization=quantization)
            settings["dataset"] = str(dataset)
            rows, _ = workflow_dataset.prepare(settings, self.tokenizer)
            self.assertEqual(settings["input_format"], "messages")
            prepared.append(rows)
        self.assertEqual(prepared[0], prepared[1])

    def test_native_messages_zip_uses_the_same_pipeline(self):
        records = [native_record(), native_record("test", family="hotel-b")]
        archive = self.root / "dataset.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr(
                "dataset.jsonl", "".join(json.dumps(row) + "\n" for row in records)
            )
        settings = self.settings(records)
        settings["dataset"] = str(archive)
        rows, _ = workflow_dataset.prepare(settings, self.tokenizer)
        self.assertEqual(len(rows), 2)
        self.assertEqual(settings["input_format"], "messages")
        self.assertEqual(settings["messages_format_version"], 1)

    def test_legacy_question_answer_is_unchanged(self):
        records = [
            dict(question="2 + 2?", answer="4", split="train"),
            dict(question="3 + 3?", answer="6", split="test"),
        ]
        rows, _ = workflow_dataset.prepare(self.settings(records), self.tokenizer)
        self.assertEqual(rows[0]["split"], "train")
        self.assertEqual(rows[0]["ids"][-1], self.tokenizer.eos_token_id)
        self.assertEqual(rows[0]["start"], len("<user>2 + 2?</user><assistant>"))

    def test_validation_errors_include_line_numbers(self):
        invalid = [
            dict(native_record(), messages=[]),
            dict(native_record(), messages=[message("No target")]),
            dict(
                native_record(),
                messages=[
                    message("System", "system"),
                    message("", "user"),
                    message("target", "assistant"),
                ],
            ),
            dict(
                native_record(),
                messages=[message("Tool", "tool"), message("target", "assistant")],
            ),
            dict(
                native_record(),
                messages=[message([{"type": "text"}]), message("target", "assistant")],
            ),
            dict(native_record(), question="legacy", answer="answer"),
        ]
        for record in invalid:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "Line 1"):
                    workflow_dataset.prepare(self.settings([record]), self.tokenizer)

    def test_mixed_formats_are_rejected(self):
        records = [
            native_record(),
            dict(question="legacy", answer="answer", split="test"),
        ]
        with self.assertRaisesRegex(ValueError, "Line 2: do not mix"):
            workflow_dataset.prepare(self.settings(records), self.tokenizer)

    def test_same_context_with_different_answer_is_duplicate(self):
        records = [native_record(target="one"), native_record("test", target="two")]
        with self.assertRaisesRegex(ValueError, "Line 2: duplicate message context"):
            workflow_dataset.prepare(self.settings(records), self.tokenizer)

    def test_missing_chat_template_is_an_error(self):
        self.tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, "no chat template"):
            workflow_dataset.prepare(self.settings([native_record()]), self.tokenizer)

    def test_family_alias_and_existing_splits_are_reported(self):
        records = [
            native_record(),
            native_record("validation", family="hotel-v"),
            native_record("test", family="hotel-t"),
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            workflow_dataset.prepare(
                self.settings(records, operation="validate"), self.tokenizer
            )
        stats = json.loads(output.getvalue().splitlines()[0])["dataset_stats"]
        self.assertEqual(stats["input_format"], "messages")
        self.assertEqual(stats["counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(stats["documents"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(stats["missing_ids"], {"train": 0, "validation": 0, "test": 0})
        self.assertEqual(stats["overlaps"], [])


if __name__ == "__main__":
    unittest.main()
