import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from workflow_benchmark import (
    benchmark_example,
    bench_model,
    check_case,
    json_equal,
    light_harness,
)
from workflow_dataset import chat_example


class PromptTokenizer:
    chat_template = "test-template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return (
            "".join(
                f"<{item['role']}>{item['content']}</{item['role']}>"
                for item in messages
            )
            + "<assistant>"
        )


class TextCheckTests(unittest.TestCase):
    def test_exact_answer_is_type_strict(self):
        self.assertTrue(check_case("exact", "4", "4")["passed"])
        self.assertFalse(check_case("exact", "4", "four")["passed"])
        self.assertFalse(json_equal(1, True))

    def test_structured_output_requires_values_and_types(self):
        expected = json.dumps({"item": "pens", "count": 5})
        self.assertTrue(
            check_case("json", '{"count":5,"item":"pens"}', expected)["passed"]
        )
        self.assertFalse(
            check_case("json", '{"item":"pens","count":"5"}', expected)["passed"]
        )
        self.assertFalse(check_case("json", "not json", expected)["passed"])

    def test_tool_call_checks_harness_result_and_state(self):
        read = json.dumps({"name": "list_lights", "arguments": {}})
        result = check_case("tool", read, read)
        self.assertTrue(result["passed"])
        self.assertEqual(result["trace"]["state"], {})
        call = json.dumps(
            {"name": "set_light", "arguments": {"room": "hall", "brightness": 50}}
        )
        self.assertTrue(check_case("tool", call, call)["passed"])
        self.assertEqual(light_harness(json.loads(call))["state"], {"hall": 50})

    def test_document_rejects_conflicting_fact(self):
        expected = "5 minutes (page 2)."
        self.assertTrue(
            check_case("document", "It takes 5 minutes (page 2).", expected)["passed"]
        )
        self.assertFalse(
            check_case("document", "It takes 8 minutes (page 2).", expected)["passed"]
        )

    def test_behavior_requires_human_review(self):
        result = check_case(
            "behavior", "What is your order number?", "What is your order number?"
        )
        self.assertIsNone(result["passed"])
        self.assertTrue(result["short"])
        self.assertTrue(result["one_question"])

    def test_native_benchmark_prompt_matches_training(self):
        row = {
            "split": "test",
            "messages": [
                {"role": "system", "content": "Extract JSON"},
                {"role": "user", "content": "Contract"},
                {"role": "assistant", "content": '{"rules":[]}'},
            ],
        }
        settings = dict(question="question", answer="answer", scenario="json")
        tokenizer = PromptTokenizer()
        rendered, expected, input_value = benchmark_example(row, settings, tokenizer)
        context, target, training_rendered = chat_example(row, tokenizer)
        self.assertEqual(rendered, training_rendered)
        self.assertEqual(expected, target)
        self.assertEqual(input_value, context)
        self.assertIn("<system>Extract JSON</system>", rendered)
        self.assertNotIn(target, rendered)

    def test_non_text_runtime_is_rejected_before_model_loading(self):
        with self.assertRaisesRegex(ValueError, "text-generation"):
            bench_model("other", Path("unused"))


if __name__ == "__main__":
    unittest.main()
