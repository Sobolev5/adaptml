import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import adaptml


class AdapterLoaderTests(unittest.TestCase):
    def test_public_api(self):
        self.assertEqual(
            adaptml.__all__, ["load", "load_model", "load_tokenizer", "generate"]
        )
        self.assertTrue(
            all(callable(getattr(adaptml, name)) for name in adaptml.__all__)
        )

    def test_harness_load_returns_model_and_tokenizer(self):
        with patch.object(
            adaptml, "load_model", return_value="model"
        ) as model, patch.object(
            adaptml, "load_tokenizer", return_value="tokenizer"
        ) as tokenizer:
            self.assertEqual(
                adaptml.load("base", enabled=False), ("model", "tokenizer")
            )
            model.assert_called_once_with("base", False)
            tokenizer.assert_called_once_with("base")

    def test_non_text_adapter_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "adapter.json").write_text(
                json.dumps({"task": "image", "base_files": {}})
            )
            with patch.object(adaptml, "_adapter_folder", return_value=folder):
                with self.assertRaisesRegex(ValueError, "text adapters only"):
                    adaptml._verified_base(None)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class LoraApplicationTests(unittest.TestCase):
    def test_applies_lora_delta_and_reports_rank(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(3, 2, bias=False)

        model = Model()
        with torch.no_grad():
            model.projection.weight.zero_()
        weights = {
            "projection.lora_A": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            "projection.lora_B": torch.tensor([[2.0, 0.0], [0.0, 3.0]]),
        }
        modules = adaptml.apply_weights(model, weights, inspect=True)
        self.assertEqual(modules[0]["rank"], 2)
        self.assertTrue(
            torch.equal(
                model.projection.weight,
                torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
            )
        )

    def test_rejects_incomplete_adapter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(3, 2, bias=False)

        with self.assertRaisesRegex(ValueError, "Incomplete|Missing"):
            adaptml.apply_weights(Model(), {"projection.lora_A": torch.zeros(1, 3)})

    def test_generate_accepts_native_messages_and_preserves_string_api(self):
        class Batch(dict):
            def __getattr__(self, name):
                return self[name]

        class Tokenizer:
            chat_template = "test-template"
            eos_token_id = 1
            pad_token_id = 0

            def __init__(self):
                self.rendered = []

            def apply_chat_template(
                self, messages, tokenize=False, add_generation_prompt=True
            ):
                text = (
                    "".join(
                        f"<{item['role']}>{item['content']}</{item['role']}>"
                        for item in messages
                    )
                    + "<assistant>"
                )
                self.rendered.append(text)
                return text

            def __call__(self, text, return_tensors=None, add_special_tokens=False):
                return Batch(input_ids=torch.tensor([[2, 3]]))

            def decode(self, tokens, skip_special_tokens=True):
                return "ok"

        class Model:
            def generate(self, input_ids=None, **kwargs):
                return torch.cat([input_ids, torch.tensor([[1]])], dim=1)

        tokenizer = Tokenizer()
        with patch.object(adaptml, "load", return_value=(Model(), tokenizer)):
            self.assertEqual(
                adaptml.generate(
                    messages=[
                        {"role": "system", "content": "Extract JSON"},
                        {"role": "user", "content": "Contract"},
                    ]
                ),
                "ok",
            )
            self.assertEqual(adaptml.generate("Answer"), "ok")
        self.assertEqual(
            tokenizer.rendered[0],
            "<system>Extract JSON</system><user>Contract</user><assistant>",
        )
        self.assertEqual(tokenizer.rendered[1], "<user>Answer</user><assistant>")

    def test_generate_rejects_ambiguous_or_invalid_messages(self):
        with self.assertRaisesRegex(ValueError, "either prompt or messages"):
            adaptml.generate("prompt", messages=[])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            adaptml.generate(messages=[])

    def test_real_harness_load_and_generate(self):
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base"
            export = root / "export"
            export.mkdir()
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=32,
                )
            )
            model.save_pretrained(base)
            vocab = {"<pad>": 0, "<eos>": 1, "Answer": 2}
            for token in ("A", "n", "s", "w", "e", "r", "An", "Ans", "Answ", "Answe"):
                vocab[token] = len(vocab)
            vocab.update({f"token{index}": index for index in range(len(vocab), 32)})
            merges = [
                ("A", "n"),
                ("An", "s"),
                ("Ans", "w"),
                ("Answ", "e"),
                ("Answe", "r"),
            ]
            raw_tokenizer = Tokenizer(BPE(vocab=vocab, merges=merges))
            raw_tokenizer.pre_tokenizer = ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False
            )
            raw_tokenizer.save(str(base / "tokenizer.json"))
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=str(base / "tokenizer.json"),
                pad_token="<pad>",
                eos_token="<eos>",
                chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
            )
            self.assertEqual(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": "Answer"}], tokenize=False
                ),
                "Answer",
            )
            self.assertEqual(
                tokenizer("Answer", add_special_tokens=False).input_ids, [2]
            )
            tokenizer.save_pretrained(base)
            save_file(
                {
                    "model.layers.0.self_attn.q_proj.lora_A": torch.ones(1, 16),
                    "model.layers.0.self_attn.q_proj.lora_B": torch.zeros(16, 1),
                },
                export / "adapter.safetensors",
            )
            metadata = {
                "task": "text",
                "base_files": adaptml.base_files(base),
                "adapter_sha256": adaptml.file_hash(export / "adapter.safetensors"),
            }
            (export / "adapter.json").write_text(json.dumps(metadata))
            with patch.object(adaptml, "_adapter_folder", return_value=export):
                loaded_model, loaded_tokenizer = adaptml.load(base)
                self.assertIsInstance(loaded_model, Qwen2ForCausalLM)
                self.assertEqual(loaded_tokenizer.eos_token, "<eos>")
                self.assertEqual(
                    loaded_tokenizer.apply_chat_template(
                        [{"role": "user", "content": "Answer"}], tokenize=False
                    ),
                    "Answer",
                )
                self.assertEqual(
                    loaded_tokenizer("Answer", add_special_tokens=False).input_ids, [2]
                )
                answer = adaptml.generate("Answer", base=base, max_new_tokens=2)
                self.assertIsInstance(answer, str)
                chat_answer = adaptml.generate(
                    messages=[
                        {"role": "system", "content": "Answer precisely"},
                        {"role": "user", "content": "Answer"},
                    ],
                    base=base,
                    max_new_tokens=2,
                )
                self.assertIsInstance(chat_answer, str)
                self.assertEqual(adaptml.base_files(base), metadata["base_files"])

            package = export / "adaptml"
            package.mkdir()
            shutil.copyfile(
                Path(__file__).resolve().parents[1]
                / "tools"
                / "adaptml"
                / "__init__.py",
                package / "__init__.py",
            )
            harness = export / "harness.py"
            harness.write_text(
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
                "from adaptml import load, generate\n"
                f"base = {json.dumps(str(base))}\n"
                + "model, tokenizer = load(base=base)\n"
                "assert tokenizer.eos_token == '<eos>'\n"
                "assert isinstance(generate('Answer', base=base, max_new_tokens=2), str)\n"
                "print('adaptml harness ok')\n",
                encoding="utf-8",
            )
            completed = subprocess.run(
                [sys.executable, harness],
                cwd=export,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(
                completed.returncode, 0, completed.stdout + completed.stderr
            )
            self.assertIn("adaptml harness ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
