import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import adaptml

spec = importlib.util.spec_from_file_location(
    "lora_train", Path(__file__).resolve().parents[1] / "tools/lora_train.py"
)
lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lora)


class MultiLayerTrainingTests(unittest.TestCase):
    def assert_agent_loads_adapter(self, model_path, output, export):
        import torch

        export.mkdir()
        (export / "adapter.safetensors").write_bytes(output.read_bytes())
        metadata = dict(
            task="text",
            base_files=adaptml.base_files(model_path),
            adapter_sha256=adaptml.file_hash(output),
        )
        (export / "adapter.json").write_text(json.dumps(metadata), encoding="utf-8")
        with patch.object(adaptml, "_adapter_folder", return_value=export):
            model = adaptml.load_model(str(model_path))
        targets = [name for name, _ in model.named_modules() if name.endswith("q_proj")]
        self.assertTrue(targets)
        self.assertTrue(
            all(
                torch.isfinite(model.get_submodule(name).weight).all()
                for name in targets
            )
        )

    def test_unknown_mode_is_not_silently_downgraded(self):
        with self.assertRaises(ValueError):
            lora.targets("quick")
        with self.assertRaises(ValueError):
            lora.targets("invalid")

    def test_schedule_warms_up_and_decays_without_skipping_the_first_step(self):
        linear = [
            lora.scheduled_learning_rate(0.001, "linear", step, 4, 0.25)
            for step in range(4)
        ]
        self.assertEqual(linear, [0.001, 0.001, 0.0005, 0.0])
        gradual = [
            lora.scheduled_learning_rate(0.001, "linear", step, 4, 0.5)
            for step in range(4)
        ]
        self.assertEqual(gradual, [0.0005, 0.001, 0.001, 0.0])
        constant = [
            lora.scheduled_learning_rate(0.001, "constant", step, 4, 0.5)
            for step in range(4)
        ]
        self.assertEqual(constant, [0.0005, 0.001, 0.001, 0.001])
        self.assertEqual(
            lora.scheduled_learning_rate(0.001, "linear", 0, 1, 0.5), 0.001
        )
        with self.assertRaises(ValueError):
            lora.scheduled_learning_rate(0.001, "linear", 0, 4, 0.75)

    def test_lora_snapshot_restores_the_selected_weights(self):
        import torch
        from types import SimpleNamespace

        layer = SimpleNamespace(
            a=torch.nn.Parameter(torch.tensor([1.0])),
            b=torch.nn.Parameter(torch.tensor([2.0])),
        )
        modules = {"projection": layer}
        snapshot = lora.snapshot_lora(modules)
        with torch.no_grad():
            layer.a.fill_(3.0)
            layer.b.fill_(4.0)
        lora.restore_lora(modules, snapshot)
        self.assertEqual(layer.a.item(), 1.0)
        self.assertEqual(layer.b.item(), 2.0)
        self.assertEqual(snapshot["projection"][0].item(), 1.0)
        self.assertEqual(snapshot["projection"][1].item(), 2.0)

    def test_real_gradient_updates_only_adapter_matrices_in_both_modes(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from safetensors.torch import load_file

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root / "model"
            torch.manual_seed(7)
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=32,
                )
            )
            model.save_pretrained(model_path)
            original = hashlib.sha256(
                (model_path / "model.safetensors").read_bytes()
            ).hexdigest()
            for mode, count in [("standard", 8), ("extended", 14)]:
                output = root / (mode + ".safetensors")
                report = root / (mode + ".json")
                config = dict(rank=2, epochs=2, learning_rate=0.01, seed=42)
                if mode != "standard":
                    config["mode"] = mode
                lora.train(
                    dict(
                        model=str(model_path),
                        output=str(output),
                        report=str(report),
                        device="cpu",
                        estimated_bytes=0,
                        config=config,
                        rows=[
                            dict(ids=[1, 2, 3, 4, 5], start=3, split="train"),
                            dict(ids=[6, 7, 8, 9], start=2, split="validation"),
                        ],
                    )
                )
                tensors = load_file(output)
                self.assertEqual(len(tensors), count * 2)
                self.assertTrue(all(torch.isfinite(t).all() for t in tensors.values()))
                self.assertTrue(
                    all(
                        torch.count_nonzero(t) > 0
                        for n, t in tensors.items()
                        if n.endswith("lora_B")
                    )
                )
                self.assertEqual(any(".mlp." in n for n in tensors), mode == "extended")
                data = json.loads(report.read_text())
                self.assertEqual(data["mode"], mode)
                self.assertEqual(data["train_tokens"], 2)
                self.assertEqual(len(data["targets"]), count)
                self.assertLess(data["final_loss"], data["initial_loss"])
                selected = min(
                    data["epochs"], key=lambda epoch: epoch["validation_loss"]
                )
                self.assertEqual(data["selected_epoch"], selected["index"])
                self.assertEqual(data["validation_after"], selected["validation_loss"])
                self.assertEqual(data["final_loss"], selected["loss"])
                self.assertEqual(data["last_epoch_loss"], data["epochs"][-1]["loss"])
                self.assertTrue(
                    all(
                        epoch["validation_loss"] is not None for epoch in data["epochs"]
                    )
                )
                self.assert_agent_loads_adapter(
                    model_path, output, root / (mode + "-agent")
                )
                self.assertEqual(
                    hashlib.sha256(
                        (model_path / "model.safetensors").read_bytes()
                    ).hexdigest(),
                    original,
                )

    def test_nf4_packs_nibbles_and_restores_levels(self):
        import torch

        weight = torch.tensor(lora.NF4_LEVELS, dtype=torch.float32).reshape(4, 4)
        packed, scales = lora.nf4_quantize(weight)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(
            packed.numel(), 32
        )  # 16 values padded to one 64-value block, two per byte.
        self.assertEqual(scales.shape, (1,))
        restored = lora.nf4_dequantize(packed, scales, weight.shape)
        self.assertTrue(torch.equal(restored, weight))

    def test_real_nf4_qlora_updates_adapter_and_preserves_base(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from safetensors.torch import load_file

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root / "model"
            torch.manual_seed(7)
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
            model.save_pretrained(model_path)
            original = hashlib.sha256(
                (model_path / "model.safetensors").read_bytes()
            ).hexdigest()
            output = root / "qlora.safetensors"
            report = root / "qlora.json"
            lora.train(
                dict(
                    model=str(model_path),
                    output=str(output),
                    report=str(report),
                    device="cpu",
                    estimated_bytes=0,
                    config=dict(
                        mode="standard",
                        quantization="nf4",
                        rank=2,
                        epochs=2,
                        learning_rate=0.01,
                        warmup_ratio=0.5,
                        seed=42,
                    ),
                    rows=[
                        dict(ids=[1, 2, 3, 4, 5], start=3, split="train"),
                        dict(ids=[6, 7, 8, 9], start=2, split="validation"),
                    ],
                )
            )
            tensors = load_file(output)
            self.assertEqual(len(tensors), 8)
            self.assertTrue(
                all(torch.isfinite(tensor).all() for tensor in tensors.values())
            )
            self.assertTrue(
                all(
                    torch.count_nonzero(tensor) > 0
                    for name, tensor in tensors.items()
                    if name.endswith("lora_B")
                )
            )
            data = json.loads(report.read_text())
            self.assertEqual(data["quantization"], "nf4")
            self.assertEqual(data["quantized_modules"], 7)
            self.assertEqual(data["quantization_block_size"], 64)
            self.assertLess(data["final_loss"], data["initial_loss"])
            self.assertEqual(data["warmup_ratio"], 0.5)
            self.assertEqual(
                data["selected_epoch"],
                min(data["epochs"], key=lambda epoch: epoch["validation_loss"])[
                    "index"
                ],
            )
            rows = [
                dict(ids=[1, 2, 3, 4, 5], start=3, split="train"),
                dict(ids=[6, 7, 8, 9], start=2, split="validation"),
            ]
            lora.train(
                dict(
                    model=str(model_path),
                    device="cpu",
                    estimated_bytes=0,
                    config=dict(mode="standard", rank=2, seed=42),
                    rows=rows,
                    evaluate_adapter=str(output),
                )
            )
            self.assert_agent_loads_adapter(model_path, output, root / "qlora-agent")
            self.assertEqual(
                hashlib.sha256(
                    (model_path / "model.safetensors").read_bytes()
                ).hexdigest(),
                original,
            )


if __name__ == "__main__":
    unittest.main()
