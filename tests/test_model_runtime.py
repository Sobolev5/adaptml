import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from model_runtime import inspect_folder, resolve_folder


class ModelValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.config = {
            "model_type": "gpt_neox",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "vocab_size": 64,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self):
        (self.folder / "config.json").write_text(json.dumps(self.config))

    def test_non_text_architectures_rejected_before_weight_loading(self):
        for architecture in ("vit", "videomae", "whisper"):
            with self.subTest(architecture=architecture):
                self.config = {"model_type": architecture}
                self.write_config()
                (self.folder / "model.safetensors").touch()
                with self.assertRaisesRegex(ValueError, "text-generation"):
                    inspect_folder(self.folder)

    def test_diffusion_pipeline_rejected(self):
        self.write_config()
        (self.folder / "model_index.json").write_text(
            json.dumps({"_class_name": "StableDiffusionPipeline"})
        )
        with self.assertRaisesRegex(ValueError, "diffusion pipelines"):
            inspect_folder(self.folder)

    def test_multimodal_rejected_before_weights(self):
        self.config["vision_config"] = {}
        self.write_config()
        with self.assertRaisesRegex(ValueError, "image or audio"):
            inspect_folder(self.folder)

    def test_occ_qwen35_rejected_before_weight_allocation(self):
        self.config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"model_type": "qwen3_5_text", "head_dim": 256},
            "vision_config": {},
        }
        self.write_config()
        with self.assertRaisesRegex(ValueError, "image or audio"):
            inspect_folder(self.folder)

    def test_quantized_rejected(self):
        self.config["quantization_config"] = {"quant_method": "gptq"}
        self.write_config()
        with self.assertRaisesRegex(ValueError, "unquantized"):
            inspect_folder(self.folder)

    def test_missing_weights_does_not_report_ready(self):
        self.write_config()
        with self.assertRaisesRegex(ValueError, "Missing model.safetensors"):
            inspect_folder(self.folder)

    def test_shards_outside_folder_rejected(self):
        self.write_config()
        (self.folder / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "../other.safetensors"}})
        )
        with self.assertRaisesRegex(ValueError, "must be in the model folder"):
            inspect_folder(self.folder)

    def test_repository_parent_resolves_downloaded_revision(self):
        revision = self.folder / ("a" * 40)
        revision.mkdir()
        (revision / "config.json").write_text("{}")
        self.assertEqual(resolve_folder(self.folder), revision.resolve())

    def test_multiple_revisions_use_download_marker(self):
        for name in ("a" * 40, "b" * 40):
            revision = self.folder / name
            revision.mkdir()
            (revision / "config.json").write_text("{}")
        (self.folder / "adaptml-model.json").write_text(
            json.dumps({"revision": "b" * 40})
        )
        self.assertEqual(
            resolve_folder(self.folder), (self.folder / ("b" * 40)).resolve()
        )

    def test_ambiguous_revisions_require_selection(self):
        for name in ("one", "two"):
            revision = self.folder / name
            revision.mkdir()
            (revision / "config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Multiple model versions"):
            resolve_folder(self.folder)

    def test_marker_cannot_escape_repository(self):
        with tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "config.json").write_text("{}")
            (self.folder / "adaptml-model.json").write_text(
                json.dumps({"revision": outside})
            )
            with self.assertRaisesRegex(ValueError, "No config.json"):
                resolve_folder(self.folder)

    def test_empty_repository_is_not_a_model(self):
        with self.assertRaisesRegex(ValueError, "No config.json"):
            resolve_folder(self.folder)


if __name__ == "__main__":
    unittest.main()
