"""YuE2 depth is read from the checkpoint: 28-layer 3B and 38-layer 4.6B, never silent drop."""
import importlib.util
import os
import sys
import tempfile
import types
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _stub_ostris_mixin():
    """Avoid toolkit/__init__.py (huggingface_hub) for this unit test."""
    if "toolkit.models.v2._mixin" in sys.modules:
        return
    for name in ("toolkit", "toolkit.models", "toolkit.models.v2"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
    mixin = types.ModuleType("toolkit.models.v2._mixin")
    mixin.OstrisModelMixin = type("OstrisModelMixin", (), {})
    sys.modules["toolkit.models.v2._mixin"] = mixin


def _load_yue2_src_model():
    # Import the backbone file directly so audio_models/__init__.py does not pull ACE-Step.
    _stub_ostris_mixin()
    path = os.path.join(ROOT, "extensions_built_in", "audio_models", "yue2", "src", "model.py")
    spec = importlib.util.spec_from_file_location("yue2_src_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["yue2_src_model"] = mod
    spec.loader.exec_module(mod)
    return mod


_yue2 = _load_yue2_src_model()
YuE2Config = _yue2.YuE2Config
YuE2Model = _yue2.YuE2Model
_infer_yue2_config = _yue2._infer_yue2_config
merge_nar_lora = _yue2.merge_nar_lora


def _sd_for_infer(n_layers, hidden=2048, vocab=184704, heads=16, kv=8, head_dim=128, intermediate=6144):
    """Shapes only (meta tensors) so a 38-layer pass does not allocate the real weights."""
    inner = heads * head_dim
    kv_dim = kv * head_dim
    qkv = torch.empty(inner + 2 * kv_dim, hidden, device="meta")
    sd = {
        "model.embed_tokens.weight": torch.empty(vocab, hidden, device="meta"),
        "model.layers.0.self_attn.q_norm.weight": torch.empty(head_dim, device="meta"),
        "model.layers.0.self_attn.qkv_proj.weight": qkv,
        "model.layers.0.mlp.gate_up_proj.weight": torch.empty(intermediate * 2, hidden, device="meta"),
    }
    for i in range(n_layers):
        sd[f"model.layers.{i}.input_layernorm.weight"] = torch.empty(hidden, device="meta")
    return sd


def _tiny_cfg(n_layers=3):
    return YuE2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=8,
    )


def _to_comfy(model: YuE2Model) -> dict:
    sd = {}
    for key, value in model.state_dict().items():
        if key.startswith("ar."):
            sd["text_encoders." + key[len("ar.") :]] = value
        elif key.startswith("nar."):
            sd["model.diffusion_model." + key[len("nar.") :]] = value
    return sd


class Yue2ConfigInferTest(unittest.TestCase):
    def test_infer_28_and_38(self):
        for n in (28, 38):
            ar = _sd_for_infer(n)
            nar = _sd_for_infer(n)
            # NAR has no embed_tokens; layer count still comes from model.layers.*
            nar.pop("model.embed_tokens.weight", None)
            cfg = _infer_yue2_config(ar, nar)
            self.assertEqual(cfg.num_hidden_layers, n)
            self.assertEqual(cfg.hidden_size, 2048)
            self.assertEqual(cfg.intermediate_size, 6144)
            self.assertEqual(cfg.num_attention_heads, 16)
            self.assertEqual(cfg.num_key_value_heads, 8)
            self.assertEqual(cfg.head_dim, 128)
            self.assertEqual(cfg.vocab_size, 184704)

    def test_ar_nar_depth_mismatch_raises(self):
        ar = _sd_for_infer(28)
        nar = _sd_for_infer(38)
        with self.assertRaisesRegex(ValueError, r"AR has 28 layers, NAR has 38"):
            _infer_yue2_config(ar, nar)

    def test_tiny_model_builds_requested_depth(self):
        model = YuE2Model(_tiny_cfg(3))
        self.assertEqual(len(model.ar.model.layers), 3)
        self.assertEqual(len(model.nar.model.layers), 3)
        self.assertEqual(model.cfg.hidden_size, 32)

    def test_leftover_layer_keys_raise(self):
        model = YuE2Model(_tiny_cfg(2))
        sd = _to_comfy(model)
        sd["text_encoders.model.layers.0.not_a_real_param"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, r"leftover layer keys"):
            YuE2Model.load_from_state_dict(sd, dtype=torch.float32)

    def test_matching_tiny_checkpoint_loads(self):
        src = YuE2Model(_tiny_cfg(2))
        loaded = YuE2Model.load_from_state_dict(_to_comfy(src), dtype=torch.float32)
        self.assertEqual(len(loaded.ar.model.layers), 2)
        self.assertEqual(len(loaded.nar.model.layers), 2)
        self.assertEqual(loaded.cfg.num_hidden_layers, 2)

    def test_nar_lora_layer_count_mismatch_raises(self):
        model = YuE2Model(_tiny_cfg(3))
        # 14 tensors per layer; a 2-layer adapter cannot merge onto 3 NAR layers
        ck = {"lora": [torch.zeros(2, 2) for _ in range(14 * 2)]}
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
            path = handle.name
        try:
            torch.save(ck, path)
            with self.assertRaisesRegex(ValueError, r"adapter has 2 layers, loaded NAR has 3"):
                merge_nar_lora(model, path)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
