# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Hermetic Qwen-VL trainer import, config, and helper tests."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest


CONFIGS_DIR = Path(__file__).resolve().parents[1] / "regrpo" / "configs"
CURATED_CONFIGS = (
    "data_rot.yaml",
    "sft_smoke.yaml",
    "sft_full.yaml",
    "regrpo_smoke.yaml",
    "regrpo_full.yaml",
    "regrpo_vl_full.yaml",
    "regrpo_vl_stab.yaml",
)
OPTIONAL_CURATED_CONFIGS = ("regrpo_vl_verifier.yaml",)
PATH_CONFIG_KEYS = (
    "data",
    "input_path",
    "output_path",
    "checkpoint_path",
    "clean_path",
    "rot_path",
    "output_dir",
    "init_adapter",
)
ALLOWED_ENV_VARS = {"OPENAI_API_KEY", "OPENAI_BASE_URL", "REGRPO_TEACHER_MODEL"}
ABS_UNIX_PATH_RE = re.compile(r"(?:^|[\s:'\"])/(?:mnt|Users|home|root|scratch)/")
ENV_VAR_RE = re.compile(r"\b([A-Z][A-Z0-9_]*(?:_KEY|_URL|_ENDPOINT|_AUTH|_TOKEN|_SECRET))\b")


def test_qwen_vl_trainer_import_is_lazy() -> None:
    before = set(sys.modules)

    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    loaded = set(sys.modules) - before
    assert "torch" not in loaded
    assert "qwen_vl_utils" not in loaded
    assert hasattr(trainer_qwen_vl, "QwenVLReGRPOTrainer")


def test_tail_span_slices_map_token_boundaries_to_shifted_logprobs() -> None:
    from regrpo.rl.trainer_qwen_vl import _tail_span_slices

    reflection_slice, action_slice = _tail_span_slices(
        prefix_len=4,
        reflection_end=7,
        action_end=10,
        offset=2,
    )

    assert reflection_slice == slice(1, 4)
    assert action_slice == slice(4, 7)


def test_tail_bounds_ignore_expanded_vision_tokens_before_scored_text() -> None:
    from regrpo.rl.trainer_qwen_vl import _tail_scored_token_bounds

    prefix_len, reflection_end, action_end = _tail_scored_token_bounds(
        total_tokens=20,
        reflection_tokens=3,
        action_tokens=2,
        end_tokens=1,
    )

    assert (prefix_len, reflection_end, action_end) == (14, 17, 19)


def test_qwen_vl_trainer_loads_init_adapter_for_policy_and_ref(monkeypatch) -> None:
    calls = _install_fake_qwen_vl_training_modules(monkeypatch)

    from regrpo.rl.trainer_qwen_vl import QwenVLReGRPOTrainer

    trainer = QwenVLReGRPOTrainer(
        model_name="base",
        device="cpu",
        init_adapter="/tmp/sft_adapter",
    )

    assert trainer.policy.name == "peft(policy_base)"
    assert trainer.ref.name == "peft(ref_base)"
    assert calls["get_peft_model"] == []
    assert calls["peft"] == [
        ("policy_base", "/tmp/sft_adapter", True),
        ("ref_base", "/tmp/sft_adapter", False),
    ]


def test_qwen_vl_trainer_without_init_adapter_uses_fresh_lora(monkeypatch) -> None:
    calls = _install_fake_qwen_vl_training_modules(monkeypatch)

    from regrpo.rl.trainer_qwen_vl import QwenVLReGRPOTrainer

    trainer = QwenVLReGRPOTrainer(
        model_name="base",
        device="cpu",
        init_adapter=None,
    )

    assert trainer.policy.name == "fresh_lora(policy_base)"
    assert trainer.ref.name == "ref_base"
    assert calls["get_peft_model"] == ["policy_base"]
    assert calls["peft"] == []


def test_qwen_vl_trainer_configures_policy_gradient_checkpointing(monkeypatch) -> None:
    _install_fake_qwen_vl_training_modules(monkeypatch)

    from regrpo.rl.trainer_qwen_vl import QwenVLReGRPOTrainer

    default_trainer = QwenVLReGRPOTrainer(
        model_name="base",
        device="cpu",
        init_adapter="/tmp/sft_adapter",
    )

    assert default_trainer.policy.gradient_checkpointing_calls == [
        {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    ]
    assert default_trainer.policy.input_require_grads_calls == 1
    assert default_trainer.policy.config.use_cache is False
    assert default_trainer.policy.base_model.config.use_cache is False
    assert default_trainer.ref.gradient_checkpointing_calls == []
    assert default_trainer.ref.input_require_grads_calls == 0

    _install_fake_qwen_vl_training_modules(monkeypatch)
    disabled_trainer = QwenVLReGRPOTrainer(
        model_name="base",
        device="cpu",
        gradient_checkpointing=False,
    )

    assert disabled_trainer.policy.gradient_checkpointing_calls == []
    assert disabled_trainer.policy.input_require_grads_calls == 0
    assert disabled_trainer.policy.config.use_cache is True
    assert disabled_trainer.policy.base_model.config.use_cache is True


def test_qwen_vl_main_plumbs_init_adapter_from_config(monkeypatch) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    captured = {}

    class FakeTrainer:
        def __init__(self, **kwargs) -> None:
            captured["kwargs"] = kwargs

        def fit(self, records, max_steps):
            captured["fit"] = (records, max_steps)

    config = {
        "data": "records.json",
        "max_steps": 3,
        "seed": 13,
        "model_name": "base",
        "init_adapter": "/tmp/sft_adapter",
    }
    monkeypatch.setattr(
        trainer_qwen_vl,
        "_parse_args",
        lambda: types.SimpleNamespace(config="config.yaml", data=None, max_steps=None),
    )
    monkeypatch.setattr(trainer_qwen_vl, "_load_config", lambda path: dict(config))
    monkeypatch.setattr(trainer_qwen_vl, "read_json", lambda path: [{"id": "record"}])
    monkeypatch.setattr(trainer_qwen_vl, "QwenVLReGRPOTrainer", FakeTrainer)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(manual_seed=lambda seed: captured.setdefault("seed", seed)),
    )

    trainer_qwen_vl.main()

    assert captured["kwargs"]["init_adapter"] == "/tmp/sft_adapter"
    assert captured["kwargs"]["gradient_checkpointing"] is True
    assert captured["kwargs"]["length_normalize"] is False
    assert captured["kwargs"]["advantage_normalize"] is False
    assert captured["kwargs"]["advantage_clip"] is None
    assert captured["kwargs"]["advantage_estimator"] == "group_mean"
    assert captured["kwargs"]["grad_clip_norm"] is None
    assert captured["kwargs"]["warmup_steps"] == 0
    assert captured["fit"] == ([{"id": "record"}], 3)


def test_qwen_vl_main_plumbs_length_normalize_from_config(monkeypatch) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    captured = {}

    class FakeTrainer:
        def __init__(self, **kwargs) -> None:
            captured["kwargs"] = kwargs

        def fit(self, records, max_steps):
            captured["fit"] = (records, max_steps)

    config = {
        "data": "records.json",
        "max_steps": 3,
        "seed": 13,
        "model_name": "base",
        "length_normalize": True,
    }
    monkeypatch.setattr(
        trainer_qwen_vl,
        "_parse_args",
        lambda: types.SimpleNamespace(config="config.yaml", data=None, max_steps=None),
    )
    monkeypatch.setattr(trainer_qwen_vl, "_load_config", lambda path: dict(config))
    monkeypatch.setattr(trainer_qwen_vl, "read_json", lambda path: [{"id": "record"}])
    monkeypatch.setattr(trainer_qwen_vl, "QwenVLReGRPOTrainer", FakeTrainer)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(manual_seed=lambda seed: captured.setdefault("seed", seed)),
    )

    trainer_qwen_vl.main()

    assert captured["kwargs"]["length_normalize"] is True


def test_qwen_vl_main_plumbs_stability_keys_from_config(monkeypatch) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    captured = {}

    class FakeTrainer:
        def __init__(self, **kwargs) -> None:
            captured["kwargs"] = kwargs

        def fit(self, records, max_steps):
            captured["fit"] = (records, max_steps)

    config = {
        "data": "records.json",
        "max_steps": 3,
        "seed": 13,
        "model_name": "base",
        "length_normalize": True,
        "advantage_normalize": True,
        "advantage_clip": 1.0,
        "advantage_estimator": "rloo",
        "grad_clip_norm": 1.0,
        "warmup_steps": 10,
    }
    monkeypatch.setattr(
        trainer_qwen_vl,
        "_parse_args",
        lambda: types.SimpleNamespace(config="config.yaml", data=None, max_steps=None),
    )
    monkeypatch.setattr(trainer_qwen_vl, "_load_config", lambda path: dict(config))
    monkeypatch.setattr(trainer_qwen_vl, "read_json", lambda path: [{"id": "record"}])
    monkeypatch.setattr(trainer_qwen_vl, "QwenVLReGRPOTrainer", FakeTrainer)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(manual_seed=lambda seed: captured.setdefault("seed", seed)),
    )

    trainer_qwen_vl.main()

    assert captured["kwargs"]["length_normalize"] is True
    assert captured["kwargs"]["advantage_normalize"] is True
    assert captured["kwargs"]["advantage_clip"] == 1.0
    assert captured["kwargs"]["advantage_estimator"] == "rloo"
    assert captured["kwargs"]["grad_clip_norm"] == 1.0
    assert captured["kwargs"]["warmup_steps"] == 10


def test_qwen_vl_main_plumbs_image_pixel_caps_from_config(monkeypatch) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    captured = {}

    class FakeTrainer:
        def __init__(self, **kwargs) -> None:
            captured["kwargs"] = kwargs

        def fit(self, records, max_steps):
            captured["fit"] = (records, max_steps)

    config = {
        "data": "records.json",
        "max_steps": 3,
        "seed": 13,
        "model_name": "base",
        "image_min_pixels": 1232,
        "image_max_pixels": 4564,
    }
    monkeypatch.setattr(
        trainer_qwen_vl,
        "_parse_args",
        lambda: types.SimpleNamespace(config="config.yaml", data=None, max_steps=None),
    )
    monkeypatch.setattr(trainer_qwen_vl, "_load_config", lambda path: dict(config))
    monkeypatch.setattr(trainer_qwen_vl, "read_json", lambda path: [{"id": "record"}])
    monkeypatch.setattr(trainer_qwen_vl, "QwenVLReGRPOTrainer", FakeTrainer)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(manual_seed=lambda seed: captured.setdefault("seed", seed)),
    )

    trainer_qwen_vl.main()

    assert captured["kwargs"]["image_min_pixels"] == 1232
    assert captured["kwargs"]["image_max_pixels"] == 4564


def test_all_curated_yaml_configs_are_valid_and_portable() -> None:
    pytest.importorskip("yaml")
    from regrpo.rl.trainer_qwen_vl import _load_config

    for name in CURATED_CONFIGS:
        assert (CONFIGS_DIR / name).is_file(), f"missing curated config: {name}"

    yaml_paths = sorted(CONFIGS_DIR.glob("*.yaml"))
    assert yaml_paths
    for path in yaml_paths:
        raw = path.read_text(encoding="utf-8")
        assert not ABS_UNIX_PATH_RE.search(raw), f"absolute host path in {path.name}"
        assert "http://" not in raw and "https://" not in raw, f"hardcoded URL in {path.name}"
        found_env_vars = set(ENV_VAR_RE.findall(raw))
        assert found_env_vars <= ALLOWED_ENV_VARS, (
            f"unexpected env var(s) {found_env_vars - ALLOWED_ENV_VARS} in {path.name}"
        )

        cfg = _load_config(path)
        assert isinstance(cfg, dict) and cfg
        for key in PATH_CONFIG_KEYS:
            value = cfg.get(key)
            if isinstance(value, str) and value:
                assert not Path(value).is_absolute(), f"{path.name}:{key} must be relative"
                assert not value.startswith("~"), f"{path.name}:{key} must not expand home"


def test_curated_data_and_sft_configs() -> None:
    pytest.importorskip("yaml")
    from regrpo.rl.trainer_qwen_vl import _load_config

    data_cfg = _load_config(CONFIGS_DIR / "data_rot.yaml")
    assert data_cfg["teacher"]["model"] == "gpt-4o"
    assert set(data_cfg["teacher"]) == {"model"}
    dist = data_cfg["error_type_distribution"]
    assert pytest.approx(sum(dist.values()), abs=1e-6) == 1.0

    sft_smoke = _load_config(CONFIGS_DIR / "sft_smoke.yaml")
    assert sft_smoke["clean_path"] == "samples/mat_train.sample.json"
    assert sft_smoke["rot_path"] == "samples/rot_train.sample.json"
    assert sft_smoke["device"] == "cpu"

    sft_full = _load_config(CONFIGS_DIR / "sft_full.yaml")
    assert sft_full["clean_path"] == "dataset/mat_train.json"
    assert sft_full["rot_path"] == "dataset/rot_train.json"


def test_curated_regrpo_rl_configs() -> None:
    pytest.importorskip("yaml")
    from regrpo.rl.trainer_qwen_vl import _load_config

    smoke = _load_config(CONFIGS_DIR / "regrpo_smoke.yaml")
    assert smoke["data"] == "samples/rot_train.sample.json"
    assert smoke["device"] == "cpu"
    assert smoke["group_size"] == 5

    full = _load_config(CONFIGS_DIR / "regrpo_full.yaml")
    assert full["data"] == "dataset/rot_train.json"
    assert full["group_size"] == 5

    vl_full = _load_config(CONFIGS_DIR / "regrpo_vl_full.yaml")
    assert vl_full["init_adapter"] == "./checkpoints/regrpo_vision_sft"
    assert vl_full["output_dir"] == "./checkpoints/regrpo_vision_rl"
    assert "length_normalize" not in vl_full
    assert "advantage_normalize" not in vl_full

    vl_stab = _load_config(CONFIGS_DIR / "regrpo_vl_stab.yaml")
    assert vl_stab["init_adapter"] == "./checkpoints/regrpo_vision_sft"
    assert vl_stab["data"] == "dataset/rot_train.json"
    assert vl_stab["beta"] == 0.3
    assert vl_stab["lr"] == 1.0e-6
    assert vl_stab["max_steps"] == 250
    assert vl_stab["length_normalize"] is True
    assert vl_stab["advantage_estimator"] == "group_mean"
    assert vl_stab["advantage_normalize"] is True
    assert vl_stab["advantage_clip"] == 1.0
    assert vl_stab["grad_clip_norm"] == 1.0
    assert vl_stab["warmup_steps"] == 10

    verifier_path = CONFIGS_DIR / "regrpo_vl_verifier.yaml"
    if verifier_path.is_file():
        vl_verifier = _load_config(verifier_path)
        assert vl_verifier["init_adapter"] == "./checkpoints/regrpo_vision_sft"
        assert vl_verifier["lambda_val"] == 0.3
        assert vl_verifier["length_normalize"] is True
        assert vl_verifier["advantage_normalize"] is True
        assert vl_verifier["advantage_clip"] == 1.0


def test_qwen_vl_messages_inject_image_pixel_caps(tmp_path) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"fake")
    record = {
        "image": str(image_path),
        "conversations": [{"from": "user", "value": "Task"}],
    }

    messages = trainer_qwen_vl._qwen_vl_messages(
        record,
        [{"role": "user", "content": "Task"}],
        image_min_pixels=1232,
        image_max_pixels=4564,
    )

    assert messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": str(image_path),
                    "min_pixels": 1232,
                    "max_pixels": 4564,
                },
                {"type": "text", "text": "Task"},
            ],
        }
    ]


def test_qwen_vl_image_helpers_drop_missing_and_empty_local_paths(tmp_path) -> None:
    import regrpo.rl.trainer_qwen_vl as trainer_qwen_vl

    missing_path = str(tmp_path / "missing.jpg")
    empty_path = tmp_path / "empty.jpg"
    empty_path.write_bytes(b"")
    record = {
        "image": missing_path,
        "rot_meta": {"image": str(empty_path), "images": [missing_path, str(empty_path)]},
    }
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": missing_path},
                {"type": "image", "image": str(empty_path)},
            ],
        }
    ]

    trainer_qwen_vl._MISSING_IMAGE_WARNING_EMITTED = False
    trainer_qwen_vl._SKIPPED_MISSING_IMAGES = 0

    with pytest.warns(RuntimeWarning, match="skipping missing or empty local image files"):
        assert trainer_qwen_vl._record_image_paths(record) == []
    assert trainer_qwen_vl._record_image_paths_from_messages(messages) == []
    assert trainer_qwen_vl._qwen_vl_messages(record, [{"role": "user", "content": "Task"}]) == [
        {"role": "user", "content": "Task"}
    ]


def _install_fake_qwen_vl_training_modules(monkeypatch) -> dict[str, list]:
    calls = {"get_peft_model": [], "peft": []}

    class FakeConfig:
        def __init__(self) -> None:
            self.use_cache = True

    class FakeParam:
        def __init__(self) -> None:
            self.requires_grad = True

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class FakeModel:
        def __init__(self, name: str, base_model=None) -> None:
            self.name = name
            self.base_model = base_model
            self.config = FakeConfig()
            self.params = [FakeParam()]
            self.training = False
            self.gradient_checkpointing_calls = []
            self.input_require_grads_calls = 0

        def to(self, device):
            self.device = device
            return self

        def train(self):
            self.training = True
            return self

        def eval(self):
            self.training = False
            return self

        def parameters(self):
            return self.params

        def save_pretrained(self, output_dir):
            self.output_dir = output_dir

        def gradient_checkpointing_enable(self, **kwargs):
            self.gradient_checkpointing_calls.append(kwargs)

        def enable_input_require_grads(self):
            self.input_require_grads_calls += 1

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_name):
            return cls()

        def save_pretrained(self, output_dir):
            self.output_dir = output_dir

    class FakeQwen:
        load_count = 0

        @classmethod
        def from_pretrained(cls, model_name, torch_dtype="auto"):
            cls.load_count += 1
            role = "policy" if cls.load_count == 1 else "ref"
            return FakeModel(f"{role}_{model_name}")

    class FakeLoraConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, model, adapter_path, is_trainable=False):
            calls["peft"].append((model.name, adapter_path, is_trainable))
            return FakeModel(f"peft({model.name})", base_model=model)

    def fake_get_peft_model(model, config):
        calls["get_peft_model"].append(model.name)
        return FakeModel(f"fresh_lora({model.name})", base_model=model)

    fake_torch = types.SimpleNamespace(
        device=lambda value: value,
        optim=types.SimpleNamespace(AdamW=lambda params, lr: ("adamw", list(params), lr)),
    )
    fake_peft = types.SimpleNamespace(
        LoraConfig=FakeLoraConfig,
        PeftModel=FakePeftModel,
        get_peft_model=fake_get_peft_model,
    )
    fake_transformers = types.SimpleNamespace(
        AutoProcessor=FakeProcessor,
        Qwen2VLForConditionalGeneration=FakeQwen,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return calls
