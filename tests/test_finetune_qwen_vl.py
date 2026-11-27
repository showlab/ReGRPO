# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Qwen-VL SFT trainer argument plumbing and image helper tests."""

from __future__ import annotations

import os
import sys
import types

import pytest

from regrpo.sft.finetune_qwen_vl import (
    DEFAULT_IMAGE_MAX_PIXELS,
    DEFAULT_IMAGE_MIN_PIXELS,
    IGNORE_TOKEN_ID,
    _is_usable_image_source,
    _parse_args,
    _qwen2vl_lora_targets,
    _qwen2vl_sft_messages,
    _split_csv_arg,
    _usable_image_paths,
    preprocess_multimodal_record,
)


def test_lora_target_mlp_and_modules_to_save_are_flag_gated() -> None:
    defaults = _parse_args(["--data", "data.json", "--model", "model", "--output-dir", "out"])

    assert defaults.lora_target_mlp is False
    assert defaults.modules_to_save is None
    assert _split_csv_arg(defaults.modules_to_save) is None
    assert _qwen2vl_lora_targets(1, include_mlp=defaults.lora_target_mlp) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
    ]

    v2 = _parse_args(
        [
            "--data",
            "data.json",
            "--model",
            "model",
            "--output-dir",
            "out",
            "--lora-target-mlp",
            "--modules-to-save",
            "wte,lm_head",
        ]
    )

    assert v2.lora_target_mlp is True
    assert _split_csv_arg(v2.modules_to_save) == ["wte", "lm_head"]
    assert _qwen2vl_lora_targets(1, include_mlp=v2.lora_target_mlp) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    ]


def test_use_images_arg_is_flag_gated() -> None:
    defaults = _parse_args(["--data", "data.json", "--model", "model", "--output-dir", "out"])
    enabled = _parse_args(
        ["--data", "data.json", "--model", "model", "--output-dir", "out", "--use-images"]
    )

    assert defaults.use_images is False
    assert enabled.use_images is True
    assert defaults.image_min_pixels == DEFAULT_IMAGE_MIN_PIXELS
    assert defaults.image_max_pixels == DEFAULT_IMAGE_MAX_PIXELS


def test_is_usable_image_source_handles_missing_empty_valid_and_urls(tmp_path) -> None:
    missing = tmp_path / "does_not_exist.jpg"
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    valid = tmp_path / "valid.jpg"
    valid.write_bytes(b"non-empty-image-bytes")

    with pytest.warns(RuntimeWarning, match="skipping missing or empty local image file"):
        assert _is_usable_image_source(str(missing)) is False
    with pytest.warns(RuntimeWarning, match="skipping missing or empty local image file"):
        assert _is_usable_image_source(str(empty)) is False

    assert _is_usable_image_source(str(valid)) is True
    assert _is_usable_image_source("http://example.test/image.jpg") is True
    assert _is_usable_image_source("https://example.test/image.png") is True
    assert _is_usable_image_source("data:image/png;base64,AAAA") is True


def test_is_usable_image_source_handles_tongagent_prefix_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    stripped_target = tmp_path / "wikiart" / "images" / "sample.jpg"
    stripped_target.parent.mkdir(parents=True, exist_ok=True)
    stripped_target.write_bytes(b"img-data")

    prefixed_target = tmp_path / "data" / "tongagent" / "chartqa" / "plot.png"
    prefixed_target.parent.mkdir(parents=True, exist_ok=True)
    prefixed_target.write_bytes(b"png-data")

    empty_fallback = tmp_path / "wikiart" / "images" / "zero.jpg"
    empty_fallback.write_bytes(b"")

    assert _is_usable_image_source("data/tongagent/wikiart/images/sample.jpg") is True
    assert _usable_image_paths(["data/tongagent/wikiart/images/sample.jpg"]) == [
        "wikiart/images/sample.jpg"
    ]

    assert _is_usable_image_source("chartqa/plot.png") is True
    assert _usable_image_paths(["chartqa/plot.png"]) == [
        os.path.join("data/tongagent", "chartqa/plot.png")
    ]

    with pytest.warns(RuntimeWarning, match="skipping missing or empty local image file"):
        assert _is_usable_image_source("data/tongagent/wikiart/images/zero.jpg") is False


def test_qwen2vl_sft_messages_inject_image_pixel_caps(tmp_path) -> None:
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"fake")
    record = {
        "image": str(image_path),
        "conversations": [{"from": "user", "value": f"Task <img>{image_path}</img>"}],
    }

    messages, _ = _qwen2vl_sft_messages(record, image_min_pixels=1232, image_max_pixels=4564)

    assert messages[1]["content"][0] == {
        "type": "image",
        "image": str(image_path),
        "min_pixels": 1232,
        "max_pixels": 4564,
    }


def test_multimodal_preprocess_uses_pixels_and_masks_train_turn(monkeypatch, tmp_path) -> None:
    torch = pytest.importorskip("torch")
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"not a real image; process_vision_info is monkeypatched")

    def fake_process_vision_info(messages):
        image_items = [
            item
            for message in messages
            if isinstance(message.get("content"), list)
            for item in message["content"]
            if item.get("type") == "image"
        ]
        assert image_items == [
            {
                "type": "image",
                "image": str(image_path),
                "min_pixels": DEFAULT_IMAGE_MIN_PIXELS,
                "max_pixels": DEFAULT_IMAGE_MAX_PIXELS,
            }
        ]
        return ["fake-image"], None

    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        types.SimpleNamespace(process_vision_info=fake_process_vision_info),
    )
    processor = _FakeProcessor(torch)
    record = {
        "id": "rot_img",
        "image": {"<image>": str(image_path)},
        "mask_policy": "rot",
        "train_turn_index": 4,
        "conversations": [
            {"from": "system", "value": "Use tools."},
            {"from": "user", "value": f"Task. Picture 1: <img>{image_path}</img>\n"},
            {"from": "assistant", "value": "Thought: old"},
            {"from": "user", "value": "Observation: old failed"},
            {"from": "assistant", "value": "Reflection: target\nThought: fixed"},
        ],
    }

    item = preprocess_multimodal_record(record, processor, max_len=512)

    assert tuple(item["pixel_values"].shape) == (2, 3)
    assert item["image_grid_thw"].tolist() == [[1, 1, 2]]
    target_ids = processor.tokenizer("Reflection: target\nThought: fixed").input_ids
    old_ids = processor.tokenizer("Thought: old").input_ids
    trained = [int(token) for token in item["labels"].tolist() if int(token) != IGNORE_TOKEN_ID]
    assert trained == target_ids
    assert old_ids != trained


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        return types.SimpleNamespace(input_ids=[ord(char) for char in text])


class _FakeProcessor:
    def __init__(self, torch_module):
        self.tokenizer = _FakeTokenizer()
        self._torch = torch_module

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = False):
        del tokenize, add_generation_prompt
        parts = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content_text = "".join(
                    "<image>" if item.get("type") == "image" else item.get("text", "")
                    for item in content
                )
            else:
                content_text = str(content)
            parts.append(f"{message['role']}\n{content_text}")
        return "\n".join(parts)

    def __call__(self, text, images=None, videos=None, padding=False, return_tensors=None):
        del videos, padding, return_tensors
        assert images == ["fake-image"]
        ids = self.tokenizer(text[0]).input_ids
        return {
            "input_ids": self._torch.tensor([ids], dtype=self._torch.long),
            "attention_mask": self._torch.ones((1, len(ids)), dtype=self._torch.long),
            "pixel_values": self._torch.ones((2, 3), dtype=self._torch.float32),
            "image_grid_thw": self._torch.tensor([[1, 1, 2]], dtype=self._torch.long),
        }
