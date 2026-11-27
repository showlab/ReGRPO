# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""SFT token-span loss mask tests."""

from __future__ import annotations

import os
from functools import lru_cache

import pytest

pytest.importorskip("torch")

from regrpo.sft.dataset import (
    LABEL_IGNORE_INDEX,
    _assistant_span,
    _chat_ids,
    build_example,
    trainable_indices,
)


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


class _DummyChatTokenizer:
    """Deterministic char-level chat tokenizer for hermetic offline mask tests."""

    pad_token_id = 0
    _ROLE_IDS = {"system": 1001, "user": 1002, "assistant": 1003}
    _TURN_START = 1004
    _TURN_END = 1005

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        return {"input_ids": [ord(ch) for ch in text]}

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ):
        ids: list[int] = []
        for turn in messages:
            ids.extend([self._ROLE_IDS[turn["role"]], self._TURN_START])
            ids.extend(ord(ch) for ch in turn["content"])
            ids.append(self._TURN_END)
        if add_generation_prompt:
            ids.extend([self._ROLE_IDS["assistant"], self._TURN_START])
        return ids if tokenize else "".join(str(token) for token in ids)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            token_ids = [tid for tid in token_ids if tid < 1000]
        return "".join(chr(tid) for tid in token_ids)


@lru_cache(maxsize=1)
def _cached_qwen_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        pytest.skip(f"transformers not installed: {exc}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        return AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"{MODEL_NAME} not cached locally offline: {exc}")


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Task: inspect the report and answer."},
        {
            "role": "assistant",
            "content": "Thought: I will use the wrong tool.\nCode:\n```py\nsearch('report')\n```",
        },
        {
            "role": "user",
            "content": "[OUTPUT OF STEP 0] -> Observation:\nError: search cannot inspect files.",
        },
        {
            "role": "assistant",
            "content": (
                "Reflection:\n"
                "- ErrorType: ToolMismatch\n"
                "- Evidence: The observation says search cannot inspect files.\n"
                "- FixPlan: Use the file inspection tool.\n"
                "Thought: I should inspect the report directly.\n"
                "Code:\n```py\ntext = inspect_file_as_text(file_path='report.pdf')\nprint(text)\n```"
            ),
        },
        {"role": "user", "content": "[OUTPUT OF STEP 1] -> Observation:\nThe answer is 42."},
        {
            "role": "assistant",
            "content": "Thought: I can answer now.\nCode:\n```py\nfinal_answer('42')\n```",
        },
    ]


def test_dummy_rot_mask_trains_only_reflection_target_span() -> None:
    tok = _DummyChatTokenizer()
    messages = _messages()
    example = build_example(messages, tok, kind="rot", max_len=2048)
    active = [idx for idx, label in enumerate(example["labels"]) if label != LABEL_IGNORE_INDEX]
    assert active
    active_ids = [example["labels"][idx] for idx in active]
    decoded = tok.decode(active_ids, skip_special_tokens=True)
    assert decoded == messages[4]["content"]

    fail_start, fail_end = _assistant_span(messages, tok, 2)
    assert all(label == LABEL_IGNORE_INDEX for label in example["labels"][fail_start:fail_end])
    final_start, final_end = _assistant_span(messages, tok, 6)
    assert all(label == LABEL_IGNORE_INDEX for label in example["labels"][final_start:final_end])


def test_dummy_clean_mask_trains_every_assistant_turn() -> None:
    tok = _DummyChatTokenizer()
    messages = _messages()
    example = build_example(messages, tok, kind="clean", max_len=2048)
    for index in trainable_indices(messages, "clean"):
        start, end = _assistant_span(messages, tok, index)
        span = example["labels"][start:end]
        assert span
        assert all(label != LABEL_IGNORE_INDEX for label in span)

    fail_start, fail_end = _assistant_span(messages, tok, 2)
    assert all(label != LABEL_IGNORE_INDEX for label in example["labels"][fail_start:fail_end])


def test_dummy_truncation_preserves_complete_rot_target_span() -> None:
    tok = _DummyChatTokenizer()
    messages = _messages()
    target_len = len(messages[4]["content"])
    max_len = target_len + 20
    example = build_example(messages, tok, kind="rot", max_len=max_len)
    assert len(example["input_ids"]) == max_len
    active_ids = [label for label in example["labels"] if label != LABEL_IGNORE_INDEX]
    assert tok.decode(active_ids, skip_special_tokens=True) == messages[4]["content"]


def test_rot_mask_trains_only_reflection_target_span() -> None:
    tok = _cached_qwen_tokenizer()
    messages = _messages()
    example = build_example(messages, tok, kind="rot", max_len=2048)
    active = [idx for idx, label in enumerate(example["labels"]) if label != LABEL_IGNORE_INDEX]
    assert active
    active_ids = [example["labels"][idx] for idx in active]
    decoded = tok.decode(active_ids, skip_special_tokens=True).rstrip("\n")
    assert decoded == messages[4]["content"]
    assert decoded.startswith("Reflection:")
    assert "Thought: I should inspect" in decoded
    assert "Code:\n```py" in decoded

    fail_start, fail_end = _assistant_span(messages, tok, 2)
    assert all(label == LABEL_IGNORE_INDEX for label in example["labels"][fail_start:fail_end])


def test_clean_mask_trains_every_assistant_turn() -> None:
    tok = _cached_qwen_tokenizer()
    messages = _messages()
    example = build_example(messages, tok, kind="clean", max_len=2048)
    for index in trainable_indices(messages, "clean"):
        start, end = _assistant_span(messages, tok, index)
        span = example["labels"][start:end]
        assert span
        assert any(label != LABEL_IGNORE_INDEX for label in span)

    fail_start, fail_end = _assistant_span(messages, tok, 2)
    assert any(label != LABEL_IGNORE_INDEX for label in example["labels"][fail_start:fail_end])


def test_qwen_prefix_invariant_for_assistant_turns() -> None:
    tok = _cached_qwen_tokenizer()
    messages = _messages()
    full = _chat_ids(tok, messages)
    for index in trainable_indices(messages, "clean"):
        prefix = _chat_ids(tok, messages[:index], add_generation_prompt=True)
        end = _chat_ids(tok, messages[: index + 1])
        assert full[: len(prefix)] == prefix
        assert full[: len(end)] == end
