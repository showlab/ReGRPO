# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""SFT dataset utility tests."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")

from regrpo.common.io import write_json
from regrpo.sft.dataset import LABEL_IGNORE_INDEX, build_example, collate, load_sft_records


class DummyTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for turn in messages:
            ids.extend([self._role_id(turn["role"]), 10])
            ids.extend(ord(ch) for ch in turn["content"])
            ids.append(11)
        if add_generation_prompt:
            ids.extend([self._role_id("assistant"), 10])
        return ids if tokenize else "".join(str(token) for token in ids)

    def _role_id(self, role):
        return {"system": 1, "user": 2, "assistant": 3}[role]


def test_load_sft_records_mixes_clean_and_rot_with_ratio_and_limit(tmp_path: Path) -> None:
    clean_path = tmp_path / "clean.json"
    rot_path = tmp_path / "rot.json"
    write_json(clean_path, [_clean_record(idx) for idx in range(8)])
    write_json(rot_path, [_rot_record(idx) for idx in range(8)])

    records = load_sft_records(clean_path, rot_path, clean_ratio=0.5, seed=13, limit=6)

    kinds = [kind for _, kind in records]
    assert len(records) == 6
    assert kinds.count("clean") == 3
    assert kinds.count("rot") == 3


def test_collate_right_pads_inputs_masks_and_labels() -> None:
    batch = [
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [LABEL_IGNORE_INDEX, 2]},
        {"input_ids": [3], "attention_mask": [1], "labels": [3]},
    ]

    out = collate(batch, pad_id=0)

    assert out["input_ids"].tolist() == [[1, 2], [3, 0]]
    assert out["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert out["labels"].tolist() == [[LABEL_IGNORE_INDEX, 2], [3, LABEL_IGNORE_INDEX]]


def test_build_example_returns_equal_length_fields() -> None:
    tok = DummyTokenizer()
    example = build_example(_clean_record(0)["conversations"], tok, kind="clean", max_len=128)

    assert len(example["input_ids"]) == len(example["attention_mask"]) == len(example["labels"])
    assert any(label != LABEL_IGNORE_INDEX for label in example["labels"])


def _clean_record(idx: int) -> dict:
    return {
        "id": f"clean_{idx}",
        "conversations": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Task"},
            {"role": "assistant", "content": f"Thought: clean {idx}\nCode:\n```py\nprint(1)\n```"},
        ],
    }


def _rot_record(idx: int) -> dict:
    return {
        "id": f"rot_{idx}",
        "image": {},
        "answer": "done",
        "conversations": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Task"},
            {"role": "assistant", "content": "Thought: bad\nCode:\n```py\nprint('bad')\n```"},
            {
                "role": "user",
                "content": "[OUTPUT OF STEP 0] -> Observation:\nError: bad path failed",
            },
            {
                "role": "assistant",
                "content": (
                    "Reflection:\n"
                    "- ErrorType: ArgInvalid\n"
                    "- Evidence: The observation says bad path failed.\n"
                    "- FixPlan: Use the direct final answer.\n"
                    "Thought: answer directly\n"
                    "Code:\n```py\nfinal_answer('done')\n```"
                ),
            },
        ],
        "rot_meta": {
            "src_id": f"src_{idx}",
            "step_index": 0,
            "error_type": "ArgInvalid",
            "failed_action": "Thought: bad\nCode:\n```py\nprint('bad')\n```",
            "failed_observation": "Error: bad path failed",
            "reflection": {
                "error_type": "ArgInvalid",
                "evidence": "The observation says bad path failed.",
                "fix_plan": "Use the direct final answer.",
            },
            "corrected_action": "Thought: answer directly\nCode:\n```py\nfinal_answer('done')\n```",
            "final_answer": "done",
        },
    }
