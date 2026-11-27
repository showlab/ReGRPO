# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Qwen-VL conversion tests."""

from __future__ import annotations

from pathlib import Path

from regrpo.common.io import read_json, write_json
from regrpo.sft.convert_qwen_vl import build_qwen_vl_dataset, convert_record


def test_convert_rot_record_inlines_image_and_marks_reflection_target() -> None:
    record = _rot_record(0)

    out = convert_record(record, "rot")

    assert out["id"] == "rot_0"
    assert out["mask_policy"] == "rot"
    assert out["train_turn_index"] == 4
    assert out["conversations"][0] == {"from": "system", "value": "Use tools."}
    assert out["conversations"][1]["from"] == "user"
    assert "Picture 1: <img>/tmp/image.png</img>\n" in out["conversations"][1]["value"]
    assert out["conversations"][4]["value"].startswith("Reflection:")


def test_convert_clean_record_marks_clean_policy() -> None:
    out = convert_record(_clean_record(0), "clean")

    assert out["mask_policy"] == "clean"
    assert "train_turn_index" not in out
    assert out["conversations"][2]["from"] == "assistant"


def test_build_qwen_vl_dataset_mixes_and_writes_json(tmp_path: Path) -> None:
    rot_path = tmp_path / "rot.json"
    clean_path = tmp_path / "clean.json"
    out_path = tmp_path / "qwen_vl.json"
    write_json(rot_path, [_rot_record(idx) for idx in range(4)])
    write_json(clean_path, [_clean_record(idx) for idx in range(4)])

    result = build_qwen_vl_dataset(
        rot_path=rot_path,
        clean_path=clean_path,
        clean_ratio=0.5,
        seed=7,
        limit=4,
        out_path=out_path,
    )

    written = read_json(out_path)
    assert written == result
    assert len(written) == 4
    assert {item["mask_policy"] for item in written} == {"clean", "rot"}
    assert sum(item["mask_policy"] == "clean" for item in written) == 2
    assert sum(item["mask_policy"] == "rot" for item in written) == 2


def _clean_record(idx: int) -> dict:
    return {
        "id": f"clean_{idx}",
        "image": {},
        "conversations": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": f"Task {idx}"},
            {"role": "assistant", "content": f"Thought: clean {idx}"},
        ],
    }


def _rot_record(idx: int) -> dict:
    return {
        "id": f"rot_{idx}",
        "image": {"<image>": "/tmp/image.png"},
        "answer": "done",
        "conversations": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Task: inspect <image>."},
            {"role": "assistant", "content": "Thought: bad action"},
            {"role": "user", "content": "[OUTPUT OF STEP 0] -> Observation:\nError: bad action"},
            {
                "role": "assistant",
                "content": (
                    "Reflection:\n"
                    "- ErrorType: ArgInvalid\n"
                    "- Evidence: The observation says bad action.\n"
                    "- FixPlan: Use the direct final answer.\n"
                    "Thought: answer directly"
                ),
            },
        ],
        "rot_meta": {
            "src_id": f"src_{idx}",
            "step_index": 0,
            "error_type": "ArgInvalid",
            "failed_action": "Thought: bad action",
            "failed_observation": "Error: bad action",
            "reflection": {
                "error_type": "ArgInvalid",
                "evidence": "The observation says bad action.",
                "fix_plan": "Use the direct final answer.",
            },
            "corrected_action": "Thought: answer directly",
            "final_answer": "done",
        },
    }
