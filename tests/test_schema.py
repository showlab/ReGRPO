# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""RoT schema tests."""

from __future__ import annotations

from copy import deepcopy

from regrpo.common.schema import (
    ErrorType,
    Reflection,
    RotMeta,
    RotRecord,
    evidence_grounded,
    validate_rot_record,
)


def _valid_record() -> RotRecord:
    corrected = "Thought: retry\nCode:\n```py\nfinal_answer('done')\n```"
    return RotRecord(
        id="src_rot",
        image={},
        answer="done",
        conversations=[
            {"role": "system", "content": "tools"},
            {"role": "user", "content": "Task: find the result"},
            {"role": "assistant", "content": "Thought: bad\nCode:\n```py\nprint('bad')\n```"},
            {
                "role": "user",
                "content": "[OUTPUT OF STEP 0] -> Observation:\nError: file missing page 9",
            },
            {"role": "assistant", "content": corrected},
        ],
        rot_meta=RotMeta(
            src_id="src",
            step_index=0,
            error_type=ErrorType.ARG_INVALID,
            failed_action="Thought: bad\nCode:\n```py\nprint('bad')\n```",
            failed_observation="Error: file missing page 9",
            reflection=Reflection(
                error_type=ErrorType.ARG_INVALID,
                evidence="The observation reports file missing page 9.",
                fix_plan="Use the available page index.",
            ),
            corrected_action=corrected,
            final_answer="done",
        ),
    )


def test_validate_rot_record_accepts_valid_record() -> None:
    assert validate_rot_record(_valid_record()) == []


def test_label_leak_is_rejected() -> None:
    rec = _valid_record().to_dict()
    leaked = rec["rot_meta"]["corrected_action"]
    rec["conversations"][1]["content"] += "\n" + leaked
    problems = validate_rot_record(rec)
    assert any("corrected_action leaks" in problem for problem in problems)


def test_grounding_rejects_generic_evidence() -> None:
    assert not evidence_grounded("The tool failed.", "Error: file missing page 9")
    rec = _valid_record().to_dict()
    rec["rot_meta"]["reflection"]["evidence"] = "The tool failed."
    problems = validate_rot_record(rec)
    assert any("not grounded" in problem for problem in problems)


def test_grounding_accepts_observation_token() -> None:
    assert evidence_grounded("The observation says missing page 9.", "Error: file missing page 9")


def test_to_dict_from_dict_round_trip() -> None:
    rec = _valid_record()
    restored = RotRecord.from_dict(deepcopy(rec.to_dict()))
    assert restored.to_dict() == rec.to_dict()
