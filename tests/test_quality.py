# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Generation quality tests."""

from __future__ import annotations

from regrpo.common.schema import ErrorType, has_label_leak, validate_rot_record
from regrpo.common.trajectory import Step, ToolCall, Trajectory
from regrpo.data.quality import assemble_rot_record, check_generation


def _gen() -> dict:
    return {
        "failed_action": (
            "Thought: I will read the wrong page of the file.\n\n"
            "Code:\n```py\n"
            'text = inspect_file_as_text(file_path="missing.pdf")\n'
            "print(text)\n"
            "```"
        ),
        "failed_observation": "Error: file missing.pdf was not found.",
        "reflection": {
            "error_type": "ArgInvalid",
            "evidence": "The observation says missing.pdf was not found.",
            "fix_plan": "Use the provided PDF path from the task.",
        },
    }


def _traj() -> tuple[Trajectory, Step]:
    step0 = Step(
        index=0,
        thought="Thought: I need to read the attached paper.",
        code=(
            'paper_text = inspect_file_as_text(file_path="paper.pdf")\n'
            "print(paper_text)"
        ),
        tool_calls=[
            ToolCall(
                name="inspect_file_as_text",
                n_args=0,
                kw_keys=("file_path",),
                lineno=1,
                first_arg_repr="'paper.pdf'",
            )
        ],
        primary_tool="inspect_file_as_text",
        is_final=False,
        observation="The paper reports a sample size of 500 participants.",
    )
    step1 = Step(
        index=1,
        thought="Thought: I can now answer.",
        code='final_answer("500 participants")',
        tool_calls=[
            ToolCall(
                name="final_answer",
                n_args=1,
                kw_keys=(),
                lineno=1,
                first_arg_repr="'500 participants'",
            )
        ],
        primary_tool="final_answer",
        is_final=True,
        observation=None,
    )
    traj = Trajectory(
        src_id="sample",
        system="Use tools.",
        task="Task: What sample size is reported?",
        steps=[step0, step1],
        answer="500 participants",
        image={},
    )
    return traj, step0


def test_check_generation_accepts_well_formed_sample() -> None:
    assert check_generation(_gen(), ErrorType.ARG_INVALID) == []


def test_check_generation_rejects_missing_keys() -> None:
    problems = check_generation({"failed_action": "x"}, ErrorType.ARG_INVALID)
    assert "missing key: failed_observation" in problems
    assert "missing key: reflection" in problems


def test_check_generation_rejects_wrong_error_type() -> None:
    gen = _gen()
    gen["reflection"]["error_type"] = "ToolMismatch"
    problems = check_generation(gen, ErrorType.ARG_INVALID)
    assert any("reflection.error_type" in problem for problem in problems)


def test_check_generation_rejects_ungrounded_evidence() -> None:
    gen = _gen()
    gen["reflection"]["evidence"] = "The tool failed."
    problems = check_generation(gen, ErrorType.ARG_INVALID)
    assert any("not grounded" in problem for problem in problems)


def test_check_generation_rejects_unparseable_failed_action() -> None:
    gen = _gen()
    gen["failed_action"] = "Thought: no tool\nCode:\n```py\nx = 1\n```"
    problems = check_generation(gen, ErrorType.ARG_INVALID)
    assert any("parsable tool call" in problem for problem in problems)


def test_check_generation_rejects_tool_mismatch_same_tool() -> None:
    gen = {
        "failed_action": (
            "Thought: I will read the wrong page of the file.\n\n"
            "Code:\n```py\n"
            'text = inspect_file_as_text(file_path="wrong.pdf")\n'
            "print(text)\n"
            "```"
        ),
        "failed_observation": "Error: wrong.pdf was not found.",
        "reflection": {
            "error_type": "ToolMismatch",
            "evidence": "The observation says wrong.pdf was not found.",
            "fix_plan": "Use the file-reading tool on the provided PDF path.",
        },
    }
    corrected = (
        "Thought: I need to read the attached paper.\n\n"
        "Code:\n```py\n"
        'paper_text = inspect_file_as_text(file_path="paper.pdf")\n'
        "print(paper_text)\n"
        "```"
    )
    problems = check_generation(gen, ErrorType.TOOL_MISMATCH, corrected_action=corrected)
    assert any("must call a different tool" in problem for problem in problems)


def test_check_generation_accepts_tool_mismatch_different_tool() -> None:
    gen = {
        "failed_action": (
            "Thought: I will search for the paper text instead of reading the file.\n\n"
            "Code:\n```py\n"
            'results = ask_search_agent(query="paper.pdf sample size")\n'
            "print(results)\n"
            "```"
        ),
        "failed_observation": "Search returned no relevant snippets.",
        "reflection": {
            "error_type": "ToolMismatch",
            "evidence": "Search returned no relevant snippets.",
            "fix_plan": "Use the file-reading tool on the provided PDF path.",
        },
    }
    corrected = (
        "Thought: I need to read the attached paper.\n\n"
        "Code:\n```py\n"
        'paper_text = inspect_file_as_text(file_path="paper.pdf")\n'
        "print(paper_text)\n"
        "```"
    )
    assert check_generation(gen, ErrorType.TOOL_MISMATCH, corrected_action=corrected) == []


def test_assemble_rot_record_passes_schema_and_has_no_label_leak() -> None:
    traj, step = _traj()
    rec = assemble_rot_record(traj, step, ErrorType.ARG_INVALID, _gen())
    assert validate_rot_record(rec) == []
    assert not has_label_leak(rec.conversations, rec.rot_meta.corrected_action)
    assert rec.rot_meta.corrected_action in rec.conversations[4]["content"]
    assert rec.rot_meta.corrected_action not in rec.conversations[2]["content"]
