# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Trajectory parser tests."""

from __future__ import annotations

from pathlib import Path

from regrpo.common.io import read_json
from regrpo.common.trajectory import (
    extract_tool_calls,
    parse_trajectory,
    perturbable_steps,
)


FIXTURE = Path(__file__).parent / "fixtures" / "mat_sample.json"


def test_fixture_records_parse_into_steps() -> None:
    records = read_json(FIXTURE)
    assert records
    for record in records:
        traj = parse_trajectory(record)
        assert len(traj.steps) >= 1
        assert traj.src_id == record["id"]


def test_fixture_has_perturbable_steps() -> None:
    records = read_json(FIXTURE)
    total = sum(len(perturbable_steps(parse_trajectory(record))) for record in records)
    assert total > 0


def test_extract_plain_search_call() -> None:
    calls = extract_tool_calls('answer = ask_search_agent("q")\nprint(answer)')
    assert [call.name for call in calls] == ["ask_search_agent"]
    assert calls[0].n_args == 1
    assert calls[0].first_arg_repr == "'q'"


def test_extract_keyword_visualizer_call() -> None:
    calls = extract_tool_calls("r = visualizer(image_path=p, question=q)\nprint(r)")
    assert [call.name for call in calls] == ["visualizer"]
    assert calls[0].kw_keys == ("image_path", "question")
    assert calls[0].first_arg_repr == "q"


def test_extract_multiple_tool_calls_in_source_order() -> None:
    code = "\n".join(
        [
            'a = ask_search_agent("q")',
            'b = inspect_file_as_text(file_path="x.pdf")',
            "final_answer(b)",
        ]
    )
    assert [call.name for call in extract_tool_calls(code)] == [
        "ask_search_agent",
        "inspect_file_as_text",
        "final_answer",
    ]


def test_dataframe_attribute_call_is_not_tool() -> None:
    calls = extract_tool_calls("best = df.idxmax()\nprint(best)")
    assert calls == []


def test_final_answer_detection() -> None:
    calls = extract_tool_calls("final_answer(x)")
    assert len(calls) == 1
    assert calls[0].name == "final_answer"


def test_thought_excludes_code_marker() -> None:
    record = {
        "id": "x",
        "conversations": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Task: do it"},
            {
                "role": "assistant",
                "content": 'Thought: reason here.\n\nCode:\n```py\nfinal_answer(1)\n```',
            },
        ],
    }
    step = parse_trajectory(record).steps[0]
    assert step.thought == "Thought: reason here."
    assert not step.thought.rstrip().endswith("Code:")
    assert step.code == "final_answer(1)"
