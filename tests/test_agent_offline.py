# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Offline ReGRPOAgent tests."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from regrpo.common.schema import ErrorType, Reflection, RotMeta, RotRecord
from regrpo.inference.agent import BASE, ReGRPOAgent, _MinimalReactBase
from regrpo.rl.environment import OfflineReplayEnvironment


def _record(failing: bool) -> RotRecord:
    failed = 'Thought: inspect\nCode:\n```py\ninspect_file_as_text("missing.txt")\n```'
    corrected = 'Thought: inspect\nCode:\n```py\ninspect_file_as_text("report.txt")\n```'
    second_action = failed if failing else corrected
    return RotRecord(
        id="offline_rot",
        image={},
        answer="42",
        conversations=[
            {"role": "system", "content": "tools"},
            {"role": "user", "content": "Task: read the report"},
            {
                "role": "assistant",
                "content": 'Thought: search\nCode:\n```py\nask_search_agent("report")\n```',
            },
            {"role": "user", "content": "[OUTPUT OF STEP 0] -> Observation:\nreport.txt"},
            {"role": "assistant", "content": second_action},
            {"role": "user", "content": "[OUTPUT OF STEP 1] -> Observation:\nanswer: 42"},
            {"role": "assistant", "content": 'Thought: final\nCode:\n```py\nfinal_answer("42")\n```'},
        ],
        rot_meta=RotMeta(
            src_id="offline",
            step_index=1,
            error_type=ErrorType.ARG_INVALID,
            failed_action=failed,
            failed_observation="File not found: missing.txt",
            reflection=Reflection(
                error_type=ErrorType.ARG_INVALID,
                evidence="File not found",
                fix_plan="Use report.txt.",
            ),
            corrected_action=corrected,
            final_answer="42",
        ),
    )


def test_offline_agent_uses_minimal_base_without_mat() -> None:
    assert BASE is _MinimalReactBase


def test_run_offline_reflects_once_on_injected_tool_error() -> None:
    rec = _record(failing=True)
    env = OfflineReplayEnvironment([rec])
    agent = ReGRPOAgent()
    result = agent.run_offline(env, rec, max_steps=3)
    assert result["reflections_fired"] == 1
    assert result["reflection_log"][0]["step_index"] == 2
    assert result["reflection_log"][0]["reason"] == "tool_error"
    reflection_blocks = [item for item in result["transcript"] if "reflection" in item]
    assert len(reflection_blocks) == 1
    assert reflection_blocks[0]["corrected_status"] == "ok"
    assert reflection_blocks[0]["corrected_observation"] == "answer: 42"


def test_run_offline_healthy_trajectory_has_no_reflections() -> None:
    rec = _record(failing=False)
    env = OfflineReplayEnvironment([rec])
    agent = ReGRPOAgent()
    result = agent.run_offline(env, rec, max_steps=3)
    assert result["reflections_fired"] == 0
    assert result["reflection_log"] == []
