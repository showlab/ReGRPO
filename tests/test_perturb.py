# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Perturbation sampler tests."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from regrpo.common.io import read_json
from regrpo.common.schema import ErrorType
from regrpo.common.trajectory import Step, ToolCall, parse_trajectory, perturbable_steps
from regrpo.data.perturb import (
    PAPER_DISTRIBUTION,
    feasible_error_types,
    perturbation_plan,
    sample_error_type,
)


FIXTURE = Path(__file__).parent / "fixtures" / "mat_sample.json"


def _step(tool: str) -> Step:
    return Step(
        index=0,
        thought="",
        code=f"{tool}()",
        tool_calls=[ToolCall(name=tool, n_args=0, kw_keys=(), lineno=1)],
        primary_tool=tool,
        is_final=False,
        observation="",
    )


def test_perturbation_plan_is_deterministic_for_same_seed() -> None:
    traj = next(
        parse_trajectory(record)
        for record in read_json(FIXTURE)
        if perturbable_steps(parse_trajectory(record))
    )
    plan_a = perturbation_plan(traj, random.Random(13), samples_per_traj=2)
    plan_b = perturbation_plan(traj, random.Random(13), samples_per_traj=2)
    assert [(step.index, error_type) for step, error_type in plan_a] == [
        (step.index, error_type) for step, error_type in plan_b
    ]


def test_grounding_drift_not_sampled_for_search_or_file_tools() -> None:
    for tool in ("ask_search_agent", "inspect_file_as_text"):
        step = _step(tool)
        draws = [sample_error_type(step, random.Random(seed)) for seed in range(300)]
        assert ErrorType.GROUNDING_DRIFT not in draws


def test_sampled_error_type_respects_feasible_set() -> None:
    for tool in ("visualizer", "objectlocation", "image_generator", "search"):
        step = _step(tool)
        feasible = feasible_error_types(step)
        for seed in range(100):
            sampled = sample_error_type(step, random.Random(seed))
            assert sampled in feasible


def test_distribution_tracks_renormalized_weights() -> None:
    step = _step("ask_search_agent")
    feasible = feasible_error_types(step)
    rng = random.Random(7)
    draws = [sample_error_type(step, rng) for _ in range(12000)]
    counts = Counter(draws)
    total = sum(PAPER_DISTRIBUTION[error_type] for error_type in feasible)
    for error_type in feasible:
        expected = PAPER_DISTRIBUTION[error_type] / total
        actual = counts[error_type] / len(draws)
        assert abs(actual - expected) < 0.03


def test_sample_error_type_custom_distribution_overrides_paper_weights() -> None:
    step = _step("ask_search_agent")
    for custom in ({"ToolMismatch": 1.0}, {ErrorType.TOOL_MISMATCH: 1.0}):
        draws = [
            sample_error_type(step, random.Random(seed), distribution=custom)
            for seed in range(100)
        ]
        assert all(error_type is ErrorType.TOOL_MISMATCH for error_type in draws)


def test_perturbation_plan_passes_custom_distribution() -> None:
    traj = next(
        parse_trajectory(record)
        for record in read_json(FIXTURE)
        if perturbable_steps(parse_trajectory(record))
    )
    plan = perturbation_plan(
        traj,
        random.Random(13),
        samples_per_traj=3,
        distribution={"ToolMismatch": 1.0},
    )
    assert plan
    assert all(error_type is ErrorType.TOOL_MISMATCH for _, error_type in plan)


def test_custom_distribution_falls_back_when_disjoint_from_feasible() -> None:
    step = _step("ask_search_agent")
    feasible = feasible_error_types(step)
    sampled = sample_error_type(
        step,
        random.Random(5),
        distribution={"GroundingDrift": 1.0},
    )
    assert sampled in feasible
