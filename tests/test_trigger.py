# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Verifier-free trigger tests."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")

from regrpo.inference.trigger import (
    ReflectionGate,
    adaptive_threshold,
    confidence,
    empty_obs,
    gate,
    normalize_observation,
    tool_error,
)
from regrpo.rl.environment import Observation


def test_confidence_uses_action_token_logprobs() -> None:
    action_only = [math.log(0.5), math.log(0.25)]
    assert confidence(action_only) == math.exp(sum(action_only) / len(action_only))
    assert confidence([]) == 0.0


def test_adaptive_threshold() -> None:
    assert math.isclose(adaptive_threshold([0.2, 0.4, 0.6]), 0.4)
    assert adaptive_threshold([]) == -math.inf


def test_normalize_observation_classifiers() -> None:
    err = normalize_observation("Exception: File not found")
    empty = normalize_observation("[]")
    ok = normalize_observation("The report contains the answer.")
    assert tool_error(err)
    assert empty_obs(empty)
    assert ok.status == "ok"


def test_gate_clauses() -> None:
    ok = Observation(status="ok", payload="done", meta={})
    err = Observation(status="tool_error", payload="bad", meta={})
    empty = Observation(status="empty", payload="", meta={})
    assert not gate(1, 0.1, 0.9, ok)
    assert gate(2, 0.1, 0.9, ok)
    assert gate(1, 0.9, 0.1, err)
    assert gate(1, 0.9, 0.1, empty)
    assert not gate(3, 0.9, 0.1, ok)


def test_reflection_gate_one_reflection_per_step_and_prior_threshold() -> None:
    refl_gate = ReflectionGate()
    ok = Observation(status="ok", payload="done", meta={})
    err = Observation(status="tool_error", payload="bad", meta={})
    assert not refl_gate.should_reflect(1, [math.log(0.8)], ok)
    assert refl_gate.prev_us == [0.8]
    assert refl_gate.should_reflect(2, [math.log(0.4)], ok)
    assert refl_gate.last_decision is not None
    assert refl_gate.last_decision["kappa_i"] == 0.8
    assert not refl_gate.should_reflect(2, [math.log(0.1)], err)
    assert refl_gate.local_reflection_counts[2] == 1
