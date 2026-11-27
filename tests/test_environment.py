# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Replay environment tests."""

from __future__ import annotations

import warnings

import pytest

pytest.importorskip("torch")

from regrpo.common.schema import ErrorType, Reflection, RotMeta, RotRecord
from regrpo.rl.core import REFLECTION_COST_SCALE, compute_reward, is_degenerate_group
from regrpo.rl.environment import (
    Candidate,
    OfflineReplayEnvironment,
    action_equivalent,
    combine_verifier_scores,
)


def _record(failed_action: str | None = None) -> RotRecord:
    correct = 'Thought: search\nCode:\n```py\nanswer = ask_search_agent(query="Lego set 2020")\nprint(answer)\n```'
    failed = (
        failed_action
        or 'Thought: search\nCode:\n```py\nanswer = ask_search_agent(query="Lego set 2021")\nprint(answer)\n```'
    )
    return RotRecord(
        id="src_rot",
        image={},
        answer="Tree House",
        conversations=[
            {"role": "system", "content": "tools"},
            {"role": "user", "content": "Task: find a Lego set"},
            {"role": "assistant", "content": failed},
            {"role": "user", "content": "[OUTPUT OF STEP 0] -> Observation:\nNo result"},
            {"role": "assistant", "content": correct},
        ],
        rot_meta=RotMeta(
            src_id="src",
            step_index=0,
            error_type=ErrorType.ARG_INVALID,
            failed_action=failed,
            failed_observation="No result",
            reflection=Reflection(
                error_type=ErrorType.ARG_INVALID,
                evidence="No result",
                fix_plan="Use the correct year.",
            ),
            corrected_action=correct,
            final_answer="Tree House",
        ),
    )


def test_action_equivalent_uses_tool_and_normalized_first_arg() -> None:
    left = 'x = ask_search_agent(query=" Lego Set 2020 ")\nprint(x)'
    right = 'result = ask_search_agent("lego set 2020")\nprint(result)'
    assert action_equivalent(left, right)
    assert not action_equivalent('final_answer("lego set 2020")', right)
    assert not action_equivalent('x = ask_search_agent("lego set 2021")', right)


def test_contrastive_group_has_distinct_reward_levels() -> None:
    rec = _record()
    env = OfflineReplayEnvironment([rec])
    group = env.contrastive_group(rec, 0)
    rewards = [compute_reward(candidate.success, 0) for candidate in group]
    assert len(group) >= 5
    assert not is_degenerate_group(rewards)
    assert not env.last_group_degenerate


def test_environment_reward_scales_reflection_cost() -> None:
    rec = _record()
    env = OfflineReplayEnvironment([rec], lambda_exec=1.0, eta=0.1, lambda_val=0.0)
    bare_correct = Candidate(code=rec.rot_meta.corrected_action, reflection="", success=True, label="correct")
    twenty_five_words = " ".join(f"w{i}" for i in range(25))
    reflect_correct = Candidate(
        code=rec.rot_meta.corrected_action,
        reflection=twenty_five_words,
        success=True,
        label="reflect_correct",
    )
    failed = Candidate(code=rec.rot_meta.failed_action, reflection="", success=False, label="failed")

    assert env.reward(failed) == pytest.approx(0.0)
    assert env.reward(bare_correct) == pytest.approx(1.0)
    assert env.reward(reflect_correct) == pytest.approx(1.0 - 0.1 * (25.0 / REFLECTION_COST_SCALE))
    assert env.reward(failed) < env.reward(reflect_correct) < env.reward(bare_correct)


def test_degenerate_group_warning_and_flag() -> None:
    rec = _record()
    env = OfflineReplayEnvironment([rec])
    env._corrupt_action = lambda code: rec.rot_meta.corrected_action
    rec.rot_meta.failed_action = rec.rot_meta.corrected_action
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        group = env.contrastive_group(rec, 0)
    rewards = [compute_reward(candidate.success, 0) for candidate in group]
    assert is_degenerate_group(rewards)
    assert env.last_group_degenerate
    assert any("degenerate contrastive group" in str(item.message) for item in caught)


def test_verifier_off_leaves_scores_zero_and_reward_unchanged() -> None:
    rec = _record()
    env = OfflineReplayEnvironment([rec], lambda_val=0.0)
    group = env.contrastive_group(rec, 0)
    # lambda_val == 0: the verifier is never invoked, so every candidate keeps
    # the 0.0 default and the reward matches the verifier-off formula exactly.
    assert all(candidate.verifier_score == 0.0 for candidate in group)
    for candidate in group:
        with_v = compute_reward(candidate.success, 0, candidate.verifier_score, lambda_val=0.0)
        without_v = compute_reward(candidate.success, 0)
        assert with_v == without_v


def test_verifier_label_table_rewards_grounded_reflection() -> None:
    rec = _record()
    env = OfflineReplayEnvironment([rec], lambda_val=0.3)
    group = env.contrastive_group(rec, 0)
    scores = {candidate.label: candidate.verifier_score for candidate in group}
    by_label = {candidate.label: candidate for candidate in group}
    # Grounded reflect_correct earns full V; bare-correct/retry earn only the
    # answer+plan subscores; failed/corrupted earn nothing. This makes V reward
    # grounded reflection ABOVE a bare-correct retry rather than restating success.
    assert scores["reflect_correct"] == combine_verifier_scores(1.0, 1.0, 1.0)
    assert scores["correct"] == combine_verifier_scores(1.0, 0.0, 1.0)
    assert scores["retry_correct"] == combine_verifier_scores(1.0, 0.0, 1.0)
    assert scores["failed"] == 0.0
    assert scores["corrupted"] == 0.0
    assert scores["reflect_correct"] > scores["correct"]
    assert env.reward(by_label["reflect_correct"]) > env.reward(by_label["correct"])


def test_verifier_drops_grounding_for_ungrounded_reflection() -> None:
    rec = _record()
    # Make the reflection evidence un-grounded in the failed observation.
    rec.rot_meta.reflection.evidence = "completely unrelated rationale text"
    env = OfflineReplayEnvironment([rec], lambda_val=0.3)
    group = env.contrastive_group(rec, 0)
    scores = {candidate.label: candidate.verifier_score for candidate in group}
    # Ungrounded reflection loses s_g, collapsing reflect_correct down to the
    # bare-correct value (no grounding credit for a hallucinated reflection).
    assert scores["reflect_correct"] == combine_verifier_scores(1.0, 0.0, 1.0)
    assert scores["reflect_correct"] == scores["correct"]
