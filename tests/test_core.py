# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""ReGRPO core math tests."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from regrpo.rl.core import (
    REFLECTION_COST_SCALE,
    Rollout,
    compute_reward,
    group_advantage,
    group_advantage_loo,
    group_advantage_two_stream,
    is_degenerate_group,
    kl_to_ref,
    reflection_cost,
    reflection_token_count,
    regrpo_loss,
    scored_token_count,
    sequence_logprob,
)


def _rollout(
    action: torch.Tensor,
    reflection: torch.Tensor | None = None,
    ref_action: torch.Tensor | None = None,
    ref_reflection: torch.Tensor | None = None,
) -> Rollout:
    reflection = torch.tensor([]) if reflection is None else reflection
    ref_action = torch.zeros_like(action) if ref_action is None else ref_action
    ref_reflection = torch.zeros_like(reflection) if ref_reflection is None else ref_reflection
    return Rollout(
        action_logprobs=action,
        reflection_logprobs=reflection,
        ref_action_logprobs=ref_action,
        ref_reflection_logprobs=ref_reflection,
        success=True,
    )


def test_compute_reward_reflection_penalty_reduces_reward() -> None:
    no_reflection = compute_reward(True, 0, lambda_exec=1.0, eta=0.1)
    with_reflection = compute_reward(True, 5, lambda_exec=1.0, eta=0.1)
    assert with_reflection < no_reflection
    assert with_reflection == 0.5


def test_reflection_cost_scales_by_reflection_cost_scale() -> None:
    assert REFLECTION_COST_SCALE == 100.0
    no_refl = _rollout(torch.tensor([-0.1, -0.2]))
    concise_refl = _rollout(torch.tensor([-0.1]), torch.full((30,), -0.2))
    assert reflection_token_count(no_refl) == 0
    assert reflection_cost(no_refl) == 0.0
    assert reflection_token_count(concise_refl) == 30
    assert reflection_cost(concise_refl) == pytest.approx(30.0 / REFLECTION_COST_SCALE)
    assert reflection_cost(concise_refl, scale=50.0) == pytest.approx(0.6)

    # A concise 30-token successful recovery keeps a strong positive reward gap
    # over an unrecovered failure while remaining slightly below a one-shot hit.
    r_one_shot = compute_reward(True, reflection_cost(no_refl), lambda_exec=1.0, eta=0.1)
    r_recovered = compute_reward(True, reflection_cost(concise_refl), lambda_exec=1.0, eta=0.1)
    r_failed = compute_reward(False, 0.0, lambda_exec=1.0, eta=0.1)
    assert r_failed < r_recovered < r_one_shot
    assert r_recovered == pytest.approx(0.97)


def test_group_advantage_is_mean_centered() -> None:
    advantages = group_advantage([1.0, 2.0, 4.0])
    expected = [-4.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0]
    assert all(abs(left - right) < 1e-12 for left, right in zip(advantages, expected, strict=True))
    assert abs(sum(advantages)) < 1e-12


def test_group_advantage_defaults_preserve_current_behavior() -> None:
    rewards = [1.0, 2.0, 4.0]
    assert group_advantage(rewards) == group_advantage(
        rewards,
        normalize=False,
        clip_range=None,
    )


def test_group_advantage_can_normalize_and_clip() -> None:
    rewards = [1.0, 2.0, 4.0]
    advantages = group_advantage(rewards, normalize=True, clip_range=1.0)

    expected = [-1.0, -0.2672612398829742, 1.0]
    assert all(abs(left - right) < 1e-8 for left, right in zip(advantages, expected, strict=True))


def test_two_stream_off_equivalence() -> None:
    rewards = [1.0, 2.0, 4.0, 4.0, 0.0]

    assert group_advantage_two_stream(
        rewards,
        [0.0, 0.0, 0.0, 0.0, 0.0],
        alpha=0.5,
        normalize=True,
        clip_range=1.0,
    ) == group_advantage(rewards, normalize=True, clip_range=1.0)


def test_two_stream_v_not_washed_out() -> None:
    # V must survive normalization even when binary success dominates the
    # outcome variance; candidate 0 and 1 have equal outcome but different V.
    r_outcome = [1.0, 1.0, 0.0, 0.0, 1.0]
    v = [1.0, 0.5, 0.0, 0.0, 1.0]
    lambda_val = 0.3

    two_stream = group_advantage_two_stream(r_outcome, v, alpha=0.5, normalize=True)
    single_stream = group_advantage(
        [reward + lambda_val * verifier for reward, verifier in zip(r_outcome, v, strict=True)],
        normalize=True,
    )

    assert two_stream[0] > two_stream[1]
    assert (two_stream[0] - two_stream[1]) > (single_stream[0] - single_stream[1])


def test_group_advantage_loo_uses_other_candidates_as_baseline() -> None:
    advantages = group_advantage_loo([1.0, 2.0, 4.0])
    expected = [-2.0, -0.5, 2.5]
    assert advantages == expected


def test_group_advantage_loo_rejects_singleton_group() -> None:
    with pytest.raises(ValueError, match="at least two"):
        group_advantage_loo([1.0])


def test_sequence_logprob_includes_reflection_tokens() -> None:
    action = torch.tensor([-0.1, -0.2])
    reflection = torch.tensor([-0.3, -0.4])
    with_reflection = _rollout(action, reflection)
    without_reflection = _rollout(action)
    assert torch.isclose(sequence_logprob(with_reflection), torch.tensor(-1.0))
    assert sequence_logprob(with_reflection) != sequence_logprob(without_reflection)


def test_sequence_logprob_can_be_length_normalized() -> None:
    short = _rollout(
        torch.tensor([-0.2]),
        torch.tensor([-0.4]),
        torch.tensor([-0.1]),
        torch.tensor([-0.2]),
    )
    long = _rollout(
        torch.tensor([-0.2, -0.2]),
        torch.tensor([-0.4, -0.4]),
        torch.tensor([-0.1, -0.1]),
        torch.tensor([-0.2, -0.2]),
    )

    assert scored_token_count(short) == 2
    assert scored_token_count(long) == 4
    assert torch.isclose(sequence_logprob(long), 2 * sequence_logprob(short))
    assert torch.isclose(
        sequence_logprob(long, length_normalize=True),
        sequence_logprob(short, length_normalize=True),
    )
    assert torch.isclose(kl_to_ref(long), 2 * kl_to_ref(short))
    assert torch.isclose(
        kl_to_ref(long, length_normalize=True),
        kl_to_ref(short, length_normalize=True),
    )


def test_kl_to_ref_k1_and_k3_numerics() -> None:
    rollout = _rollout(
        torch.tensor([-0.2, -0.3]),
        torch.tensor([-0.4]),
        torch.tensor([-0.5, -0.1]),
        torch.tensor([-0.4]),
    )
    assert torch.isclose(kl_to_ref(rollout), torch.tensor(0.1))
    identical = _rollout(
        torch.tensor([-0.2]),
        torch.tensor([-0.4]),
        torch.tensor([-0.2]),
        torch.tensor([-0.4]),
    )
    assert torch.isclose(kl_to_ref(identical, estimator="k3"), torch.tensor(0.0))
    assert kl_to_ref(rollout, estimator="k3").item() >= 0.0


def test_regrpo_loss_matches_hand_computation_and_backprops() -> None:
    action = torch.tensor([-0.2, -0.3], requires_grad=True)
    reflection = torch.tensor([-0.4], requires_grad=True)
    rollout = _rollout(action, reflection, torch.tensor([-0.1, -0.1]), torch.tensor([-0.2]))
    other = _rollout(torch.tensor([-0.5]), torch.tensor([]), torch.tensor([-0.5]), torch.tensor([]))
    advantages = [2.0, -1.0]
    beta = 0.04
    loss = regrpo_loss([rollout, other], advantages, beta)
    logp0 = action.sum() + reflection.sum()
    logp1 = torch.tensor(-0.5)
    kl0 = (action - torch.tensor([-0.1, -0.1])).sum() + (reflection - torch.tensor([-0.2])).sum()
    kl1 = torch.tensor(0.0)
    expected = -((2.0 * logp0) + (-1.0 * logp1)) / 2.0 + beta * (kl0 + kl1) / 2.0
    assert torch.isclose(loss, expected)
    loss.backward()
    assert action.grad is not None
    assert reflection.grad is not None


def test_regrpo_loss_length_normalized_uses_token_means() -> None:
    short = _rollout(
        torch.tensor([-0.2], requires_grad=True),
        torch.tensor([-0.4], requires_grad=True),
        torch.tensor([-0.1]),
        torch.tensor([-0.2]),
    )
    long = _rollout(
        torch.tensor([-0.2, -0.2], requires_grad=True),
        torch.tensor([-0.4, -0.4], requires_grad=True),
        torch.tensor([-0.1, -0.1]),
        torch.tensor([-0.2, -0.2]),
    )
    advantages = [1.0, -1.0]
    beta = 0.2

    summed = regrpo_loss([short, long], advantages, beta, length_normalize=False)
    normalized = regrpo_loss([short, long], advantages, beta, length_normalize=True)

    short_logp = torch.tensor(-0.6)
    long_logp = torch.tensor(-1.2)
    short_kl = torch.tensor(-0.3)
    long_kl = torch.tensor(-0.6)
    expected_summed = -((short_logp - long_logp) / 2.0) + beta * ((short_kl + long_kl) / 2.0)
    expected_normalized = -((short_logp / 2.0 - long_logp / 4.0) / 2.0) + beta * (
        (short_kl / 2.0 + long_kl / 4.0) / 2.0
    )
    assert torch.isclose(summed, expected_summed)
    assert torch.isclose(normalized, expected_normalized)
    assert not torch.isclose(summed, normalized)


def test_degenerate_group_detection() -> None:
    assert is_degenerate_group([1.0, 1.0, 1.0])
    assert not is_degenerate_group([1.0, 1.0, 0.0])
