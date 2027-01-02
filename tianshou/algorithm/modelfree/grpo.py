import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, cast

import numpy as np
import torch
from torch.distributions import Distribution

from tianshou.algorithm.algorithm_base import OnPolicyAlgorithm, TrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import Batch, ReplayBuffer, SequenceSummaryStats
from tianshou.data.types import GRPOBatchProtocol, RolloutBatchProtocol
from tianshou.utils.lagged_network import EvalModeModuleWrapper
from tianshou.utils.torch_utils import torch_device

__all__ = [
    "GRPO",
    "GRPOTrainingStats",
    "compute_group_relative_advantages",
    "compute_kl_divergence",
]


@dataclass(kw_only=True)
class GRPOTrainingStats(TrainingStats):
    """Summaries over optimizer steps and group statistics for the original rollout.

    The total loss adds the weighted reference KL penalty to the clipped policy
    loss and subtracts the weighted entropy bonus. The three components below
    are reported before applying their coefficients.
    """

    loss: SequenceSummaryStats
    clip_loss: SequenceSummaryStats
    kl_loss: SequenceSummaryStats
    """Estimated policy-to-reference KL, or zero when the penalty is disabled."""
    ent_loss: SequenceSummaryStats
    """Mean policy entropy per transition, or zero when the entropy bonus is disabled."""
    approx_kl: SequenceSummaryStats
    """Estimated KL from the rollout policy to the current policy."""
    clip_fraction: SequenceSummaryStats
    """Fraction of importance ratios outside the clipping interval."""
    mean_group_std: float
    """Mean population standard deviation of returns across groups."""
    zero_std_group_fraction: float
    """Fraction of groups with zero variance, including singleton groups."""
    gradient_steps: int


@contextmanager
def _eval_mode(module: torch.nn.Module) -> Iterator[None]:
    """Evaluate a module in eval mode and restore each submodule's prior training flag."""
    previous = {sub: sub.training for sub in module.modules()}
    try:
        module.eval()
        yield
    finally:
        # Recursive train() on a second parent would overwrite a shared child's mode.
        for sub, was_training in previous.items():
            sub.training = was_training


def _get_field(container: Any, key: str) -> Any | None:
    """Read a field even when a Batch contains a field named 'get'."""
    if isinstance(container, Batch | Mapping) and key in container:
        return container[key]
    return None


def _validate_number(name: str, value: float, *, allow_zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float | np.integer | np.floating)
        or not math.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
    ):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")


def compute_kl_divergence(
    logp: torch.Tensor,
    logp_ref: torch.Tensor,
    estimator: Literal["k1", "k2", "k3"] = "k3",
    log_ratio_clip: float = 20.0,
) -> torch.Tensor:
    """Estimate the KL divergence from the current policy to the reference.

    For actions sampled from the current policy, Schulman's k1 and the unclipped
    k3 are unbiased. The k2 approximation and k3 are non-negative per action.
    Following DeepSeekMath (Eq. 4), k3 uses the reference-to-policy ratio.
    Clamping its logarithm limits overflow at the cost of bias in the tails.
    Use k1 only for monitoring or evaluation. Differentiating ``logp - logp_ref``
    on fixed replay actions removes the reference term from the gradient.

    :param logp: log probabilities of the sampled actions under the current policy.
    :param logp_ref: reference log probabilities of the same actions.
    :param estimator: for log ratio ``d = logp_ref - logp``, use ``-d`` (k1),
        ``d**2 / 2`` (k2), or ``exp(d) - 1 - d`` (k3).
    :param log_ratio_clip: positive symmetric bound applied only for k3.
    :return: elementwise estimates in single precision.
    """
    if estimator not in ("k1", "k2", "k3"):
        raise ValueError(f"estimator must be 'k1', 'k2' or 'k3', got {estimator!r}")
    _validate_number("log_ratio_clip", log_ratio_clip)
    delta = (logp_ref - logp).float()
    if estimator == "k1":
        return -delta
    if estimator == "k2":
        return 0.5 * delta.pow(2)
    clamped = delta.clamp(-log_ratio_clip, log_ratio_clip)
    return torch.expm1(clamped) - clamped


def _validate_group_options(
    group_size: int, normalize_by_std: bool, advantage_mode: str, eps: float
) -> None:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int | np.integer)
        or group_size < 2
    ):
        raise ValueError("group_size must be an integer >= 2")
    if not isinstance(normalize_by_std, bool):
        raise ValueError("normalize_advantage_by_std (normalize_by_std) must be a boolean")
    if advantage_mode not in ("outcome", "return_to_go"):
        raise ValueError("advantage_mode must be 'outcome' or 'return_to_go'")
    _validate_number("eps", eps)


def compute_group_relative_advantages(
    returns: np.ndarray,
    episode_slices: Sequence[tuple[int, int]],
    *,
    group_size: int,
    group_ids: Sequence[Any] | None = None,
    normalize_by_std: bool = True,
    advantage_mode: Literal["outcome", "return_to_go"] = "outcome",
    eps: float = 1e-8,
) -> tuple[np.ndarray, float, float]:
    """Center Monte Carlo returns within each group of episodes.

    :param returns: discounted returns to go in rollout order, one per transition.
    :param episode_slices: nonempty, half-open intervals ``[start, end)`` in the rollout.
    :param group_size: number of consecutive episodes per group without explicit IDs.
        A final incomplete group is retained.
    :param group_ids: optional hashable group ID per episode, allowing interleaved groups.
    :param normalize_by_std: divide centered returns by the population standard
        deviation plus ``eps``. Disable for the centering used by Dr. GRPO.
    :param advantage_mode: ``outcome`` compares the returns at the episode starts
        and broadcasts one advantage per episode (DeepSeekMath, Section 4.1.2).
        ``return_to_go`` compares all transitions in each group.
    :param eps: positive denominator offset.
    :return: per-transition advantages, mean group standard deviation, and fraction
        of groups with zero standard deviation. A group with only one episode
        has zero advantages and zero standard deviation in either mode.
    :raises ValueError: if an interval is empty or out of bounds, or if the group
        IDs do not provide one hashable key per episode.
    """
    _validate_group_options(group_size, normalize_by_std, advantage_mode, eps)
    advantages = np.zeros_like(returns, dtype=np.float64)
    if group_ids is not None and len(group_ids) != len(episode_slices):
        raise ValueError("group_ids must have the same length as episode_slices")
    if len(episode_slices) == 0:
        return advantages, 0.0, 0.0

    groups: dict[Any, list[tuple[int, int]]] = {}
    for i, episode in enumerate(episode_slices):
        start, end = episode
        if start < 0 or end <= start or end > len(returns):
            raise ValueError(f"Invalid episode slice [{start}, {end}) for {len(returns)} returns")
        key = i // group_size if group_ids is None else group_ids[i]
        try:
            groups.setdefault(key, []).append(episode)
        except TypeError as exc:
            raise ValueError(f"group_ids must be hashable, got {key!r} for episode {i}") from exc

    returns = np.asarray(returns, dtype=np.float64)
    stds = np.zeros(len(groups), dtype=np.float64)
    for i, episodes in enumerate(groups.values()):
        if len(episodes) < 2:
            continue
        if advantage_mode == "outcome":
            indices = np.array([start for start, _ in episodes])
        else:
            indices = np.concatenate([np.arange(start, end) for start, end in episodes])
        samples = returns[indices]

        # Even identical floats (e.g. three 0.3s) can differ from their computed mean.
        if np.all(samples == samples[0]):
            continue
        std = stds[i] = samples.std()
        if std == 0.0:
            continue
        centered = samples - samples.mean()
        if normalize_by_std:
            centered /= std + eps
        if advantage_mode == "outcome":
            for (start, end), advantage in zip(episodes, centered, strict=True):
                advantages[start:end] = advantage
        else:
            advantages[indices] = centered

    return advantages, float(stds.mean()), float(np.mean(stds == 0.0))


class GRPO(OnPolicyAlgorithm[ProbabilisticActorPolicy]):
    """Group Relative Policy Optimization (DeepSeekMath, arXiv:2402.03300).

    GRPO replaces the critic with a baseline computed from comparable episodes.
    Collect multiple episodes for each task in one update. When tasks differ,
    use ``group_id_key`` to identify rollouts from the same task or initial state.
    Unfinished trajectories are treated as episodes ending at the last available
    reward, so collecting complete episodes is preferable for outcome rewards.

    This implementation recomputes action probabilities from observations alone.
    It requires fresh on-policy rollouts from the current policy and a stateless
    feed-forward actor. Stale asynchronous rollouts from earlier policy weights
    and recurrent actors that depend on hidden state are unsupported.

    For the episode weighting in DeepSeekMath (Eq. 3), use
    ``loss_aggregation="episode"`` with ``advantage_mode="outcome"``. The default
    transition weighting gives longer episodes proportionally more influence.
    Set ``kl_coef`` above zero to penalize divergence from a frozen reference.
    With the default ``ent_coef=0.0``, GRPO skips ``dist.entropy()`` and supports
    custom distributions without closed-form entropy.

    For bounded continuous actions, use a raw ``Normal`` distribution with
    ``ProbabilisticActorPolicy(..., action_bound_method="tanh")``. The collector
    stores pre-tanh actions in replay, so ``log_prob`` and its gradients stay
    finite even when the environment action saturates at ±1. Applying
    ``TanhTransform`` directly to the distribution breaks the collector's default
    ``stddev`` logging and can produce ``NaN`` log probabilities at ±1.
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        optim: OptimizerFactory,
        group_size: int = 8,
        eps_clip: float = 0.2,
        eps_clip_high: float | None = None,
        dual_clip: float | None = None,
        kl_coef: float = 0.0,
        kl_estimator: Literal["k2", "k3"] = "k3",
        kl_log_ratio_clip: float = 20.0,
        ref_policy: ProbabilisticActorPolicy | None = None,
        ent_coef: float = 0.0,
        normalize_advantage_by_std: bool = True,
        advantage_mode: Literal["outcome", "return_to_go"] = "outcome",
        loss_aggregation: Literal["transition", "episode"] = "transition",
        group_id_key: str | None = None,
        max_grad_norm: float | None = None,
        max_batchsize: int = 256,
        gamma: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        """
        :param policy: actor policy to optimize.
        :param optim: optimizer factory for the policy.
        :param group_size: number of consecutive episodes per group, at least two.
            A final partial group is kept. Ignored for grouping when IDs are supplied.
        :param eps_clip: lower clipping margin for the importance ratio, between zero and one.
        :param eps_clip_high: upper margin, defaulting to the lower margin. A larger
            value enables Clip-Higher from DAPO (arXiv:2503.14476).
        :param dual_clip: optional lower bound multiplier for negative advantages, above one.
        :param kl_coef: non-negative coefficient of the reference KL penalty.
        :param kl_estimator: per-action training penalty, either ``"k3"`` or ``"k2"``.
        :param kl_log_ratio_clip: symmetric log ratio bound for k3.
        :param ref_policy: policy to copy and freeze. With a positive KL coefficient,
            the initial actor policy is copied by default.
        :param ent_coef: non-negative coefficient of the mean entropy bonus. Only
            positive values require and invoke the distribution's ``entropy()`` method.
        :param normalize_advantage_by_std: disable to center without rescaling
            as in Dr. GRPO (arXiv:2503.20783).
        :param advantage_mode: compare episode outcomes or per-transition returns to go.
        :param loss_aggregation: weight the surrogate and KL terms equally per
            transition or inversely by episode length for equal weight per episode.
        :param group_id_key: field in rollout info or the batch containing one group
            ID per transition, constant within an episode. Overrides sequential grouping.
        :param max_grad_norm: optional positive gradient norm limit.
        :param max_batchsize: chunk size for computing rollout log probabilities.
        :param gamma: discount factor in [0, 1]. Set to one for undiscounted outcomes.
        :param eps: positive offset added to group standard deviations before division.
        """
        if not isinstance(policy, ProbabilisticActorPolicy):
            raise ValueError("policy must be a ProbabilisticActorPolicy")
        if not isinstance(optim, OptimizerFactory):
            raise ValueError("optim must be an OptimizerFactory")
        if ref_policy is not None and not isinstance(ref_policy, ProbabilisticActorPolicy):
            raise ValueError("ref_policy must be a ProbabilisticActorPolicy or None")
        _validate_group_options(group_size, normalize_advantage_by_std, advantage_mode, eps)
        if kl_estimator not in ("k2", "k3"):
            raise ValueError(
                f"kl_estimator must be 'k3' or 'k2' for training, got {kl_estimator!r}. "
                "Differentiating the 'k1' penalty logp - logp_ref on fixed replay actions "
                "drops logp_ref from the gradient. Use compute_kl_divergence(..., "
                "estimator='k1') only for monitoring."
            )
        _validate_number("kl_log_ratio_clip", kl_log_ratio_clip)
        _validate_number("eps_clip", eps_clip)
        if eps_clip >= 1.0:
            raise ValueError("eps_clip must be less than 1")
        if eps_clip_high is not None:
            _validate_number("eps_clip_high", eps_clip_high)
        if dual_clip is not None:
            _validate_number("dual_clip", dual_clip)
            if dual_clip <= 1.0:
                raise ValueError("dual_clip must be greater than 1")
        _validate_number("kl_coef", kl_coef, allow_zero=True)
        _validate_number("ent_coef", ent_coef, allow_zero=True)
        if loss_aggregation not in ("transition", "episode"):
            raise ValueError("loss_aggregation must be 'transition' or 'episode'")
        if group_id_key is not None and (
            not isinstance(group_id_key, str) or not group_id_key.strip()
        ):
            raise ValueError("group_id_key must be a non-empty string or None")
        if max_grad_norm is not None:
            _validate_number("max_grad_norm", max_grad_norm)
        if (
            isinstance(max_batchsize, bool)
            or not isinstance(max_batchsize, int | np.integer)
            or max_batchsize < 1
        ):
            raise ValueError("max_batchsize must be a positive integer")
        _validate_number("gamma", gamma, allow_zero=True)
        if gamma > 1:
            raise ValueError("gamma must be in [0, 1]")

        super().__init__(policy=policy)
        self.group_size = group_size
        self.eps_clip = eps_clip
        self.eps_clip_high = eps_clip if eps_clip_high is None else eps_clip_high
        self.dual_clip = dual_clip
        self.kl_coef = kl_coef
        self.kl_estimator = kl_estimator
        self.kl_log_ratio_clip = kl_log_ratio_clip
        self.ent_coef = ent_coef
        self.normalize_advantage_by_std = normalize_advantage_by_std
        self.advantage_mode = advantage_mode
        self.loss_aggregation = loss_aggregation
        self.group_id_key = group_id_key
        self.max_grad_norm = max_grad_norm
        self.max_batchsize = max_batchsize
        self.gamma = gamma
        self._eps = eps
        self._last_mean_group_std = 0.0
        self._last_zero_std_group_fraction = 0.0

        self.ref_policy: EvalModeModuleWrapper | None = None
        if ref_policy is not None:
            self.ref_policy = self._make_frozen_ref_policy(ref_policy)
        elif kl_coef > 0.0:
            self.ref_policy = self._make_frozen_ref_policy(policy)
        self.optim = self._create_optimizer(self.policy, optim, max_grad_norm=max_grad_norm)

    @staticmethod
    def _make_frozen_ref_policy(src: ProbabilisticActorPolicy) -> EvalModeModuleWrapper:
        return EvalModeModuleWrapper(deepcopy(src).requires_grad_(False))

    def sync_ref_policy(self) -> None:
        """Copy policy parameters and buffers into the frozen reference between updates.

        :raises RuntimeError: if no reference was configured at initialization.
        """
        if self.ref_policy is None:
            raise RuntimeError(
                "Cannot sync ref_policy when no reference policy was configured at initialization "
                "(set kl_coef > 0 or pass ref_policy)."
            )
        self.ref_policy.module.load_state_dict(self.policy.state_dict())

    @staticmethod
    def _compute_log_prob(dist: Distribution, act: torch.Tensor) -> torch.Tensor:
        # A column of scalar actions would broadcast against a batch of B logits to (B, B).
        if isinstance(dist, torch.distributions.Categorical) and act.shape == (
            *dist.batch_shape,
            1,
        ):
            act = act.squeeze(-1)
        logp = dist.log_prob(act)
        return logp.flatten(1).sum(1) if logp.ndim > 1 else logp

    @staticmethod
    def _compute_entropy(dist: Distribution) -> torch.Tensor:
        entropy = dist.entropy()
        return entropy.flatten(1).sum(1) if entropy.ndim > 1 else entropy

    @staticmethod
    def _extract_episode_slices(
        batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> list[tuple[int, int]]:
        end_flag = np.logical_or(
            np.asarray(batch.terminated, dtype=bool), np.asarray(batch.truncated, dtype=bool)
        )
        end_flag[np.isin(indices, buffer.unfinished_index())] = True
        if len(end_flag):
            end_flag[-1] = True
        ends = (np.flatnonzero(end_flag) + 1).tolist()
        return list(pairwise([0, *ends]))

    def _extract_episode_group_ids(
        self, batch: RolloutBatchProtocol, episode_slices: Sequence[tuple[int, int]]
    ) -> list[Any] | None:
        key = self.group_id_key
        if key is None:
            return None
        values = _get_field(getattr(batch, "info", None), key)
        if values is None:
            values = _get_field(batch, key)
        if values is None:
            raise ValueError(f"Missing group_id_key {key!r} in batch.info and batch")
        # Batch length is the minimum field length, so also check the rollout boundary.
        expected = episode_slices[-1][1] if episode_slices else 0
        if getattr(values, "ndim", 1) == 0 or len(values) != expected or len(values) != len(batch):
            raise ValueError(f"Group IDs in {key!r} must match the batch length ({expected})")
        if isinstance(values, np.ndarray | torch.Tensor):
            if any(size != 1 for size in values.shape[1:]):
                raise ValueError(f"Expected one group ID per transition in {key!r}")
            values = values.reshape(-1).tolist()
        ids = []
        for start, end in episode_slices:
            group_id = values[start]
            if isinstance(group_id, np.generic | np.ndarray | torch.Tensor) and group_id.ndim == 0:
                group_id = group_id.item()
            if any(value != group_id for value in values[start + 1 : end]):
                raise ValueError(
                    f"Inconsistent group IDs in {key!r} within episode [{start}, {end})"
                )
            ids.append(group_id)
        return ids

    def _preprocess_batch(
        self, batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> GRPOBatchProtocol:
        if len(indices) == 0:
            self._last_mean_group_std = self._last_zero_std_group_fraction = 0.0
            return cast(GRPOBatchProtocol, batch)
        returns, _ = self.compute_episodic_return(
            batch, buffer, indices, v_s_=None, v_s=None, gamma=self.gamma, gae_lambda=1.0
        )
        episodes = self._extract_episode_slices(batch, buffer, indices)
        advantages, self._last_mean_group_std, self._last_zero_std_group_fraction = (
            compute_group_relative_advantages(
                returns,
                episodes,
                group_size=self.group_size,
                group_ids=self._extract_episode_group_ids(batch, episodes),
                normalize_by_std=self.normalize_advantage_by_std,
                advantage_mode=self.advantage_mode,
                eps=self._eps,
            )
        )
        weights = np.ones(len(batch), dtype=np.float64)
        if self.loss_aggregation == "episode":
            for start, end in episodes:
                weights[start:end] = 1.0 / (end - start)
            weights /= weights.mean()

        acts, logp_old, logp_ref = [], [], []
        # Collector samples rollouts in eval mode; match that mode when recomputing
        # logp_old so Dropout stays inactive and BatchNorm running stats are not mutated.
        with torch.no_grad(), _eval_mode(self.policy):
            for chunk in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                result = self.policy(chunk)
                if isinstance(result.act, torch.Tensor):
                    dtype, device = result.act.dtype, result.act.device
                else:
                    dtype, device = torch.as_tensor(result.act).dtype, torch_device(self.policy)
                actions = torch.as_tensor(chunk.act, dtype=dtype, device=device)
                acts.append(actions)
                logp_old.append(self._compute_log_prob(result.dist, actions))
                if self.kl_coef > 0.0 and self.ref_policy is not None:
                    logp_ref.append(self._compute_log_prob(self.ref_policy(chunk).dist, actions))
        batch.act = torch.cat(acts)
        batch.logp_old = torch.cat(logp_old)
        if logp_ref:
            batch.logp_ref = torch.cat(logp_ref)
        device = batch.logp_old.device
        batch.returns = torch.as_tensor(returns, dtype=torch.float32, device=device)
        batch.adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        batch.loss_weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
        return cast(GRPOBatchProtocol, batch)

    def _update_with_batch(
        self, batch: RolloutBatchProtocol, batch_size: int | None, repeat: int
    ) -> GRPOTrainingStats:
        losses, clip_losses, kl_losses, ent_losses = [], [], [], []
        approx_kls, clip_fractions = [], []
        split_batch_size = batch_size or -1
        lower, upper = 1.0 - self.eps_clip, 1.0 + self.eps_clip_high
        rollout = cast(GRPOBatchProtocol, batch)
        has_data = len(rollout) > 0
        # Match the rollout policy's mode while retaining gradients for the numerator.
        with _eval_mode(self.policy):
            for _ in range(repeat if has_data else 0):
                for minibatch in rollout.split(split_batch_size, merge_last=True):
                    dist = self.policy(minibatch).dist
                    logp = self._compute_log_prob(dist, cast(torch.Tensor, minibatch.act))
                    log_ratio = (logp - minibatch.logp_old).float()
                    # Keep the exponential finite even when a zero advantage masks the ratio.
                    ratios = log_ratio.clamp(-80.0, 80.0).exp()
                    advantages = minibatch.adv.float()
                    weights = minibatch.loss_weight.float()

                    surr1 = ratios * advantages
                    surr2 = ratios.clamp(lower, upper) * advantages
                    surrogate = torch.min(surr1, surr2)
                    if self.dual_clip is not None:
                        bounded = torch.max(surrogate, self.dual_clip * advantages)
                        surrogate = torch.where(advantages < 0, bounded, surrogate)
                    # Weights have unit mean over the rollout. Renormalizing each minibatch
                    # would cancel episode weighting entirely for single-transition batches.
                    clip_loss = -(surrogate * weights).mean()

                    if self.kl_coef > 0.0 and self.ref_policy is not None:
                        per_sample_kl = compute_kl_divergence(
                            logp,
                            minibatch.logp_ref,
                            estimator=self.kl_estimator,
                            log_ratio_clip=self.kl_log_ratio_clip,
                        )
                        kl_loss = (per_sample_kl * weights).mean()
                    else:
                        kl_loss = clip_loss.new_zeros(())
                    ent_loss = (
                        self._compute_entropy(dist).float().mean()
                        if self.ent_coef > 0.0
                        else clip_loss.new_zeros(())
                    )
                    loss = clip_loss + self.kl_coef * kl_loss - self.ent_coef * ent_loss
                    self.optim.step(loss)

                    losses.append(loss.item())
                    clip_losses.append(clip_loss.item())
                    kl_losses.append(kl_loss.item())
                    ent_losses.append(ent_loss.item())
                    with torch.no_grad():
                        # Scale before summing so even a large batch of exp(80) stays finite.
                        approx_kl = (ratios - 1.0) - log_ratio
                        approx_kls.append((approx_kl / approx_kl.numel()).sum().item())
                        clip_fractions.append(
                            ((ratios < lower) | (ratios > upper)).float().mean().item()
                        )

        return GRPOTrainingStats(
            loss=SequenceSummaryStats.from_sequence(losses),
            clip_loss=SequenceSummaryStats.from_sequence(clip_losses),
            kl_loss=SequenceSummaryStats.from_sequence(kl_losses),
            ent_loss=SequenceSummaryStats.from_sequence(ent_losses),
            approx_kl=SequenceSummaryStats.from_sequence(approx_kls),
            clip_fraction=SequenceSummaryStats.from_sequence(clip_fractions),
            mean_group_std=self._last_mean_group_std if has_data else 0.0,
            zero_std_group_fraction=self._last_zero_std_group_fraction if has_data else 0.0,
            gradient_steps=len(losses),
        )
