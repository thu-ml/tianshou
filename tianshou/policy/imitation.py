"""Imitation learning and offline variants of Q-learning and actor-critic methods."""

import math
from collections.abc import Callable, Iterable
from typing import Literal, Unpack

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam

from .._types import Array, Columns, Input, OptimizerFactory, State
from ..data import Batch, ReplayBuffer
from ..utils.net import MLP
from ..utils.net.common import discrete_action, features, optimize
from .actor_critic import (
    SACPolicy,
    TD3Policy,
    _ACArgs,
    _ActorCritic,
    _categorical_action,
    _categorical_terms,
    _SACArgs,
    _TD3Args,
)
from .base import (
    BasePolicy,
    _forward,
    batch_size,
    index,
    mask,
    masked,
    split_state,
    states,
    weighted,
)
from .dqn import DQNPolicy, QRDQNPolicy, _categorical_loss, _DQNArgs, _QFields, _support
from .returns import NStepFields, NStepReturn


def _action_mse(pred: Tensor, action: Tensor) -> Tensor:
    if pred.shape != action.shape:
        raise ValueError(
            f"expected actions of shape {tuple(pred.shape)}, got {tuple(action.shape)}"
        )
    return (pred - action.to(pred)).square().mean(-1)


class ImitationPolicy(BasePolicy):
    """Clone demonstrated actions from observation and action pairs.

    Args:
        model: Predicts discrete logits or pre-tanh continuous actions.
        continuous: Fit normalized action vectors by mean squared error.
            Otherwise use cross-entropy over legal actions.
        optim: Factory called on the model parameters.
    """

    def __init__(
        self, model: nn.Module, *, continuous: bool = False, optim: OptimizerFactory = Adam
    ) -> None:
        super().__init__()
        self.model, self.continuous = model, continuous
        self.optim = optim(model.parameters())

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Take the highest-scoring legal action or squash the predicted action vector."""
        out, state = _forward(self.model, obs, state)
        action = out.tanh() if self.continuous else masked(out, valid).argmax(-1)
        return action, state

    def learn(
        self,
        batch: Batch | Columns,
        *,
        buffer: ReplayBuffer | None = None,
        indices: Array | None = None,
    ) -> dict[str, float]:
        """Fit one batch of demonstrations and return the ``bc`` loss.

        Args:
            batch: Matching ``obs`` and ``act`` columns, with optional ``info`` and ``weight``.
            buffer: Source buffer when replaying a history. Omit for direct pairs.
            indices: Matching replay slots when using a buffer.
        """
        if not len(batch["act"]):
            raise ValueError("cannot learn from an empty batch")
        device = self.device
        if buffer is not None and indices is not None:
            indices = buffer._check_indices(indices, len(batch["act"]))
        x, _ = self.inputs(buffer, batch, indices)
        a = features(batch["act"], device)
        if self.continuous:
            loss = _action_mse(_forward(self.model, x)[0].tanh(), a)
        else:
            loss = F.cross_entropy(
                masked(_forward(self.model, x)[0], mask(batch.get("info", {}))),
                discrete_action(a),
                reduction="none",
            )
        return {"bc": optimize(self.optim, weighted(loss, batch.get("weight")))}


class TD3BCPolicy(TD3Policy):
    """Regularize a TD3 actor toward the recorded continuous actions.

    Args:
        actor: Deterministic actor as in TD3.
        critics: Two action-conditioned Q-networks.
        alpha: Weight of the Q term relative to imitation. Zero uses only
            the cloning loss for the actor.
        **opts: TD3, actor-critic and n-step options.
    """

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        alpha: float = 2.5,
        **opts: Unpack[_TD3Args],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not 0 <= alpha < math.inf:
            raise ValueError("invalid TD3+BC coefficient")
        self.alpha = alpha

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        """Scale the Q term by the mean absolute value at the dataset actions."""
        pred = _forward(self.actor, x)[0].tanh()
        bc = _action_mse(pred, a).mean()
        if self.alpha == 0:
            return bc
        # TD3+BC Eq. (5) normalizes by Q on the data actions.
        with torch.no_grad():
            data_q = _forward(self.critics[0], x, action=a)[0]
            scale = self.alpha / data_q.abs().mean().clamp_min(1e-6)
        q = _forward(self.critics[0], x, action=pred)[0]
        return bc - scale * q.mean()


class _BCQArgs(NStepFields, total=False, closed=True):
    tau: float
    gamma: float
    actor_optim: OptimizerFactory
    critic_optim: OptimizerFactory


class _DiscreteBCQArgs(_QFields, closed=True): ...


class CQLPolicy(SACPolicy):
    """Train continuous SAC with a conservative penalty on Q-values.

    Args:
        actor: Network predicting Gaussian means and log standard deviations.
        critics: Two Q-networks accepting both individual and batched candidate actions.
        cql_weight: Weight of the conservative gap. Zero disables the penalty.
        soft_backup: Include the entropy bonus in the Bellman target.
        temperature: Log-sum-exp temperature for the conservative penalty.
        num_repeat_actions: Candidates per state from each of the policy
            and the uniform distribution.
        lagrange_threshold: Target weighted gap for an adaptive penalty multiplier.
            Omit to use a fixed penalty.
        cql_alpha_lr: Learning rate for the log penalty multiplier.
        alpha_min: Lower bound on the adaptive multiplier.
        alpha_max: Upper bound on the adaptive multiplier.
        **opts: SAC options. Its entropy coefficient ``alpha`` is separate
            from the conservative penalty multiplier.
    """

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        cql_weight: float = 1.0,
        soft_backup: bool = False,
        temperature: float = 1.0,
        num_repeat_actions: int = 10,
        lagrange_threshold: float | None = None,
        cql_alpha_lr: float = 1e-4,
        alpha_min: float = 0.0,
        alpha_max: float = 1e6,
        **opts: Unpack[_SACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not (0 <= cql_weight < math.inf and 0 < temperature < math.inf):
            raise ValueError("invalid conservative weight or temperature")
        if type(num_repeat_actions) is not int or num_repeat_actions < 1:
            raise ValueError("expected a positive number of CQL candidates")
        self.cql_weight, self.temperature = cql_weight, temperature
        self._soft_backup = soft_backup
        self.num_repeat_actions = num_repeat_actions
        self.lagrange_threshold = lagrange_threshold
        if lagrange_threshold is not None:
            if not math.isfinite(lagrange_threshold) or not 0 < cql_alpha_lr < math.inf:
                raise ValueError("invalid Lagrange threshold or learning rate")
            if not 0 <= alpha_min < alpha_max < math.inf:
                raise ValueError("invalid CQL multiplier bounds")
            self.log_min = math.log(alpha_min) if alpha_min else -math.inf
            self.log_max = math.log(alpha_max)
            initial = min(self.log_max, max(self.log_min, 0.0))
            self.cql_log_alpha = nn.Parameter(torch.tensor(initial, device=self.device))
            self.cql_alpha_optim = Adam([self.cql_log_alpha], lr=cql_alpha_lr)

    def penalty(self, x: Input, q: Tensor) -> Tensor:
        """Estimate the weighted Q gap using policy and uniform proposals."""
        with torch.no_grad():
            act_BRA, logp_BR, _ = self.draw(x, candidates=self.num_repeat_actions)
            uniform_BRA = torch.empty_like(act_BRA).uniform_(-1, 1)
        # CQL Appendix F estimates the integral by averaging exp(Q / T) / density.
        # K = 2R candidates per row, R from each proposal. q has shape [C, B].
        log_uniform_BR = torch.full_like(logp_BR, -act_BRA.shape[-1] * math.log(2))
        q_CBK = self.values(self.critics, x, torch.cat([act_BRA, uniform_BRA], 1))
        log_density_BK = torch.cat([logp_BR, log_uniform_BR], 1)
        scores_CBK = (q_CBK - q[..., None]) / self.temperature - log_density_BK
        log_mean_CB = scores_CBK.logsumexp(-1) - math.log(scores_CBK.size(-1))
        return self.cql_weight * self.temperature * log_mean_CB

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        """Tune the optional temperature before weighting the actor's current draw."""
        q, logp = self.policy_terms(self.critics, x, valid, self.actor_mode)
        # The CQL authors tune log alpha before weighting this draw in the actor loss.
        stats = {} if self.target_entropy is None else self._tune(self.log_alpha, logp)
        stats["actor"] = optimize(self.actor_optim, self.actor_loss(q, logp))
        return stats

    def update_critic(
        self, batch: Columns, x: Input, y: Input, q: Tensor, td: Tensor
    ) -> dict[str, float]:
        """Fit Bellman targets with the conservative penalty and optional dual update."""
        if self.cql_weight == 0:
            return super().update_critic(batch, x, y, q, td)
        weight = batch.get("weight")
        gaps_CB = self.penalty(x, q)
        stats = {}
        if self.lagrange_threshold is None:
            penalty = weighted(gaps_CB, weight)
        else:
            # The budget and Q gap refer to the same distribution of states.
            gap = weighted(gaps_CB - self.lagrange_threshold, weight)
            multiplier = self.cql_log_alpha.exp()
            stats["cql_alpha_loss"] = optimize(self.cql_alpha_optim, -multiplier * gap.detach())
            with torch.no_grad():
                self.cql_log_alpha.clamp_(self.log_min, self.log_max)
            stats["cql_alpha"] = multiplier.detach().item()
            penalty = multiplier.detach() * gap
        stats["critic"] = optimize(self.critic_optim, weighted(td.square(), weight) + 2 * penalty)
        return stats


class BCQPolicy(_ActorCritic):
    """Learn a continuous behavior model and perturb its sampled actions.

    Args:
        obs_dim: Observation width.
        act_dim: Number of normalized action coordinates.
        net: Factory called as ``net(obs_dim, output_dim, cond=width)``.
            A recurrent decoder must advance memory from observations alone.
            It uses the latent input only to produce the current candidates.
        optim: Factory for the autoencoder and default for actor and critics.
        lmbda: Weight of the smaller target Q-value in the twin-critic mixture.
        phi: Maximum perturbation of a normalized action coordinate.
        kl_weight: Weight of the latent KL loss relative to reconstruction.
        forward_sampled_times: Candidates scored when choosing an action.
        num_sampled_action: Candidates used to form the bootstrap target.
        latent_dim: Latent width. Omit to use twice the action dimension.
        latent_clip: Bound on the sampled prior coordinates.
        **opts: Actor-critic and n-step options.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        net: Callable[..., nn.Module] = MLP,
        *,
        optim: OptimizerFactory = Adam,
        lmbda: float = 0.75,
        phi: float = 0.05,
        kl_weight: float = 0.5,
        forward_sampled_times: int = 10,
        num_sampled_action: int = 10,
        latent_dim: int | None = None,
        latent_clip: float = 0.5,
        **opts: Unpack[_BCQArgs],
    ) -> None:
        latent = 2 * act_dim if latent_dim is None else latent_dim
        if any(
            type(n) is not int or n < 1 for n in (forward_sampled_times, num_sampled_action, latent)
        ):
            raise ValueError("invalid BCQ candidate count or latent dimension")
        if not 0 <= lmbda <= 1 or not all(0 <= v < math.inf for v in (phi, kl_weight, latent_clip)):
            raise ValueError("invalid BCQ coefficient")
        actor = net(obs_dim, act_dim, cond=act_dim)
        super().__init__(
            actor,
            [net(obs_dim, 1, cond=act_dim) for _ in range(2)],
            optim=optim,
            **opts,
        )
        self.latent, self.latent_clip = latent, latent_clip
        self.lmbda, self.phi, self.kl_weight = lmbda, phi, kl_weight
        self.forward_sampled_times, self.num_sampled_action = (
            forward_sampled_times,
            num_sampled_action,
        )
        self.encoder = net(obs_dim, 2 * self.latent, cond=act_dim)
        self.decoder = net(obs_dim, act_dim, cond=self.latent)
        self.vae_optim = optim(nn.ModuleList([self.encoder, self.decoder]).parameters())

    def perturb(
        self,
        actor: nn.Module,
        x: Input,
        candidates: int | None = None,
        d: State = None,
        h: State = None,
    ) -> tuple[Tensor, State, State]:
        """Decode latent samples, perturb the actions and return both next memories."""
        shape = (batch_size(x),) if candidates is None else (batch_size(x), candidates)
        z = torch.randn(*shape, self.latent, device=self.device).clamp(
            -self.latent_clip, self.latent_clip
        )
        raw, d = _forward(self.decoder, x, d, action=z, history_action=None)
        a = raw.tanh().detach()
        delta, h = _forward(actor, x, h, action=a)
        return (a + self.phi * delta.tanh()).clamp(-1, 1), d, h

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Select the first critic's best candidate and carry memory for the chosen action."""
        d0, h0, c0 = split_state(state, 3)
        act_BKA, d, h = self.perturb(self.actor, obs, self.forward_sampled_times, d0, h0)
        scores, c = _forward(self.critics[0], obs, c0, action=act_BKA)
        chosen_BA = index(act_BKA, scores.squeeze(-1).argmax(-1))
        # Only actor and critic memory can depend on the chosen action.
        if h is not None:
            _, h = _forward(self.actor, obs, h0, action=chosen_BA)
        if c is not None:
            _, c = _forward(self.critics[0], obs, c0, action=chosen_BA)
        return chosen_BA, states(d, h, c)

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Maximize the weighted twin-critic value over sampled candidate actions."""
        assert self.actor_old is not None
        act_BKA, _, _ = self.perturb(self.actor_old, y, candidates=self.num_sampled_action)
        q_CBK = self.values(self.critics_old, y, act_BKA)
        value_BK = self.lmbda * q_CBK.amin(0) + (1 - self.lmbda) * q_CBK.amax(0)
        return value_BK.amax(-1)

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        """Optimize perturbations against the first critic with the decoder held fixed."""
        actions, _, _ = self.perturb(self.actor, x)
        return -_forward(self.critics[0], x, action=actions)[0].mean()

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        """Take one step on the perturbation network."""
        return {"actor": optimize(self.actor_optim, self.actor_loss(x, a, valid))}

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        """Fit the autoencoder before updating the critics and the perturbation network."""
        a = batch["act"]
        mu, log_std = _forward(self.encoder, x, action=a)[0].chunk(2, -1)
        log_std = log_std.clamp(-4, 15)
        z = mu + log_std.exp() * torch.randn_like(mu)
        kl = (mu.square() + (2 * log_std).exp() - 1 - 2 * log_std).mean(-1) / 2
        raw, _ = _forward(self.decoder, x, action=z, history_action=None)
        mse = _action_mse(raw.tanh(), a)
        vae = optimize(self.vae_optim, weighted(mse + self.kl_weight * kl, batch.get("weight")))
        metrics, error = super().optimize_batch(batch, x, returns)
        return dict(metrics, vae=vae), error


class DiscreteBCQPolicy(DQNPolicy):
    """Restrict discrete Q-learning to actions supported by the demonstrations.

    Args:
        model: Predicts Q-values for each action.
        imitator: Predicts behavior logits for the same actions.
        unlikely_action_threshold: Keep actions whose probability relative
            to the most likely legal action exceeds this threshold. Zero
            admits every legal action. One keeps all ties for the maximum.
        imitation_logits_penalty: Weight on the mean squared legal logits.
        optim: Factory for the separate Q and imitation optimizers.
        **opts: DQN return and target options. Exploration starts at zero.
    """

    def __init__(
        self,
        model: nn.Module,
        imitator: nn.Module,
        *,
        unlikely_action_threshold: float = 0.3,
        imitation_logits_penalty: float = 0.0,
        optim: OptimizerFactory = Adam,
        **opts: Unpack[_DiscreteBCQArgs],
    ) -> None:
        super().__init__(model, eps=0, clip_loss_grad=True, optim=optim, **opts)
        if not 0 <= unlikely_action_threshold <= 1:
            raise ValueError("expected a relative threshold in [0, 1]")
        self.unlikely_action_threshold = unlikely_action_threshold
        if not 0 <= imitation_logits_penalty < math.inf:
            raise ValueError("invalid imitation logit penalty")
        self.imitation_logits_penalty = imitation_logits_penalty
        self.imitator, self.imitator_optim = imitator, optim(imitator.parameters())

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        behavior, q = split_state(state)
        logits, behavior = _forward(self.imitator, obs, behavior)
        value, q = _forward(net, obs, q)
        threshold = self.unlikely_action_threshold
        if threshold:
            logits = masked(logits, valid)
            relative = logits - logits.amax(-1, keepdim=True)
            valid = relative > math.log(threshold) if threshold < 1 else relative == 0
        return masked(value, valid), states(behavior, q)

    def _fit(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        metrics, error = super()._fit(batch, x, returns)
        a = discrete_action(batch["act"])
        logits = masked(_forward(self.imitator, x)[0], mask(batch.get("info", {})))
        ce = F.cross_entropy(logits, a, reduction="none")
        if self.imitation_logits_penalty:
            legal = torch.isfinite(logits)
            norm = logits.masked_fill(~legal, 0).square().sum(-1) / legal.sum(-1)
            ce = ce + self.imitation_logits_penalty * norm
        bc = optimize(self.imitator_optim, weighted(ce, batch.get("weight")))
        return {"loss/q": metrics["loss"], "loss/bc": bc}, error


class DiscreteCQLPolicy(QRDQNPolicy):
    """Add a conservative penalty on mean action values to quantile regression.

    Args:
        model: Predicts fixed quantiles as in QR-DQN.
        num_quantiles: Number of quantiles per action.
        min_q_weight: Weight of the cross-entropy of mean Q-values against data actions.
        **opts: DQN options. Here ``is_double`` defaults to False.
    """

    def __init__(
        self,
        model: nn.Module,
        num_quantiles: int = 200,
        *,
        min_q_weight: float = 10.0,
        **opts: Unpack[_DQNArgs],
    ) -> None:
        opts.setdefault("is_double", False)
        super().__init__(model, num_quantiles, **opts)
        if not 0 <= min_q_weight < math.inf:
            raise ValueError("invalid conservative weight")
        self.min_q_weight = min_q_weight

    def _fit(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        out, target_BM = self._prediction_and_target(x, returns)
        a = discrete_action(batch["act"])
        valid = mask(batch.get("info", {}))
        td, priority = self.quantile_loss(out, a, target_BM, valid)
        loss = weighted(td, batch.get("weight"))
        if self.min_q_weight:
            q_BA = masked(out["q"].mean(-1), valid)
            loss = loss + self.min_q_weight * F.cross_entropy(q_BA, a)
        return {"loss": optimize(self.optim, loss)}, priority


class DiscreteCRRPolicy(_ActorCritic):
    """Fit a categorical policy with critic-weighted behavior cloning.

    Args:
        actor: Predicts one logit per action.
        critics: One categorical critic or one or more scalar critics.
        policy_improvement_mode: Weight by positive advantage (``binary``),
            a clipped exponential (``exp``), or equally (``all``).
        beta: Temperature for exponential weights.
        ratio_upper_bound: Maximum exponential weight.
        target_update_freq: Update interval for the target actor and critic.
        num_atoms: Atoms per action for a categorical critic. Omit for scalar Q-values.
        v_min: Lower endpoint of the categorical support.
        v_max: Upper endpoint of the categorical support.
        **opts: Shared actor-critic and n-step options. Here ``tau`` defaults to 1.
    """

    critic_count = None
    critic_coef = 0.5
    support: Tensor | None

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        policy_improvement_mode: Literal["binary", "exp", "all"] = "exp",
        beta: float = 1.0,
        ratio_upper_bound: float = 20.0,
        target_update_freq: int = 100,
        num_atoms: int | None = None,
        v_min: float = 0.0,
        v_max: float = 100.0,
        **opts: Unpack[_ACArgs],
    ) -> None:
        opts.setdefault("tau", 1.0)
        super().__init__(actor, critics, **opts)
        if type(target_update_freq) is not int or target_update_freq < 1:
            raise ValueError("expected a positive target_update_freq")
        self.target_update_freq = target_update_freq
        if policy_improvement_mode not in ("binary", "exp", "all"):
            raise ValueError("unknown CRR policy improvement mode")
        if not (0 < beta < math.inf and 0 < ratio_upper_bound < math.inf):
            raise ValueError("invalid CRR temperature or weight bound")
        self.policy_improvement_mode = policy_improvement_mode
        self.beta, self.ratio_upper_bound = beta, ratio_upper_bound
        if num_atoms is not None and len(self.critics) != 1:
            raise ValueError("categorical CRR requires one distributional critic")
        support = None if num_atoms is None else _support(num_atoms, v_min, v_max, self.device)
        self.register_buffer("support", support)

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Sample a legal action in training and pick the most likely one in evaluation."""
        return _categorical_action(self.actor, obs, state, valid, self.training)

    def _mean_q(self, net: nn.Module, x: Input) -> Tensor:
        q = _forward(net, x)[0]
        if self.support is None:
            return q
        return q.view(len(q), -1, len(self.support)).softmax(-1) @ self.support

    def values(self, nets: Iterable[nn.Module], x: Input, a: Tensor) -> Tensor:
        """Select one expected action value per critic and row."""
        return torch.stack([index(self._mean_q(net, x), a) for net in nets])

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Average target values under the masked target policy."""
        assert self.actor_old is not None
        if self.support is not None:
            return self._target_distribution(y, valid) @ self.support
        return _categorical_terms(self.actor_old, self.critics_old, y, valid)[0]

    def _target_distribution(self, y: Input, valid: Tensor | None) -> Tensor:
        assert self.actor_old is not None and self.support is not None
        prob_BA1 = masked(_forward(self.actor_old, y)[0], valid).softmax(-1).unsqueeze(-1)
        logits_BAZ = _forward(self.critics_old[0], y)[0].view(len(prob_BA1), -1, len(self.support))
        return (prob_BA1 * logits_BAZ.softmax(-1).masked_fill(prob_BA1 == 0, 0)).sum(1)

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        """Fit the actor before the critic and refresh the targets on schedule."""
        loss = self.actor_loss(x, batch["act"], mask(batch.get("info", {})))
        actor = optimize(self.actor_optim, loss)
        if self.support is None:
            stats, priority = self._step_critic(batch, x, returns)
        else:
            with torch.no_grad():
                prob_BZ = self._target_distribution(returns.obs_next, returns.mask_next)
            logits_BAZ = _forward(self.critics[0], x)[0].view(len(prob_BZ), -1, len(self.support))
            ce, priority = _categorical_loss(
                self.support, index(logits_BAZ, batch["act"]), prob_BZ, returns
            )
            stats = {"critic": optimize(self.critic_optim, weighted(ce, batch.get("weight")))}
            self.updates += 1
        if self.updates % self.target_update_freq == 0:
            self._sync_targets()
        return dict(stats, actor=actor), priority

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        """Weight recorded log probabilities using the selected improvement rule."""
        a = discrete_action(a)
        logp = masked(_forward(self.actor, x)[0], valid).log_softmax(-1)
        chosen = index(logp, a)
        if self.policy_improvement_mode == "all":
            return -chosen.mean()
        with torch.no_grad():
            prob = logp.exp()
            q = self._mean_q(self.critics[0], x)
            expected = (prob * q.masked_fill(prob == 0, 0)).sum(-1)
            advantage = index(q, a) - expected
            if self.policy_improvement_mode == "binary":
                weight = advantage > 0
            else:
                weight = (advantage / self.beta).exp().clamp_max(self.ratio_upper_bound)
        return -(chosen.masked_fill(weight == 0, 0) * weight).mean()
