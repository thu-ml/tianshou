import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Categorical, Independent, Normal

from tianshou.utils.net.common import MLP, Net
from tianshou.utils.net.continuous import (
    VAE,
    ContinuousActorDeterministic,
    ContinuousActorProbabilistic,
    RecurrentActorProb,
    RecurrentCritic,
)
from tianshou.utils.net.discrete import CosineEmbeddingNetwork, FractionProposalNetwork


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cosine_embedding_equivalence_and_state_dict(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    num_cosines, emb_dim = 32, 48
    net = CosineEmbeddingNetwork(num_cosines=num_cosines, embedding_dim=emb_dim).to(dtype=dtype)
    assert "_i_pi" not in net.state_dict()
    taus = torch.rand(12, 8, dtype=dtype)

    i_pi_ref = np.pi * torch.arange(start=1, end=num_cosines + 1, dtype=dtype).view(
        1, 1, num_cosines
    )
    cos_ref = torch.cos(taus.view(12, 8, 1) * i_pi_ref).view(12 * 8, num_cosines)
    out_ref = net.net(cos_ref).view(12, 8, emb_dim)
    out_opt = net(taus)

    tol = 1e-12 if dtype == torch.float64 else 1e-6
    torch.testing.assert_close(out_opt, out_ref, rtol=tol, atol=tol)

    # Converting float32 -> float64 refreshes exact float64 pi * i frequencies (0.0 error vs ref)
    net_f64 = CosineEmbeddingNetwork(num_cosines=num_cosines, embedding_dim=emb_dim).double()
    net_f64.load_state_dict(net.state_dict())
    taus_f64 = taus.double()
    i_pi_f64 = np.pi * torch.arange(start=1, end=num_cosines + 1, dtype=torch.float64).view(
        1, 1, num_cosines
    )
    cos_ref_f64 = torch.cos(taus_f64.view(12, 8, 1) * i_pi_f64).view(12 * 8, num_cosines)
    out_ref_f64 = net_f64.net(cos_ref_f64).view(12, 8, emb_dim)
    torch.testing.assert_close(net_f64(taus_f64), out_ref_f64, rtol=1e-12, atol=1e-12)

    # Round-tripping float32 -> float64 -> float32 preserves exact cosine frequencies
    net_f32_ref = net_f64.float()
    net_rt = CosineEmbeddingNetwork(num_cosines=num_cosines, embedding_dim=emb_dim)
    net_rt.load_state_dict(net_f32_ref.state_dict())
    net_rt.double().float()
    taus_f32 = taus.float()
    out_rt = net_rt(taus_f32)
    torch.testing.assert_close(out_rt, net_f32_ref(taus_f32), rtol=0.0, atol=0.0)

    # Legacy unpickled instance without _i_pi buffer restores it transparently
    state = net_rt.__dict__.copy()
    state["_buffers"] = {k: v for k, v in net_rt._buffers.items() if k != "_i_pi"}
    restored = CosineEmbeddingNetwork.__new__(CosineEmbeddingNetwork)
    restored.__setstate__(state)
    torch.testing.assert_close(restored(taus_f32), out_rt, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_fraction_proposal_network_equivalence(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    num_fractions, emb_dim = 16, 32
    fpn = FractionProposalNetwork(num_fractions=num_fractions, embedding_dim=emb_dim).to(
        dtype=dtype
    )
    emb1 = torch.randn(10, emb_dim, dtype=dtype, requires_grad=True)
    emb2 = emb1.detach().clone().requires_grad_(True)

    # Reference using torch.distributions.Categorical
    dist = Categorical(logits=fpn.net(emb1))
    taus_ref = F.pad(torch.cumsum(dist.probs, dim=1), (1, 0))
    tau_hats_ref = (taus_ref[:, :-1] + taus_ref[:, 1:]).detach() / 2.0
    ent_ref = dist.entropy()

    taus_opt, tau_hats_opt, ent_opt = fpn(emb2)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(taus_opt, taus_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(tau_hats_opt, tau_hats_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(ent_opt, ent_ref, rtol=tol, atol=tol)

    (taus_ref.sum() + ent_ref.sum()).backward()
    (taus_opt.sum() + ent_opt.sum()).backward()
    assert emb1.grad is not None and emb2.grad is not None
    torch.testing.assert_close(emb2.grad, emb1.grad, rtol=tol, atol=tol)


def test_fraction_proposal_network_neg_inf_logits() -> None:
    fpn = FractionProposalNetwork(num_fractions=3, embedding_dim=4)
    with torch.no_grad():
        fpn.net.weight.zero_()
        fpn.net.bias.copy_(torch.tensor([0.0, float("-inf"), 1.0]))
    emb1 = torch.randn(5, 4, requires_grad=True)
    emb2 = emb1.detach().clone().requires_grad_(True)

    dist = Categorical(logits=fpn.net(emb1))
    taus_ref = F.pad(torch.cumsum(dist.probs, dim=1), (1, 0))
    ent_ref = dist.entropy()

    taus_opt, _, ent_opt = fpn(emb2)
    assert not torch.isnan(ent_opt).any()
    torch.testing.assert_close(taus_opt, taus_ref)
    torch.testing.assert_close(ent_opt, ent_ref)

    ent_ref.sum().backward()
    ent_opt.sum().backward()
    assert emb1.grad is not None and emb2.grad is not None
    assert not torch.isnan(emb2.grad).any()
    torch.testing.assert_close(emb2.grad, emb1.grad)


@pytest.mark.parametrize("conditioned_sigma", [False, True])
@pytest.mark.parametrize("unbounded", [False, True])
@pytest.mark.parametrize("max_action", [1.0, 2.5])
def test_continuous_actor_probabilistic_equivalence(
    conditioned_sigma: bool,
    unbounded: bool,
    max_action: float,
) -> None:
    torch.manual_seed(2)
    actor = ContinuousActorProbabilistic(
        preprocess_net=Net(state_shape=6, hidden_sizes=[16]),
        action_shape=3,
        max_action=1.0 if unbounded else max_action,
        unbounded=unbounded,
        conditioned_sigma=conditioned_sigma,
    )
    obs = torch.randn(32, 6)
    (mu_opt, sigma_opt), _ = actor(obs)

    # Reference forward
    logits, _ = actor.preprocess(obs, None)
    mu_ref = actor.mu(logits)
    if not unbounded:
        mu_ref = max_action * torch.tanh(mu_ref)
    if conditioned_sigma:
        sigma_ref = torch.clamp(actor.sigma(logits), min=-20, max=2).exp()
    else:
        sigma_ref = (actor.sigma_param.view(1, -1) + torch.zeros_like(mu_ref)).exp()

    torch.testing.assert_close(mu_opt, mu_ref)
    torch.testing.assert_close(sigma_opt, sigma_ref)
    assert sigma_opt.shape == mu_opt.shape

    # Verify gradient flow through Normal distribution and expanded sigma
    dist = Independent(Normal(loc=mu_opt, scale=sigma_opt), 1)
    act = dist.rsample()
    loss = dist.log_prob(act).mean() - act.mean()
    loss.backward()
    if conditioned_sigma:
        sigma_params = list(actor.sigma.parameters())
        assert sigma_params[0].grad is not None
        assert torch.isfinite(sigma_params[0].grad).all()
    else:
        assert actor.sigma_param.grad is not None
        assert torch.isfinite(actor.sigma_param.grad).all()

        # Check exact gradient match on unconditioned sigma_param
        actor.zero_grad(set_to_none=True)
        (mu_opt2, sigma_opt2), _ = actor(obs)
        (mu_opt2.mean() + sigma_opt2.mean()).backward()
        grad_opt = actor.sigma_param.grad.clone()

        actor.zero_grad(set_to_none=True)
        logits_ref, _ = actor.preprocess(obs, None)
        mu_ref2 = actor.mu(logits_ref)
        if not unbounded:
            mu_ref2 = max_action * torch.tanh(mu_ref2)
        sigma_ref2 = (actor.sigma_param.view(1, -1) + torch.zeros_like(mu_ref2)).exp()
        (mu_ref2.mean() + sigma_ref2.mean()).backward()
        grad_ref = actor.sigma_param.grad.clone()
        torch.testing.assert_close(grad_opt, grad_ref)


def test_recurrent_and_deterministic_actors_and_vae() -> None:
    torch.manual_seed(3)
    rec = RecurrentActorProb(
        layer_num=1,
        state_shape=(4,),
        action_shape=(3,),
        hidden_layer_size=16,
        max_action=2.0,
        conditioned_sigma=False,
    )
    obs_seq = torch.randn(8, 5, 4)
    (mu, sigma), state = rec(obs_seq)
    assert mu.shape == (8, 3)
    assert sigma.shape == (8, 3)
    assert sigma.stride(0) == 0
    assert state["hidden"].shape == (8, 1, 16)
    (mu.mean() + sigma.mean()).backward()
    assert rec.sigma_param.grad is not None and torch.isfinite(rec.sigma_param.grad).all()

    # RecurrentActorProb also accepts numpy arrays and 2D observations seamlessly
    (mu_np, sig_np), state_np = rec(np.zeros((4, 4), dtype=np.float32))
    assert mu_np.shape == (4, 3)
    assert sig_np.shape == (4, 3)
    assert state_np["hidden"].shape == (4, 1, 16)

    rc = RecurrentCritic(layer_num=1, state_shape=(4,), action_shape=(3,), hidden_layer_size=16)
    q_np = rc(np.zeros((4, 5, 4), dtype=np.float32), act=np.ones((4, 3), dtype=np.float32))
    q_t = rc(torch.zeros(4, 5, 4), act=torch.ones(4, 3))
    assert q_np.shape == (4, 1)
    torch.testing.assert_close(q_t, q_np)

    det = ContinuousActorDeterministic(
        preprocess_net=Net(state_shape=4, hidden_sizes=[16]),
        action_shape=(3,),
        max_action=1.0,
    )
    act_det, _ = det(torch.randn(8, 4))
    assert act_det.shape == (8, 3)
    assert act_det.abs().max().item() <= 1.0

    vae = VAE(
        encoder=MLP(input_dim=6, output_dim=8),
        decoder=MLP(input_dim=6, output_dim=3),
        hidden_dim=8,
        latent_dim=2,
        max_action=2.0,
    )
    s = torch.randn(16, 4)
    z = torch.randn(16, 2) * 5.0
    decoded = vae.decode(s, z)
    assert decoded.shape == (16, 3)
    assert decoded.abs().max().item() <= 2.0 + 1e-6
    sampled = vae.decode(s)
    assert sampled.shape == (16, 3)
    assert sampled.abs().max().item() <= 2.0 + 1e-6
