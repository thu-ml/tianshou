import copy

import pytest
import torch
import torch.nn.functional as F

from tianshou.utils.net.discrete import NoisyLinear


def _dense_noisy_linear_forward(layer: NoisyLinear, x: torch.Tensor) -> torch.Tensor:
    weight = layer.mu_W + layer.sigma_W * torch.outer(layer.eps_q, layer.eps_p)
    bias = layer.mu_bias + layer.sigma_bias * layer.eps_q
    return F.linear(x, weight, bias)


@pytest.mark.parametrize(
    ("in_features", "out_features", "shape", "dtype"),
    [
        # Factorized branch: batch_size <= min(out_features, 32)
        (16, 12, (16,), torch.float32),
        (16, 12, (1, 16), torch.float32),
        (64, 64, (16, 64), torch.float32),
        (64, 64, (32, 64), torch.float32),
        (64, 64, (4, 8, 64), torch.float32),
        (64, 1, (32, 64), torch.float32),
        (1, 8, (32, 1), torch.float32),
        (64, 32, (0, 64), torch.float32),
        (512, 1024, (32, 512), torch.float32),
        # Fused addcmul branch: batch_size > min(out_features, 32)
        (16, 12, (13, 16), torch.float32),
        (64, 64, (64, 64), torch.float32),
        (64, 64, (128, 64), torch.float32),
        (32, 16, (4, 9, 32), torch.float32),
        (64, 1, (2, 64), torch.float32),
        (64, 64, (32, 64), torch.float64),
        (64, 64, (64, 64), torch.float64),
        (64, 64, (16, 64), torch.bfloat16),
        (64, 64, (64, 64), torch.bfloat16),
    ],
)
def test_noisy_linear_forward_matches_dense_reference(
    in_features: int,
    out_features: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(17)
    layer = NoisyLinear(in_features, out_features).to(dtype=dtype).train()
    x = torch.randn(shape, dtype=dtype)
    actual = layer(x)
    expected = _dense_noisy_linear_forward(layer, x)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    ("in_features", "out_features", "shape"),
    [
        (32, 48, (16, 32)),
        (32, 48, (4, 8, 32)),
        (48, 256, (32, 48)),
        (32, 16, (32, 32)),
        (32, 16, (64, 32)),
        (64, 1, (8, 64)),
    ],
)
def test_noisy_linear_backward_matches_dense_reference(
    in_features: int,
    out_features: int,
    shape: tuple[int, ...],
) -> None:
    torch.manual_seed(23)
    layer_opt = NoisyLinear(in_features, out_features).train()
    layer_ref = copy.deepcopy(layer_opt)

    x_opt = torch.randn(shape, requires_grad=True)
    x_ref = x_opt.detach().clone().requires_grad_(True)
    grad_out = torch.randn((*shape[:-1], out_features))

    y_opt = layer_opt(x_opt)
    y_ref = _dense_noisy_linear_forward(layer_ref, x_ref)
    y_opt.backward(grad_out)
    y_ref.backward(grad_out)

    atol = 1e-4
    rtol = 1e-4
    torch.testing.assert_close(y_opt, y_ref, atol=1e-5, rtol=1e-5)
    assert x_opt.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
    for name in ("mu_W", "sigma_W", "mu_bias", "sigma_bias"):
        p_opt = getattr(layer_opt, name)
        p_ref = getattr(layer_ref, name)
        assert p_opt.grad is not None and p_ref.grad is not None
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=atol, rtol=rtol)
    assert layer_opt.eps_p.grad is None
    assert layer_opt.eps_q.grad is None


def test_noisy_linear_eval_mode_and_manual_noise_override() -> None:
    torch.manual_seed(31)
    layer = NoisyLinear(16, 8).eval()
    layer.eps_p.zero_()
    layer.eps_q.zero_()
    x = torch.randn(4, 16)

    # Eval mode ignores eps_p / eps_q and uses only mean parameters
    y_eval = layer(x)
    torch.testing.assert_close(y_eval, F.linear(x, layer.mu_W, layer.mu_bias))

    # Training mode reacts immediately to manual noise edits on both batch paths
    layer.train()
    with torch.no_grad():
        layer.mu_W.zero_()
        layer.mu_bias.zero_()
        layer.sigma_W.zero_()
        layer.sigma_bias.zero_()
        layer.sigma_bias[-1] = 2.5
        layer.eps_q[-1] = -1.0

    for batch_size in (1, 8, 64):
        out = layer(torch.randn(batch_size, 16))
        torch.testing.assert_close(out[:, :-1], torch.zeros(batch_size, 7))
        torch.testing.assert_close(out[:, -1], torch.full((batch_size,), -2.5))
