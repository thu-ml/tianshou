from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tianshou.utils.lagged_network import (
    EvalModeModuleWrapper,
    LaggedNetworkCollection,
    polyak_parameter_update,
)
from tianshou.utils.net.common import MLP


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("tau", [0.0, 1e-4, 0.005, 0.5, 1.0])
def test_polyak_update_equivalence_dtypes(dtype: torch.dtype, tau: float) -> None:
    torch.manual_seed(0)
    src = MLP(input_dim=8, output_dim=4, hidden_sizes=[16, 16]).to(dtype=dtype)
    tgt = deepcopy(src)
    for p in src.parameters():
        p.data.add_(0.25)
    ref_tgt = deepcopy(tgt)

    polyak_parameter_update(tgt, src, tau)

    tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    for tp, rp, sp in zip(tgt.parameters(), ref_tgt.parameters(), src.parameters(), strict=True):
        expected = tau * sp.data + (1.0 - tau) * rp.data if tau > 0.0 else rp.data
        torch.testing.assert_close(tp.data, expected, rtol=tol, atol=tol)


def test_polyak_update_heterogeneous_dtypes_scalar_and_complex() -> None:
    torch.manual_seed(1)

    class MixedModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p32 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
            self.p64 = nn.Parameter(torch.randn(3, 5, dtype=torch.float64))
            self.scalar = nn.Parameter(torch.tensor(1.25, dtype=torch.float32))
            self.pc = nn.Parameter(torch.randn(2, 2, dtype=torch.complex64))

    src = MixedModule()
    tgt = deepcopy(src)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(1.0)
    ref_tgt = deepcopy(tgt)

    polyak_parameter_update(tgt, src, tau=0.05)

    for tp, rp, sp in zip(tgt.parameters(), ref_tgt.parameters(), src.parameters(), strict=True):
        expected = 0.05 * sp.data + 0.95 * rp.data
        torch.testing.assert_close(tp.data, expected)

    # Also verify tau == 1.0 and tau == 0.0 on mixed dtypes
    polyak_parameter_update(tgt, src, tau=1.0)
    for tp, sp in zip(tgt.parameters(), src.parameters(), strict=True):
        assert torch.equal(tp.data, sp.data)

    snap = [p.data.clone() for p in tgt.parameters()]
    for p in src.parameters():
        with torch.no_grad():
            p.add_(10.0)
    polyak_parameter_update(tgt, src, tau=0.0)
    for tp, s in zip(tgt.parameters(), snap, strict=True):
        assert torch.equal(tp.data, s)


def test_polyak_update_non_contiguous_and_empty_modules() -> None:
    empty_src = nn.Identity()
    empty_tgt = nn.Identity()
    polyak_parameter_update(empty_tgt, empty_src, tau=0.5)

    class _WeightHolder(nn.Module):
        def __init__(self, weight: nn.Parameter) -> None:
            super().__init__()
            self.w = weight

    torch.manual_seed(2)
    src = _WeightHolder(nn.Parameter(torch.randn(6, 6).t()))  # non-contiguous view
    tgt = deepcopy(src)
    with torch.no_grad():
        src.w.add_(2.0)
    ref = tgt.w.data.clone()
    polyak_parameter_update(tgt, src, tau=0.1)
    torch.testing.assert_close(tgt.w.data, 0.1 * src.w.data + 0.9 * ref)


def test_polyak_update_tied_parameters_updated_once() -> None:
    torch.manual_seed(3)
    src = nn.Module()
    shared_src = nn.Parameter(torch.zeros(4, 4))
    src.a = shared_src
    src.b = shared_src

    tgt = nn.Module()
    shared_tgt = nn.Parameter(torch.zeros(4, 4))
    tgt.a = shared_tgt
    tgt.b = shared_tgt

    with torch.no_grad():
        shared_src.fill_(1.0)
    polyak_parameter_update(tgt, src, tau=0.25)
    torch.testing.assert_close(shared_tgt.data, torch.full((4, 4), 0.25))


def test_parameter_count_mismatch_raises() -> None:
    src = nn.Linear(4, 4)
    tgt = nn.Linear(4, 4, bias=False)
    with pytest.raises(ValueError, match="zip"):
        polyak_parameter_update(tgt, src, tau=0.5)
    with pytest.raises(ValueError, match="zip"):
        polyak_parameter_update(tgt, src, tau=0.0)

    col = LaggedNetworkCollection()
    col.add_lagged_network(src)
    # Replace first pair's target with a biasless linear to create a count mismatch
    col._lagged_network_pairs[0].target = tgt
    col.add_lagged_network(src)
    with pytest.raises(ValueError, match="zip"):
        col.polyak_parameter_update(0.5)
    with pytest.raises(ValueError, match="zip"):
        col.full_parameter_update()


def test_lagged_network_collection_multi_step_equivalence() -> None:
    torch.manual_seed(4)
    sources = [MLP(input_dim=6, output_dim=2, hidden_sizes=[16, 16]) for _ in range(3)]
    col = LaggedNetworkCollection()
    wrappers = [col.add_lagged_network(s) for s in sources]
    ref_targets = [deepcopy(w.module) for w in wrappers]

    for step in range(1, 21):
        tau = 0.005 * step
        with torch.no_grad():
            for s in sources:
                for p in s.parameters():
                    p.add_(0.01)
        col.polyak_parameter_update(tau)
        for rt, rs in zip(ref_targets, sources, strict=True):
            for tp, sp in zip(rt.parameters(), rs.parameters(), strict=True):
                tp.data.copy_(tau * sp.data + (1.0 - tau) * tp.data)

    for w, rt in zip(wrappers, ref_targets, strict=True):
        for tp, rp in zip(w.module.parameters(), rt.parameters(), strict=True):
            torch.testing.assert_close(tp.data, rp.data, rtol=1e-5, atol=1e-6)

    # Full update resets targets to exact copies
    col.full_parameter_update()
    for w, s in zip(wrappers, sources, strict=True):
        for tp, sp in zip(w.module.parameters(), s.parameters(), strict=True):
            assert torch.equal(tp.data, sp.data)


def _all_eval(module: nn.Module) -> bool:
    return all(not m.training for m in module.modules())


def _is_training(module: nn.Module) -> bool:
    return module.training


def test_eval_mode_wrapper_semantics_and_fast_path() -> None:
    torch.manual_seed(5)
    net = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2))
    net.train(True)
    wrapper = EvalModeModuleWrapper(net)
    assert _all_eval(net)

    # train() and eval() keep the wrapped module in eval mode without calling module.eval() redundantly
    eval_spy = patch.object(net, "eval", wraps=net.eval)
    with eval_spy as mock_eval:
        assert _all_eval(net)
        x = torch.randn(3, 4)
        wrapper.eval()
        out1 = wrapper(x)
        out2 = wrapper(x)
        torch.testing.assert_close(out1, out2)
        wrapper.train(True)
        assert wrapper.training
        assert _all_eval(net)
        assert int(mock_eval.call_count) == 0

    # If the wrapped module was externally switched to train mode, both train() and forward() restore eval
    net.train(True)
    assert net.training
    _ = wrapper(x)
    assert _all_eval(net)

    net.train(True)
    wrapper.eval()
    assert _all_eval(net)

    # Extra child module directly attached to wrapper follows wrapper's train(True)
    extra = nn.Dropout(0.5)
    wrapper.extra = extra
    wrapper.train(True)
    assert extra.training
    assert _all_eval(net)


def test_eval_mode_wrapper_extra_child_eval_after_train() -> None:
    net = nn.Linear(4, 2)
    wrapper = EvalModeModuleWrapper(net)
    extra = nn.Dropout(0.5)
    wrapper.extra = extra
    wrapper.train(True)
    assert _is_training(extra)
    wrapper.eval()
    assert not _is_training(extra)
    assert _all_eval(net)
