import numpy as np
import pytest
import torch

from tianshou.algorithm.modelfree.sac import Alpha, AutoAlpha, FixedAlpha, TRealScalar
from tianshou.algorithm.optim import AdamOptimizerFactory, TorchOptimizerFactory

SCALARS: list[TRealScalar] = [np.uint64(1), np.float32(0.2), np.float64(100), np.longdouble(100)]


@pytest.mark.parametrize("alpha", [0, 1, 0.2, *SCALARS])
def test_alpha_from_real_number(alpha: TRealScalar) -> None:
    result = Alpha.from_float_or_instance(alpha)
    assert isinstance(result, FixedAlpha)
    assert result.value == float(alpha)
    assert type(result.value) is float
    assert Alpha.from_float_or_instance(result) is result


@pytest.mark.parametrize("alpha", [True, "0.2", None, 1 + 2j, np.timedelta64(1, "ns")])
def test_alpha_rejects_other_types(alpha: object) -> None:
    with pytest.raises(ValueError):
        Alpha.from_float_or_instance(alpha)  # type: ignore[arg-type]


@pytest.mark.parametrize("log_alpha", [0, 0.0, np.int64(0), np.int64(-1), *SCALARS])
def test_auto_alpha_accepts_real_log_alpha(log_alpha: TRealScalar) -> None:
    # with entropy 0 and target entropy -1 the gradient of log_alpha is 1
    optim = TorchOptimizerFactory(torch.optim.SGD, lr=0.25)
    alpha = AutoAlpha(-1.0, log_alpha, optim)
    assert alpha.value == pytest.approx(np.exp(float(log_alpha)))
    alpha.update(torch.zeros(1))
    assert alpha.value == pytest.approx(np.exp(float(log_alpha) - 0.25))


@pytest.mark.parametrize("log_alpha", [False, 1 + 2j])
def test_auto_alpha_rejects_other_types(log_alpha: object) -> None:
    with pytest.raises(ValueError):
        AutoAlpha(-1.0, log_alpha, AdamOptimizerFactory())  # type: ignore[arg-type]
