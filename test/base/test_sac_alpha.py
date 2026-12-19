import numpy as np
import pytest

from tianshou.algorithm.modelfree.sac import Alpha, AutoAlpha, FixedAlpha
from tianshou.algorithm.optim import AdamOptimizerFactory


@pytest.mark.parametrize("alpha", [0, 1, np.float32(0.2), 0.2])
def test_alpha_from_real_number(alpha: float) -> None:
    result = Alpha.from_float_or_instance(alpha)
    assert isinstance(result, FixedAlpha)
    assert result.value == pytest.approx(float(alpha))
    assert isinstance(result.value, float)


def test_alpha_from_instance_is_returned_unchanged() -> None:
    alpha = FixedAlpha(0.5)
    assert Alpha.from_float_or_instance(alpha) is alpha


@pytest.mark.parametrize("alpha", [True, "0.2", None])
def test_alpha_rejects_other_types(alpha: object) -> None:
    with pytest.raises(ValueError):
        Alpha.from_float_or_instance(alpha)  # type: ignore[arg-type]


@pytest.mark.parametrize("log_alpha", [0, np.int64(0), 0.0])
def test_auto_alpha_accepts_real_log_alpha(log_alpha: float) -> None:
    auto_alpha = AutoAlpha(target_entropy=-1.0, log_alpha=log_alpha, optim=AdamOptimizerFactory())
    assert auto_alpha.value == pytest.approx(1.0)
