"""PyTorch networks and output heads."""

from .common import MLP, Recurrent
from .discrete import (
    Atari,
    Dueling,
    IntrinsicCuriosityModule,
    NoisyLinear,
    QuantileHead,
)

__all__ = [
    "Atari",
    "Dueling",
    "IntrinsicCuriosityModule",
    "MLP",
    "NoisyLinear",
    "QuantileHead",
    "Recurrent",
]
