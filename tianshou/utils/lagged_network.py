from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Self

import torch


def _polyak_update_heterogeneous(
    tgts: list[torch.Tensor],
    srcs: list[torch.Tensor],
    weight: float,
) -> None:
    """Polyak update for heterogeneous (device, dtype) or non-floating-point parameters."""
    groups_tgt: dict[tuple[object, torch.dtype], list[torch.Tensor]] = {}
    groups_src: dict[tuple[object, torch.dtype], list[torch.Tensor]] = {}
    fallback: list[tuple[torch.Tensor, torch.Tensor]] = []
    for td, sd in zip(tgts, srcs, strict=True):
        if td.is_floating_point() and td.dtype == sd.dtype:
            key = (td.device, td.dtype)
            if key in groups_tgt:
                groups_tgt[key].append(td)
                groups_src[key].append(sd)
            else:
                groups_tgt[key] = [td]
                groups_src[key] = [sd]
        else:
            fallback.append((td, sd))
    for key, g_tgt in groups_tgt.items():
        torch._foreach_lerp_(g_tgt, groups_src[key], weight)
    for td, sd in fallback:
        td.copy_(weight * sd + (1.0 - weight) * td)


def _foreach_polyak_update(
    tgt_params: Iterable[torch.Tensor],
    src_params: Iterable[torch.Tensor],
    tau: float,
) -> None:
    """In-place Polyak update `tgt <- tau * src + (1 - tau) * tgt` with zero temporary parameter copies."""
    if tau == 0.0:
        # Validate matching parameter counts even when tau == 0.0 is a no-op.
        for _ in zip(tgt_params, src_params, strict=True):
            pass
        return

    weight = float(tau)
    with torch.no_grad():
        if weight == 1.0:
            tgts: list[torch.Tensor] = []
            srcs: list[torch.Tensor] = []
            first_dtype: torch.dtype | None = None
            homogeneous = True
            for tp, sp in zip(tgt_params, src_params, strict=True):
                if first_dtype is None:
                    first_dtype = tp.dtype
                elif tp.dtype != first_dtype or sp.dtype != first_dtype:
                    homogeneous = False
                tgts.append(tp)
                srcs.append(sp)
            if not tgts:
                return
            if homogeneous:
                torch._foreach_copy_(tgts, srcs)
            else:
                for td, sd in zip(tgts, srcs, strict=True):
                    td.copy_(sd)
            return

        tgts = []
        srcs = []
        first_dev: object = None
        first_dtype = None
        all_float = True
        homogeneous = True
        for tp, sp in zip(tgt_params, src_params, strict=True):
            if all_float:
                if not tp.is_floating_point():
                    all_float = False
                elif first_dtype is None:
                    first_dev = tp.device
                    first_dtype = tp.dtype
                elif (
                    tp.device != first_dev
                    or sp.device != first_dev
                    or tp.dtype != first_dtype
                    or sp.dtype != first_dtype
                ):
                    homogeneous = False
            tgts.append(tp)
            srcs.append(sp)

        if not tgts:
            return
        if all_float and homogeneous:
            torch._foreach_lerp_(tgts, srcs, weight)
            return

        _polyak_update_heterogeneous(tgts, srcs, weight)


def _foreach_full_update(
    tgt_params: Iterable[torch.Tensor],
    src_params: Iterable[torch.Tensor],
) -> None:
    """In-place full parameter copy `tgt <- src` using a fused multi-tensor kernel when dtypes match."""
    with torch.no_grad():
        tgts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        first_dtype: torch.dtype | None = None
        homogeneous = True
        for tp, sp in zip(tgt_params, src_params, strict=True):
            if first_dtype is None:
                first_dtype = tp.dtype
            elif tp.dtype != first_dtype or sp.dtype != first_dtype:
                homogeneous = False
            tgts.append(tp)
            srcs.append(sp)
        if not tgts:
            return
        if homogeneous:
            torch._foreach_copy_(tgts, srcs)
        else:
            for td, sd in zip(tgts, srcs, strict=True):
                td.copy_(sd)


def polyak_parameter_update(tgt: torch.nn.Module, src: torch.nn.Module, tau: float) -> None:
    """Softly updates the parameters of a target network `tgt` with the parameters of a source network `src`
    using Polyak averaging: `tau * src + (1 - tau) * tgt`.

    :param tgt: the target network that receives the parameter update
    :param src: the source network whose parameters are used for the update
    :param tau: the fraction with which to use the source network's parameters, the inverse `1-tau` being
        the fraction with which to retain the target network's parameters.
    """
    _foreach_polyak_update(tgt.parameters(), src.parameters(), tau)


class EvalModeModuleWrapper(torch.nn.Module):
    """
    A wrapper around a torch.nn.Module that forces the module to eval mode.

    The wrapped module supports only the forward method, attribute access is not supported.
    **NOTE**: It is *not* recommended to support attribute/method access beyond this via `__getattr__`,
    because torch.nn.Module already heavily relies on `__getattr__` to provides its own attribute access.
    Overriding it naively will cause problems!
    But it's also not necessary for our use cases; forward is enough.
    """

    def __init__(self, m: torch.nn.Module):
        super().__init__()
        m.eval()
        self.module = m

    def forward(self, *args, **kwargs):  # type: ignore
        if self.module.training:
            self.module.eval()
        return self.module(*args, **kwargs)

    def train(self, mode: bool = True) -> Self:
        self.training = mode
        if self.module.training:
            self.module.eval()
        if len(self._modules) > 1:
            for child in self.children():
                if child is not self.module:
                    child.train(mode=mode)
        return self


@dataclass
class LaggedNetworkPair:
    target: torch.nn.Module
    source: torch.nn.Module


class LaggedNetworkCollection:
    def __init__(self) -> None:
        self._lagged_network_pairs: list[LaggedNetworkPair] = []

    def add_lagged_network(self, source: torch.nn.Module) -> EvalModeModuleWrapper:
        """
        Adds a lagged network to the collection, returning the target network, which
        is forced to eval mode. The target network is a copy of the source network,
        which, however, supports only the forward method (hence the type torch.nn.Module);
        attribute access is not supported.

        :param source: the source network whose parameters are to be copied to the target network
        :return: the target network, which supports only the forward method and is forced to eval mode
        """
        target = deepcopy(source)
        self._lagged_network_pairs.append(LaggedNetworkPair(target, source))
        return EvalModeModuleWrapper(target)

    def _iter_all_parameter_pairs(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        tgts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for pair in self._lagged_network_pairs:
            pair_tgts = list(pair.target.parameters())
            pair_srcs = list(pair.source.parameters())
            if len(pair_tgts) != len(pair_srcs):
                next(zip(pair_tgts, pair_srcs, strict=True))
            tgts.extend(pair_tgts)
            srcs.extend(pair_srcs)
        return tgts, srcs

    def polyak_parameter_update(self, tau: float) -> None:
        """Softly updates the parameters of each target network `tgt` with the parameters of a source network `src`
        using Polyak averaging: `tau * src + (1 - tau) * tgt`.

        :param tau: the fraction with which to use the source network's parameters, the inverse `1-tau` being
            the fraction with which to retain the target network's parameters.
        """
        pairs = self._lagged_network_pairs
        n_pairs = len(pairs)
        if n_pairs == 0:
            return
        if n_pairs == 1:
            pair = pairs[0]
            _foreach_polyak_update(pair.target.parameters(), pair.source.parameters(), tau)
            return
        if tau == 0.0:
            for pair in pairs:
                for _ in zip(pair.target.parameters(), pair.source.parameters(), strict=True):
                    pass
            return
        tgts, srcs = self._iter_all_parameter_pairs()
        _foreach_polyak_update(tgts, srcs, tau)

    def full_parameter_update(self) -> None:
        """Fully updates the target networks with the source networks' parameters (exact copy)."""
        pairs = self._lagged_network_pairs
        n_pairs = len(pairs)
        if n_pairs == 0:
            return
        if n_pairs == 1:
            pair = pairs[0]
            _foreach_full_update(pair.target.parameters(), pair.source.parameters())
            return
        tgts, srcs = self._iter_all_parameter_pairs()
        _foreach_full_update(tgts, srcs)
