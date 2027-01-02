import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tianshou.highlevel.world import World

if TYPE_CHECKING:
    from tianshou.highlevel.module.core import TDevice

log = logging.getLogger(__name__)


class PersistEvent(Enum):
    """Enumeration of persistence events that Persistence objects can react to."""

    PERSIST_POLICY = "persist_policy"
    """Policy neural network is persisted (new best found)"""


class RestoreEvent(Enum):
    """Enumeration of restoration events that Persistence objects can react to."""

    RESTORE_POLICY = "restore_policy"
    """Policy neural network parameters are restored"""


class Persistence(ABC):
    @abstractmethod
    def persist(self, event: PersistEvent, world: World) -> None:
        pass

    def persist_checkpoint(self, world: World, checkpoint_path: str) -> None:
        """Called after the policy was saved as a checkpoint, i.e. at the end of an epoch and
        independently of whether it is the best policy.

        By default, this calls :meth:`persist`. A handler whose `persist` writes to a fixed filename
        must override this method and write elsewhere, as it will otherwise replace
        the data that belongs to the best policy.

        :param world: the world
        :param checkpoint_path: the path of the file in which the policy was saved
        """
        self.persist(PersistEvent.PERSIST_POLICY, world)

    @abstractmethod
    def restore(self, event: RestoreEvent, world: World) -> None:
        pass


class PersistenceGroup(Persistence):
    """Groups persistence handler such that they can be applied collectively."""

    def __init__(self, *p: Persistence, enabled: bool = True):
        self.items = p
        self.enabled = enabled

    def persist(self, event: PersistEvent, world: World) -> None:
        if not self.enabled:
            return
        for item in self.items:
            item.persist(event, world)

    def persist_checkpoint(self, world: World, checkpoint_path: str) -> None:
        if not self.enabled:
            return
        for item in self.items:
            item.persist_checkpoint(world, checkpoint_path)

    def restore(self, event: RestoreEvent, world: World) -> None:
        for item in self.items:
            item.restore(event, world)


class PolicyPersistence:
    class Mode(Enum):
        """Mode of persistence."""

        POLICY_STATE_DICT = "policy_state_dict"
        """Persist only the policy's state dictionary. Note that for a policy to be restored from
        such a dictionary, it is necessary to first create a structurally equivalent object which can
        accept the respective state."""
        POLICY = "policy"
        """Persist the entire policy. This is larger but has the advantage of the policy being loadable
        without requiring an environment to be instantiated.
        It has the potential disadvantage that upon breaking code changes in the policy implementation
        (e.g. renamed/moved class), it will no longer be loadable.
        Note that a precondition is that the policy be picklable in its entirety.
        """

        def get_filename(self) -> str:
            return self.value + ".pt"

    def __init__(
        self,
        additional_persistence: Persistence | None = None,
        enabled: bool = True,
        mode: Mode = Mode.POLICY,
    ):
        """Handles persistence of the policy.

        :param additional_persistence: a persistence instance which is to be invoked whenever
            this object is used to persist/restore data
        :param enabled: whether persistence is enabled (restoration is always enabled)
        :param mode: the persistence mode
        """
        self.additional_persistence = additional_persistence
        self.enabled = enabled
        self.mode = mode

    def _save_policy(self, policy: torch.nn.Module, path: str) -> None:
        match self.mode:
            case self.Mode.POLICY_STATE_DICT:
                log.info(f"Saving policy state dictionary in {path}")
                torch.save(policy.state_dict(), path)
            case self.Mode.POLICY:
                log.info(f"Saving policy object in {path}")
                torch.save(policy, path)
            case _:
                raise NotImplementedError

    def persist(self, policy: torch.nn.Module, world: World) -> None:
        if not self.enabled:
            return
        self._save_policy(policy, world.persist_path(self.mode.get_filename()))
        if self.additional_persistence is not None:
            self.additional_persistence.persist(PersistEvent.PERSIST_POLICY, world)

    def restore(self, policy: torch.nn.Module, world: World, device: "TDevice") -> None:
        path = world.restore_path(self.mode.get_filename())
        log.info(f"Restoring policy from {path}")
        match self.mode:
            case self.Mode.POLICY_STATE_DICT:
                state_dict = torch.load(path, map_location=device)
            case self.Mode.POLICY:
                # Mode.POLICY pickles the whole policy object (see the Mode.POLICY docstring),
                # so the file intentionally contains an arbitrary class instance rather than plain
                # tensors. torch>=2.6 defaults torch.load(weights_only=True), which refuses to
                # unpickle such globals and raises UnpicklingError (see issue #1297). Loading a
                # pickled policy object therefore has to opt out of weights_only.
                loaded_policy: torch.nn.Module = torch.load(
                    path,
                    map_location=device,
                    weights_only=False,
                )
                state_dict = loaded_policy.state_dict()
            case _:
                raise NotImplementedError
        policy.load_state_dict(state_dict)
        if self.additional_persistence is not None:
            self.additional_persistence.restore(RestoreEvent.RESTORE_POLICY, world)

    def get_save_best_fn(self, world: World) -> Callable[[torch.nn.Module], None]:
        def save_best_fn(pol: torch.nn.Module) -> None:
            self.persist(pol, world)

        return save_best_fn

    def get_save_checkpoint_fn(self, world: World) -> Callable[[int, int, int], str] | None:
        if not self.enabled:
            return None

        def save_checkpoint_fn(epoch: int, env_step: int, gradient_step: int) -> str:
            path = Path(self.mode.get_filename())
            path_with_epoch = path.with_stem(f"{path.stem}_epoch_{epoch}")
            path = world.persist_path(path_with_epoch.name)
            self._save_policy(world.algorithm, path)
            if self.additional_persistence is not None:
                self.additional_persistence.persist_checkpoint(world, path)
            return path

        return save_checkpoint_fn
