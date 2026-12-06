"""On-policy, off-policy and offline scheduling."""

from dataclasses import dataclass, field
from fractions import Fraction

from ._types import Batch, Metrics
from .data import Collector, CollectStats, ReplayBuffer
from .data.collector import check_budget
from .policy import BasePolicy


def check_collection(collector: Collector, n_step: int | None, n_episode: int | None) -> None:
    check_budget(n_step, n_episode)
    if collector.buffer is None:
        raise ValueError("training requires a collector with a buffer")


@dataclass
class TrainStats:
    steps: int = 0
    episodes: int = 0
    updates: int = 0
    samples: int = 0
    last: Metrics = field(default_factory=dict)

    def collected(self, result: CollectStats) -> None:
        self.steps += result.n_collected_steps
        self.episodes += result.n_collected_episodes

    def updated(self, batch: Batch, metrics: Metrics) -> None:
        self.last = metrics
        self.updates += 1
        self.samples += len(batch["act"])


@dataclass
class OnpolicyTrainer:
    """Finish the current rollout, update once, then retire its rows."""

    train_collector: Collector
    step_per_collect: int | None = None
    episode_per_collect: int | None = None
    history_len: int | None = None

    def __post_init__(self) -> None:
        check_collection(self.train_collector, self.step_per_collect, self.episode_per_collect)

    def run(self, rounds: int = 1) -> TrainStats:
        collector = self.train_collector
        buffer = collector.buffer
        assert buffer is not None
        stats = TrainStats()
        for _ in range(rounds):
            if len(buffer):
                raise ValueError("on-policy data must be consumed before collection")
            result = collector.collect(
                n_step=self.step_per_collect,
                n_episode=self.episode_per_collect,
                drain=True,
                overwrite=False,
            )
            stats.collected(result)
            batch = buffer.sample(history_len=self.history_len)
            stats.updated(batch, collector.policy.update(batch, buffer=buffer))
            buffer.reset()
        return stats


@dataclass
class OfflineTrainer:
    """Perform one update per round on a fixed dataset."""

    policy: BasePolicy
    buffer: ReplayBuffer
    batch_size: int
    history_len: int | None = None

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("invalid batch size")

    def run(self, rounds: int = 1) -> TrainStats:
        stats = TrainStats()
        for _ in range(rounds):
            batch = self.buffer.sample(self.batch_size, history_len=self.history_len)
            stats.updated(batch, self.policy.update(batch, buffer=self.buffer))
        return stats


@dataclass
class OffpolicyTrainer:
    """Accrue updates for completed steps, keeping fractional credit between calls."""

    train_collector: Collector
    batch_size: int
    step_per_collect: int | None = None
    episode_per_collect: int | None = None
    update_per_step: float = 1.0
    credit: int = field(default=0, init=False)
    history_len: int | None = None

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0 or self.update_per_step < 0:
            raise ValueError("invalid batch size or update rate")
        check_collection(self.train_collector, self.step_per_collect, self.episode_per_collect)
        self._rate = Fraction(str(self.update_per_step))

    def run(self, rounds: int = 1) -> TrainStats:
        collector = self.train_collector
        buffer = collector.buffer
        assert buffer is not None
        stats = TrainStats()
        for _ in range(rounds):
            result = collector.collect(
                n_step=self.step_per_collect,
                n_episode=self.episode_per_collect,
            )
            stats.collected(result)
            due, self.credit = divmod(
                self.credit + result.n_collected_steps * self._rate.numerator,
                self._rate.denominator,
            )
            for _ in range(due):
                batch = buffer.sample(self.batch_size, history_len=self.history_len)
                stats.updated(batch, collector.policy.update(batch, buffer=buffer))
        return stats
