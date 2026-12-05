"""On-policy, off-policy and offline scheduling."""

from dataclasses import dataclass, field
from fractions import Fraction

from .data import Collector, ReplayBuffer
from .data.collector import check_budget
from .policy import BasePolicy


@dataclass
class TrainStats:
    steps: int = 0
    episodes: int = 0
    updates: int = 0
    samples: int = 0
    last: dict = field(default_factory=dict)

    def collected(self, result):
        self.steps += result.n_collected_steps
        self.episodes += result.n_collected_episodes

    def updated(self, batch, metrics):
        self.last = metrics
        self.updates += 1
        self.samples += len(batch["act"])


@dataclass
class OnpolicyTrainer:
    """Finish the current rollout, update once, then retire its rows."""

    policy: BasePolicy
    buffer: ReplayBuffer
    train_collector: Collector
    step_per_collect: int | None = None
    episode_per_collect: int | None = None
    history_len: int | None = None

    def __post_init__(self):
        check_budget(self.step_per_collect, self.episode_per_collect)

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            if len(self.buffer):
                raise ValueError("on-policy data must be consumed before collection")
            result = self.train_collector.collect(
                self.policy,
                store=self.buffer.add_without_overwrite,
                n_step=self.step_per_collect,
                n_episode=self.episode_per_collect,
                drain=True,
            )
            stats.collected(result)
            batch = self.buffer.sample(history_len=self.history_len)
            stats.updated(batch, self.policy.update(batch, buffer=self.buffer))
            self.buffer.reset()
        return stats


@dataclass
class OfflineTrainer:
    """Perform one update per round on a fixed dataset."""

    policy: BasePolicy
    buffer: ReplayBuffer
    batch_size: int
    history_len: int | None = None

    def __post_init__(self):
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("invalid batch size")

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            batch = self.buffer.sample(self.batch_size, history_len=self.history_len)
            stats.updated(batch, self.policy.update(batch, buffer=self.buffer))
        return stats


@dataclass
class OffpolicyTrainer:
    """Accrue updates for completed steps, keeping fractional credit between calls."""

    policy: BasePolicy
    buffer: ReplayBuffer
    batch_size: int
    train_collector: Collector
    step_per_collect: int | None = None
    episode_per_collect: int | None = None
    update_per_step: float = 1.0
    credit: int = field(default=0, init=False)
    history_len: int | None = None

    def __post_init__(self):
        if (
            type(self.batch_size) is not int
            or self.batch_size <= 0
            or self.update_per_step < 0
        ):
            raise ValueError("invalid batch size or update rate")
        check_budget(self.step_per_collect, self.episode_per_collect)
        self._rate = Fraction(str(self.update_per_step))

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            result = self.train_collector.collect(
                self.policy,
                store=self.buffer.add,
                n_step=self.step_per_collect,
                n_episode=self.episode_per_collect,
            )
            stats.collected(result)
            due, self.credit = divmod(
                self.credit + result.n_collected_steps * self._rate.numerator,
                self._rate.denominator,
            )
            for _ in range(due):
                batch = self.buffer.sample(
                    self.batch_size, history_len=self.history_len
                )
                stats.updated(batch, self.policy.update(batch, buffer=self.buffer))
        return stats
