"""On-policy, off-policy and offline scheduling."""

from dataclasses import dataclass, field
from fractions import Fraction

from .collector import Collector, check_budget
from .data import Replay
from .policy import Policy


@dataclass
class TrainStats:
    steps: int = 0
    episodes: int = 0
    updates: int = 0
    samples: int = 0
    last: dict = field(default_factory=dict)

    def collected(self, result):
        self.steps += result.steps
        self.episodes += len(result.returns)

    def updated(self, batch, metrics):
        self.last = metrics
        self.updates += 1
        self.samples += len(batch["act"])


@dataclass
class OnPolicyTrainer:
    """Finish the current rollout, update once, then retire its rows."""

    policy: Policy
    replay: Replay
    collector: Collector
    steps: int | None = None
    episodes: int | None = None
    history_len: int | None = None

    def __post_init__(self):
        check_budget(self.steps, self.episodes)

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            if len(self.replay):
                raise ValueError("on-policy data must be consumed before collection")
            result = self.collector.collect(
                self.policy,
                store=self.replay.add_without_overwrite,
                steps=self.steps,
                episodes=self.episodes,
                drain=True,
            )
            stats.collected(result)
            batch = self.replay.sample(history_len=self.history_len)
            stats.updated(batch, self.policy.update(batch, replay=self.replay))
            self.replay.clear()
        return stats


@dataclass
class OfflineTrainer:
    """Perform one update per round on a fixed dataset."""

    policy: Policy
    replay: Replay
    batch_size: int
    history_len: int | None = None

    def __post_init__(self):
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("invalid batch size")

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            batch = self.replay.sample(self.batch_size, history_len=self.history_len)
            stats.updated(batch, self.policy.update(batch, replay=self.replay))
        return stats


@dataclass
class OffPolicyTrainer:
    """Accrue updates for completed steps, keeping fractional credit between calls."""

    policy: Policy
    replay: Replay
    batch_size: int
    collector: Collector
    steps: int | None = None
    episodes: int | None = None
    updates_per_step: float = 1.0
    credit: int = field(default=0, init=False)
    history_len: int | None = None

    def __post_init__(self):
        if (
            type(self.batch_size) is not int
            or self.batch_size <= 0
            or self.updates_per_step < 0
        ):
            raise ValueError("invalid batch size or update rate")
        check_budget(self.steps, self.episodes)
        self._rate = Fraction(str(self.updates_per_step))

    def run(self, rounds=1):
        stats = TrainStats()
        for _ in range(rounds):
            result = self.collector.collect(
                self.policy,
                store=self.replay.add,
                steps=self.steps,
                episodes=self.episodes,
            )
            stats.collected(result)
            due, self.credit = divmod(
                self.credit + result.steps * self._rate.numerator,
                self._rate.denominator,
            )
            for _ in range(due):
                batch = self.replay.sample(
                    self.batch_size, history_len=self.history_len
                )
                stats.updated(batch, self.policy.update(batch, replay=self.replay))
        return stats
