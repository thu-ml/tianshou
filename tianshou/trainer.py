"""On-policy, off-policy and offline scheduling."""

from dataclasses import dataclass, field
from fractions import Fraction

from ._types import Metrics
from .data import Collector, CollectStats, ReplayBuffer
from .data.collector import check_budget
from .policy import BasePolicy


def check_collection(collector: Collector, n_step: int | None, n_episode: int | None) -> None:
    """Require a collection budget and storage for the training data."""
    check_budget(n_step, n_episode)
    if collector.buffer is None:
        raise ValueError("training requires a collector with a buffer")


@dataclass
class TrainStats:
    """Summarize one call to a trainer's ``run`` method.

    Attributes:
        steps: Environment steps completed during this run.
        episodes: Episodes scored during this run.
        updates: Calls to ``policy.update``. A call may take several optimizer steps.
        samples: Rows sampled by those calls, counting repeated draws.
        last: Metrics from the most recent update, or an empty mapping.
    """

    steps: int = 0
    episodes: int = 0
    updates: int = 0
    samples: int = 0
    last: Metrics = field(default_factory=dict)

    def collected(self, result: CollectStats) -> None:
        """Add the actual step and episode counts from one collection."""
        self.steps += result.n_collected_steps
        self.episodes += result.n_collected_episodes

    def updated(self, size: int, metrics: Metrics) -> None:
        """Count one update and its input rows, and keep its metrics."""
        self.last = metrics
        self.updates += 1
        self.samples += size


@dataclass
class OnpolicyTrainer:
    """Collect and consume one fresh rollout per round.

    Args:
        train_collector: Collector with an empty buffer large enough for the
            whole rollout, including outstanding steps.
        step_per_collect: Minimum environment steps per round.
        episode_per_collect: Minimum episodes per round. Supply exactly one budget.
        history_len: Learning window passed to replay, including the current step.
    """

    train_collector: Collector
    step_per_collect: int | None = None
    episode_per_collect: int | None = None
    history_len: int | None = None

    def __post_init__(self) -> None:
        check_collection(self.train_collector, self.step_per_collect, self.episode_per_collect)

    def run(self, rounds: int = 1) -> TrainStats:
        """Drain each rollout, learn from all its rows and reset replay on success.

        Returns:
            Counts and final metrics for these rounds. The collector keeps its
            unfinished episodes between rounds.
        """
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
            stats.updated(
                len(buffer), collector.policy.update(None, buffer, history_len=self.history_len)
            )
            buffer.reset()
        return stats


@dataclass
class OfflineTrainer:
    """Train on a fixed dataset without an environment.

    Args:
        policy: Policy to update.
        buffer: Replay containing the dataset.
        batch_size: Rows drawn with replacement per update.
        history_len: Learning window passed to replay, including the current step.
    """

    policy: BasePolicy
    buffer: ReplayBuffer
    batch_size: int
    history_len: int | None = None

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("invalid batch size")

    def run(self, rounds: int = 1) -> TrainStats:
        """Sample and update once per round. Step and episode counts stay zero."""
        stats = TrainStats()
        for _ in range(rounds):
            stats.updated(
                self.batch_size,
                self.policy.update(self.batch_size, self.buffer, history_len=self.history_len),
            )
        return stats


@dataclass
class OffpolicyTrainer:
    """Alternate collection with random updates from persistent replay.

    Args:
        train_collector: Collector bound to the policy and its replay buffer.
        batch_size: Rows drawn with replacement per update.
        step_per_collect: Minimum environment steps per round.
        episode_per_collect: Minimum episodes per round. Supply exactly one budget.
        update_per_step: Updates per completed environment step. Fractional
            credit carries over between rounds and calls to ``run``.
        history_len: Learning window passed to replay, including the current step.
    """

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
        """Run the requested collection rounds and return counts and final metrics for this call."""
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
                stats.updated(
                    self.batch_size,
                    collector.policy.update(self.batch_size, buffer, history_len=self.history_len),
                )
        return stats
