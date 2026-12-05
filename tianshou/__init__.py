"""Core Tianshou training and inference API."""

from .actor_critic import DDPG, REDQ, SAC, TD3, DiscreteSAC
from .collector import Collector
from .data import Replay, take
from .dqn import C51, DQN, FQF, IQN, QRDQN, BranchingDQN, Dueling, QuantileHead
from .env import SubprocVecEnv
from .model_based import Dynamics, Planner, ShortRollout
from .multiagent import MultiAgentPolicy
from .net import MLP, Atari, NoisyLinear
from .offline import BC, BCQ, CQL, TD3BC, DiscreteBCQ, DiscreteCQL, DiscreteCRR
from .pg import A2C, GAIL, NPG, PG, PPO, TRPO, gae
from .policy import Policy
from .returns import ICM, NStepPolicy
from .trainer import OfflineTrainer, OffPolicyTrainer, OnPolicyTrainer, TrainStats

__all__ = [
    "A2C",
    "Atari",
    "BC",
    "BCQ",
    "BranchingDQN",
    "C51",
    "CQL",
    "Collector",
    "DDPG",
    "DQN",
    "DiscreteBCQ",
    "DiscreteCQL",
    "DiscreteCRR",
    "DiscreteSAC",
    "Dueling",
    "Dynamics",
    "FQF",
    "GAIL",
    "ICM",
    "IQN",
    "MLP",
    "MultiAgentPolicy",
    "NPG",
    "NStepPolicy",
    "NoisyLinear",
    "OffPolicyTrainer",
    "OfflineTrainer",
    "OnPolicyTrainer",
    "PG",
    "PPO",
    "Planner",
    "Policy",
    "QRDQN",
    "QuantileHead",
    "REDQ",
    "Replay",
    "SAC",
    "ShortRollout",
    "SubprocVecEnv",
    "TD3",
    "TD3BC",
    "TRPO",
    "TrainStats",
    "gae",
    "take",
]
