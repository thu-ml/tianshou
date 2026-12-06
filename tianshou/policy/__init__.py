"""Policies for acting and learning."""

from .actor_critic import (
    DDPGPolicy,
    DiscreteSACPolicy,
    REDQPolicy,
    SACPolicy,
    TD3Policy,
)
from .base import BasePolicy
from .dqn import (
    BranchingDQNPolicy,
    C51Policy,
    DQNPolicy,
    FQFPolicy,
    IQNPolicy,
    QRDQNPolicy,
)
from .imitation import (
    BCQPolicy,
    CQLPolicy,
    DiscreteBCQPolicy,
    DiscreteCQLPolicy,
    DiscreteCRRPolicy,
    ImitationPolicy,
    TD3BCPolicy,
)
from .modelbased import Dynamics, Planner, ShortRollout
from .multiagent import MultiAgentPolicyManager
from .pg import A2CPolicy, GAILPolicy, NPGPolicy, PGPolicy, PPOPolicy, TRPOPolicy, gae
from .returns import NStepPolicy

__all__ = [
    "A2CPolicy",
    "BCQPolicy",
    "BasePolicy",
    "BranchingDQNPolicy",
    "C51Policy",
    "CQLPolicy",
    "DDPGPolicy",
    "DQNPolicy",
    "DiscreteBCQPolicy",
    "DiscreteCQLPolicy",
    "DiscreteCRRPolicy",
    "DiscreteSACPolicy",
    "Dynamics",
    "FQFPolicy",
    "GAILPolicy",
    "IQNPolicy",
    "ImitationPolicy",
    "MultiAgentPolicyManager",
    "NPGPolicy",
    "NStepPolicy",
    "PGPolicy",
    "PPOPolicy",
    "Planner",
    "QRDQNPolicy",
    "REDQPolicy",
    "SACPolicy",
    "ShortRollout",
    "TD3BCPolicy",
    "TD3Policy",
    "TRPOPolicy",
    "gae",
]
