"""Resume offline behavior cloning and evaluate with frozen observation statistics."""

import pickle
from contextlib import closing
from functools import partial
from tempfile import TemporaryFile

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from examples.imitation import demonstrations
from tianshou.data import Collector
from tianshou.env import SubprocVectorEnv
from tianshou.policy import ImitationPolicy
from tianshou.trainer import OfflineTrainer
from tianshou.utils.net import MLP


def make_policy() -> ImitationPolicy:
    model = MLP(4, 2)
    model.insert(0, nn.BatchNorm1d(4, affine=False))
    return ImitationPolicy(model)


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    data = demonstrations()
    policy = make_policy()
    first = OfflineTrainer(policy, data, batch_size=32).run(10)

    with TemporaryFile() as replay, TemporaryFile() as checkpoint:
        # Pickle preserves replay links and priorities. Only load a trusted local file.
        pickle.dump(data, replay, protocol=pickle.HIGHEST_PROTOCOL)
        torch.save(
            {
                "policy": policy.state_dict(),
                "optim": policy.optim.state_dict(),
                "updates": first.updates,
            },
            checkpoint,
        )
        replay.seek(0)
        checkpoint.seek(0)
        data = pickle.load(replay)
        saved = torch.load(checkpoint, weights_only=True)

    policy = make_policy()
    policy.load_state_dict(saved["policy"])
    policy.optim.load_state_dict(saved["optim"])
    more = OfflineTrainer(policy, data, batch_size=32).run(10)
    print("Updates", saved["updates"] + more.updates, more.last)

    policy.eval()
    with closing(SubprocVectorEnv([partial(gym.make, "CartPole-v1")], seed=17)) as env:
        result = Collector(policy, env).collect(n_episode=3, exact=True)
        print("Mean evaluation return", np.mean(result.returns))
