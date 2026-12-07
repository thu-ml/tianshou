"""A single-step PyTorch network shared by the CartPole DQN and PPO examples."""

from torch import Tensor, nn

from tianshou.utils.net.common import vector, with_action

type State = Tensor | tuple[Tensor, Tensor] | None


def transpose_state(state: State) -> State:
    def swap(x: Tensor) -> Tensor:
        return x.transpose(0, 1).contiguous()

    if isinstance(state, tuple):
        return swap(state[0]), swap(state[1])
    return None if state is None else swap(state)


class Recurrent(nn.Module):
    """Keep memory batch-first for Tianshou. None and zero both start a new sequence."""

    def __init__(
        self, core: nn.GRU | nn.LSTM, head: nn.Module, critic: nn.Module | None = None
    ) -> None:
        super().__init__()
        if core.bidirectional:
            raise ValueError("online decisions require a unidirectional network")
        self.core, self.head, self.critic = core, head, critic
        self.time_dim = 1 if core.batch_first else 0

    def forward(
        self,
        obs: Tensor | dict[str, Tensor],
        state: State = None,
        *,
        action: Tensor | None = None,
    ) -> tuple[Tensor | tuple[Tensor, Tensor], State]:
        y, h = self.core(vector(obs).unsqueeze(self.time_dim), transpose_state(state))
        x = with_action(y.squeeze(self.time_dim), action)
        output = self.head(x) if self.critic is None else (self.head(x), self.critic(x))
        return output, transpose_state(h)
