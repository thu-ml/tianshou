from collections.abc import Callable


class FakeClock:
    """Only advances through its hooks, while its wall time goes backwards."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return -self.now

    def monotonic(self) -> float:
        return self.now

    def create_hook(self, seconds: float) -> Callable[..., None]:
        """:return: a hook that accepts any arguments and advances the clock"""

        def advance(*_: object) -> None:
            self.now += seconds

        return advance
