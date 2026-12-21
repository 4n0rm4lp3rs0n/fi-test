"""Budget accounting and passive event logging for V5 NAS experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


class BudgetExhaustedError(RuntimeError):
    """Raised if an evaluation would exceed the allocated epoch budget."""


@dataclass(frozen=True)
class EvalEvent:
    """Single architecture evaluation event recorded chronologically."""

    step: int
    hash: str
    dedup_key: str
    fidelity: str
    epochs_cost: int
    cum_epochs: int
    time_cost: Optional[float]
    cum_time: float
    val_obs: float
    val_true_high: float
    is_new_unique: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BudgetAccountant:
    """Tracks cumulative epoch and simulated training-time budgets strictly."""

    def __init__(self, max_epochs: int, max_time_sec: Optional[float] = None) -> None:
        if int(max_epochs) <= 0:
            raise ValueError("max_epochs must be positive")
        self.max_epochs: int = int(max_epochs)
        self.max_time_sec: Optional[float] = float(max_time_sec) if max_time_sec is not None else None
        self.used_epochs: int = 0
        self.used_time_sec: float = 0.0
        self.low_evals: int = 0
        self.high_evals: int = 0

    @property
    def remaining_epochs(self) -> int:
        return self.max_epochs - self.used_epochs

    def can_afford(self, epochs_cost: int) -> bool:
        return self.used_epochs + int(epochs_cost) <= self.max_epochs

    def consume(
        self,
        fidelity: str,
        epochs_cost: int,
        time_cost: Optional[float] = None,
    ) -> Tuple[int, float]:
        if fidelity not in ("low", "high"):
            raise ValueError("fidelity must be 'low' or 'high'")
        cost = int(epochs_cost)
        if cost <= 0:
            raise ValueError("epochs_cost must be positive")
        if not self.can_afford(cost):
            raise BudgetExhaustedError(
                f"Cannot consume {cost} epochs ({fidelity}): "
                f"used={self.used_epochs}, max={self.max_epochs}"
            )
        self.used_epochs += cost
        if time_cost is not None:
            self.used_time_sec += float(time_cost)
        if fidelity == "low":
            self.low_evals += 1
        else:
            self.high_evals += 1
        return self.used_epochs, self.used_time_sec


class AnytimeLogger:
    """Passive chronological logger of evaluation events (never read by search)."""

    def __init__(self) -> None:
        self.events: List[EvalEvent] = []

    def record(
        self,
        step: int,
        arch_hash: str,
        dedup_key: str,
        fidelity: str,
        epochs_cost: int,
        cum_epochs: int,
        time_cost: Optional[float],
        cum_time: float,
        val_obs: float,
        val_true_high: float,
        is_new_unique: bool,
    ) -> EvalEvent:
        ev = EvalEvent(
            step=int(step),
            hash=str(arch_hash),
            dedup_key=str(dedup_key),
            fidelity=str(fidelity),
            epochs_cost=int(epochs_cost),
            cum_epochs=int(cum_epochs),
            time_cost=float(time_cost) if time_cost is not None else None,
            cum_time=float(cum_time),
            val_obs=float(val_obs),
            val_true_high=float(val_true_high),
            is_new_unique=bool(is_new_unique),
        )
        self.events.append(ev)
        return ev
