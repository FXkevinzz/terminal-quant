from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class TradeRecord(BaseModel):
    entry_time: datetime
    instrument: str = Field(min_length=1)
    scenario: Literal["A", "B", "C"]
    probability: float = Field(ge=0.0, le=1.0)
    result: Literal["winner", "loser"]
    pnl: float


class Scorecard:
    def __init__(self, trades: list[TradeRecord]):
        self.trades = trades

    def brier_score(self) -> Optional[float]:
        if not self.trades:
            return None
        return sum(
            (trade.probability - (1.0 if trade.result == "winner" else 0.0)) ** 2
            for trade in self.trades
        ) / len(self.trades)
