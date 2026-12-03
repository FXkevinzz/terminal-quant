"""
Market Data Provider Interface and Implementations.
Supports cash indices (SPX, NDX), ETFs (SPY, QQQ), futures (ES, NQ),
and cross-asset proxies for correlation analysis (TLT, GLD, UUP, BTC).
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional


class MarketDataProvider(ABC):
    @abstractmethod
    def get_spot(self, symbol: str) -> float:
        pass

    @abstractmethod
    def get_volatility_complex(self) -> Dict[str, float]:
        """
        Returns snapshot of volatility indices: VIX, VIX9D, VIX3M, VVIX, SKEW.
        """
        pass

    @abstractmethod
    def get_cross_asset_1d_returns(self) -> Dict[str, float]:
        """
        Returns 1-day percentage returns for SPX, TLT, GLD, UUP, BTC.
        """
        pass


class MockMarketDataProvider(MarketDataProvider):
    """
    Calibrated mock market data provider for tests and offline operation.
    Reflects the Friday Nov 6, 2026 session.
    """

    def __init__(self, spot_overrides: Optional[Dict[str, float]] = None):
        self.spots = spot_overrides or {
            "SPX": 7366.0,
            "NDX": 27039.0,
            "QQQ": 657.6,
            "SPY": 734.4,
            "ES": 7396.0,
            "NQ": 27109.0,
            "MES": 7396.0,
            "MNQ": 27109.0,
        }

    def get_spot(self, symbol: str) -> float:
        clean = symbol.upper()
        if clean not in self.spots:
            raise ValueError(f"Spot price not found for symbol: {clean}")
        return self.spots[clean]

    def get_volatility_complex(self) -> Dict[str, float]:
        return {
            "VIX": 27.0,
            "VIX9D": 35.0,
            "VIX3M": 20.5,
            "VVIX": 128.4,
            "SKEW": 134.2,
        }

    def get_cross_asset_1d_returns(self) -> Dict[str, float]:
        # Reflects correlated selloff on Nov 5/6: SPX down -4.36%, TLT down -0.4%, GLD down -0.8%, UUP down -0.2%
        return {
            "SPX": -4.36,
            "TLT": -0.42,
            "GLD": -0.85,
            "UUP": -0.18,
            "BTC": -6.20,
        }
