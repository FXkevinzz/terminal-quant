"""
Basis calculation and level conversion between Cash Indices (SPX, NDX) and Futures (ES/MES, NQ/MNQ).
Formula:
    Basis = Spot_Future - Spot_Index
    Future_Level = Index_Level + Basis
"""

from typing import Dict, List, Optional
from app.briefing.schemas import BasisQuote, PriceLevel


DEFAULT_BASIS_ANOMALY_THRESHOLD = 15.0  # Points deviation from median considered anomalous


class BasisCalculator:
    def __init__(self, historical_median_basis: Optional[Dict[str, float]] = None):
        # Default median basis if not provided (e.g. typical ES vs SPX and NQ vs NDX premium)
        self.median_basis = historical_median_basis or {
            "ES_SPX": 25.0,
            "NQ_NDX": 70.0,
        }

    def compute_basis(
        self,
        future_symbol: str,
        index_symbol: str,
        future_spot: float,
        index_spot: float,
        manual_override: Optional[float] = None,
    ) -> BasisQuote:
        """
        Calculates Basis = future_spot - index_spot (or uses manual override).
        Checks if the basis is anomalous compared to historical median.
        """
        if manual_override is not None:
            basis_val = manual_override
            notes = "Basis fijado manualmente por el usuario"
        else:
            basis_val = round(future_spot - index_spot, 2)
            notes = f"Calculado: {future_symbol} ({future_spot}) - {index_symbol} ({index_spot})"

        pair_key = f"{future_symbol}_{index_symbol}"
        hist_median = self.median_basis.get(pair_key)
        is_anomalous = False

        if hist_median is not None:
            deviation = abs(basis_val - hist_median)
            if deviation > DEFAULT_BASIS_ANOMALY_THRESHOLD:
                is_anomalous = True
                notes += f" | ALERTA: Desviación anómala de {deviation:.1f} pts respecto a la mediana ({hist_median:.1f})"

        return BasisQuote(
            future_symbol=future_symbol,
            index_symbol=index_symbol,
            basis_value=basis_val,
            is_anomalous=is_anomalous,
            notes=notes,
        )

    def convert_levels(
        self,
        index_levels: List[PriceLevel],
        basis_value: float,
        target_future_symbol: str,
    ) -> List[PriceLevel]:
        """
        Converts index price levels into future price levels using Basis.
        """
        converted: List[PriceLevel] = []
        for lvl in index_levels:
            converted_price = round(lvl.price + basis_value, 2)
            converted.append(
                PriceLevel(
                    price=converted_price,
                    type=lvl.type,
                    source=f"basis_converted_{lvl.source}",
                    ts=lvl.ts,
                    strength=lvl.strength,
                    expiry=lvl.expiry,
                    description=f"{lvl.description or lvl.type} ({target_future_symbol} conv, basis: {basis_value:+.2f})",
                    greeks=lvl.greeks,
                )
            )
        return converted

    def generate_future_sequence(
        self,
        key_index_levels: List[float],
        basis_value: float,
    ) -> List[float]:
        """
        Generates converted price sequence for future targets.
        """
        return [round(lvl + basis_value, 2) for lvl in key_index_levels]
