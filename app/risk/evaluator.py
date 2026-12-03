"""
Risk Management and Flags Evaluator.
Implements the declarative rules from docs/risk_flags.yaml:
- size_minimo
- no_overnight
- no_fade
- event_risk
- data_stale
- weekend_risk
- opex_gamma_pin
- no_trade (Critical state gating)
"""

from datetime import datetime, timezone
from typing import List, Optional, Tuple

from app.briefing.schemas import (
    DataHealth,
    GammaRegime,
    MacroEvent,
    MacroImpact,
    MarketRegime,
    OverallHealthStatus,
    ScenarioSize,
)
from app.quant.volatility import get_third_friday


class RiskEvaluator:
    def __init__(self, risk_flags_path: str = "docs/risk_flags.yaml"):
        self.risk_flags_path = risk_flags_path

    def evaluate_flags(
        self,
        ref_datetime: datetime,
        regime: MarketRegime,
        data_health: DataHealth,
        spot: float,
        g_flip: Optional[float],
        events: List[MacroEvent],
        session: str = "premarket",
    ) -> Tuple[List[str], ScenarioSize, bool, str]:
        """
        Evaluates risk conditions and returns:
        (active_flags, recommended_size, is_no_trade, no_trade_reason)
        """
        active_flags: List[str] = []
        is_no_trade = False
        no_trade_reason = ""

        # 1. data_stale & no_trade check
        if data_health.overall == OverallHealthStatus.STALE:
            active_flags.append("data_stale")
            is_no_trade = True
            no_trade_reason = "Salud de datos STALE: una o más fuentes críticas están caídas o desfasadas."
        elif data_health.overall == OverallHealthStatus.DEGRADED:
            active_flags.append("data_degraded")

        # 2. weekend_risk
        # weekday() 4 = Friday
        is_friday = ref_datetime.weekday() == 4
        if is_friday and session != "postclose":
            active_flags.append("weekend_risk")

        # 3. event_risk (high impact event within 4 hours)
        high_impact_near = False
        for ev in events:
            if ev.impact == MacroImpact.HIGH:
                ev_ts = ev.ts
                if ev_ts.tzinfo is None:
                    ev_ts = ev_ts.replace(tzinfo=timezone.utc)
                if ref_datetime.tzinfo is None:
                    ref_dt_tz = ref_datetime.replace(tzinfo=timezone.utc)
                else:
                    ref_dt_tz = ref_datetime
                diff_hours = (ev_ts - ref_dt_tz).total_seconds() / 3600.0
                if 0 <= diff_hours <= 4.0:
                    high_impact_near = True
                    break

        if high_impact_near:
            active_flags.append("event_risk")

        # 4. no_overnight
        if "weekend_risk" in active_flags or "event_risk" in active_flags:
            active_flags.append("no_overnight")

        # 5. size_minimo (VIX > 25 and negative gamma)
        vix_val = regime.vix or 0.0
        if vix_val > 25.0 and regime.gamma_regime == GammaRegime.NEGATIVE:
            active_flags.append("size_minimo")

        # 6. no_fade (spot near G-Flip within 0.5 * implied_move)
        if g_flip and regime.implied_move:
            im_half = 0.5 * (regime.implied_move.high - spot)
            if abs(spot - g_flip) < im_half:
                active_flags.append("no_fade")

        # 7. opex_gamma_pin (within 1 day of monthly OPEX with positive gamma)
        opex_date = get_third_friday(ref_datetime.year, ref_datetime.month)
        days_to_opex = abs((opex_date - ref_datetime.date()).days)
        if days_to_opex <= 1 and regime.gamma_regime == GammaRegime.POSITIVE:
            active_flags.append("opex_gamma_pin")

        # 8. Chaotic Regime check for no_trade
        if vix_val >= 45.0 and regime.gamma_regime == GammaRegime.NEGATIVE:
            is_no_trade = True
            active_flags.append("no_trade")
            no_trade_reason = f"Régimen caótico de volatilidad extrema (VIX {vix_val:.1f} en gamma negativa)."

        # Determine Sizing
        if is_no_trade:
            size = ScenarioSize.MINIMO
            active_flags.append("no_trade")
        elif "size_minimo" in active_flags:
            size = ScenarioSize.MINIMO
        elif "event_risk" in active_flags or "no_fade" in active_flags:
            size = ScenarioSize.BAJO
        else:
            size = ScenarioSize.NORMAL

        # Deduplicate preserving order
        dedup_flags = list(dict.fromkeys(active_flags))
        return dedup_flags, size, is_no_trade, no_trade_reason
