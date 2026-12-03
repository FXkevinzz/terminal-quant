"""Plain-text market brief for Telegram: GEX, volatility plan and guard status.

Everything comes from the platform's own models: live ATAS chain (gamma
regime, flip zone, nodes, expected move), the HAR-RV risk plan (validated
out of sample) and the session guard. It states what each number is worth:
the GEX levels are context (H6 is still collecting data), the volatility
forecast is the validated part.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")


def _fmt(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ")


def _money(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value / 1e6:+,.0f} M$".replace(",", " ")


def symbol_section(symbol: str, dashboard: Optional[Mapping[str, Any]], plan: Any) -> list[str]:
    lines = [f"■ {symbol}"]
    price = (dashboard or {}).get("last_price")
    exposure = (dashboard or {}).get("exposure") or {}
    if price is not None:
        stale = " (sin ticks recientes)" if (dashboard or {}).get("stale") else ""
        lines.append(f"Precio {_fmt(price, 2)}{stale}")
    if exposure:
        regime = "POSITIVA (frena)" if exposure.get("regime") == "positive" else "NEGATIVA (acelera)"
        confidence = {"robust": "robusta", "ambiguous": "AMBIGUA"}.get(exposure.get("regime_confidence"), "—")
        zone = exposure.get("flip_zone")
        zone_text = f" · zona {_fmt(zone[0], 0)}–{_fmt(zone[1], 0)}" if zone else ""
        lines.append(f"Gamma {regime}, {confidence} · flip {_fmt(exposure.get('gamma_flip'))}{zone_text}")
        lines.append(
            f"Call wall {_fmt(exposure.get('call_wall'), 0)} · Put wall {_fmt(exposure.get('put_wall'), 0)} · "
            f"Max pain {_fmt(exposure.get('max_pain'), 0)} · GEX {_money(exposure.get('total_gex'))}"
        )
        nodes = sorted(exposure.get("nodes") or [], key=lambda n: abs(n["distance"]))[:4]
        if nodes:
            lines.append("Nodos: " + " · ".join(
                f"{_fmt(n['strike'], 0)} {'freno' if n['kind'] == 'freno' else 'acel.'} ({n['distance']:+.0f})"
                for n in sorted(nodes, key=lambda n: -n["strike"])
            ))
        if exposure.get("expected_move_session"):
            lines.append(f"Mov. esperado opciones hasta el cierre ±{_fmt(exposure['expected_move_session'])} pts")
    else:
        lines.append("Sin cadena de opciones de ATAS (abre el Options Board).")
    if plan is not None and plan.forecast_sigma_points:
        level = "ALTA" if plan.regime_percentile > 75 else "BAJA" if plan.regime_percentile < 25 else "normal"
        if getattr(plan, "sessions_missing", 0):
            lines.append(f"⚠ Volatilidad con datos hasta {plan.as_of_session}: faltan {plan.sessions_missing} sesión(es)")
        lines.append(
            f"Volatilidad HAR {level} (percentil {plan.regime_percentile:.0f}, datos hasta {plan.as_of_session}): "
            f"σ sesión Globex {_fmt(plan.forecast_sigma_points)} pts, "
            f"rango esperado ~{_fmt(plan.forecast_range_points, 0)} pts"
        )
        lines.append(
            f"Stops vs ruido ({plan.holding_minutes} min): 50% → {_fmt(plan.stop_50)} pts · 25% → {_fmt(plan.stop_25)} pts"
        )
        micro = "MES" if symbol == "ES" else "MNQ"
        lines.append(
            f"Peor 1% de sesiones: −{_fmt(plan.es99_points, 0)} pts/contrato · "
            f"máx. sostenible toda la sesión: {plan.max_contracts_held_session} {symbol} / {plan.max_micro_held_session} {micro}"
        )
    return lines


def build_brief(
    dashboards: Mapping[str, Optional[Mapping[str, Any]]],
    plans: Mapping[str, Any],
    guard: Any = None,
    now: Optional[datetime] = None,
) -> str:
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(NEW_YORK)
    lines = [f"📊 TERMINAL QUANT · análisis {local:%d-%m-%Y %H:%M} NY", ""]
    for symbol in ("ES", "NQ"):
        lines += symbol_section(symbol, dashboards.get(symbol), plans.get(symbol))
        lines.append("")
    if guard is not None:
        if guard.accounts:
            lines.append(f"🧯 Guardián: {guard.overall}")
            for account in guard.accounts:
                reasons = f" · {'; '.join(account.reasons)}" if account.reasons else ""
                lines.append(
                    f"…{account.account_id[-6:]}: {account.day_pnl:+.2f} $ · {account.decisions} dec. · "
                    f"margen {account.loss_budget_left:.0f} ${reasons}"
                )
        else:
            rules = guard.rules
            lines.append(
                f"🧯 Guardián: sin operaciones hoy · límites {rules.daily_loss_limit:.0f} $/día, "
                f"{rules.max_consecutive_losses} pérdidas seguidas, {rules.max_decisions} decisiones"
            )
        lines.append("")
    lines.append(
        "Lectura: la volatilidad prevista (HAR) es lo validado fuera de muestra; úsala para stops y tamaño. "
        "Los niveles GEX son contexto: H6 aún recoge datos y ninguna estrategia mecánica (H1-H7) ha mostrado ventaja."
    )
    return "\n".join(lines)


def exposure_summary(dashboard: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    exposure = (dashboard or {}).get("exposure")
    if not exposure:
        return None
    nodes = sorted(exposure.get("nodes") or [], key=lambda n: abs(n["distance"]))[:6]
    return {
        "regime": exposure.get("regime"),
        "confidence": exposure.get("regime_confidence"),
        "gamma_flip": exposure.get("gamma_flip"),
        "flip_zone": exposure.get("flip_zone"),
        "flip_at_close": exposure.get("gamma_flip_at_close"),
        "call_wall": exposure.get("call_wall"),
        "put_wall": exposure.get("put_wall"),
        "max_pain": exposure.get("max_pain"),
        "total_gex": exposure.get("total_gex"),
        "expected_move_session": exposure.get("expected_move_session"),
        "nodes": sorted(nodes, key=lambda n: -n["strike"]),
    }


def plan_summary(plan: Any) -> Optional[dict[str, Any]]:
    if plan is None or not plan.forecast_sigma_points:
        return None
    return {
        "as_of_session": plan.as_of_session,
        "sessions_missing": getattr(plan, "sessions_missing", 0),
        "sigma_points": plan.forecast_sigma_points,
        "range_points": plan.forecast_range_points,
        "percentile": plan.regime_percentile,
        "holding_minutes": plan.holding_minutes,
        "stop_50": plan.stop_50,
        "stop_25": plan.stop_25,
        "es99_points": plan.es99_points,
        "max_contracts": plan.max_contracts_held_session,
        "max_micro": plan.max_micro_held_session,
    }


async def collect_today(service: Any = None, plan_builder: Any = None) -> dict[str, Any]:
    """Structured analysis for Home plus the brief text (same data as the Telegram brief)."""
    import asyncio

    from app.quant.atas_live import AtasLiveService
    from app.quant.risk_plan import build_risk_plan
    from app.quant.session_guard import guard_status, load_rules
    from app.quant.trade_journal import load_saved_items, normalize

    service = service or AtasLiveService(record=False)
    plan_builder = plan_builder or build_risk_plan
    now = datetime.now(timezone.utc)
    dashboards: dict[str, Optional[Mapping[str, Any]]] = {}
    plans: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for symbol in ("ES", "NQ"):
        try:
            dashboards[symbol] = await service.get(symbol)
        except Exception as exc:  # ATAS closed: the volatility plan still works
            dashboards[symbol] = None
            errors[symbol] = f"ATAS no disponible: {type(exc).__name__}"
        plans[symbol] = await asyncio.to_thread(plan_builder, symbol)
    guard = guard_status(normalize(load_saved_items()), load_rules(), now)
    symbols = []
    for symbol in ("ES", "NQ"):
        dashboard = dashboards[symbol] or {}
        symbols.append({
            "symbol": symbol,
            "price": dashboard.get("last_price"),
            "stale": dashboard.get("stale"),
            "connected": bool(dashboard.get("connected")),
            "exposure": exposure_summary(dashboard),
            "plan": plan_summary(plans[symbol]),
            "error": errors.get(symbol),
        })
    return {
        "generated_at": now.isoformat(),
        "generated_at_ny": now.astimezone(NEW_YORK).strftime("%d-%m-%Y %H:%M"),
        "symbols": symbols,
        "guard": {
            "overall": guard.overall,
            "accounts": [
                {"account": a.account_id[-6:], "status": a.status, "day_pnl": a.day_pnl,
                 "decisions": a.decisions, "reasons": a.reasons} for a in guard.accounts
            ],
            "rules": {"daily_loss_limit": guard.rules.daily_loss_limit,
                      "max_consecutive_losses": guard.rules.max_consecutive_losses,
                      "max_decisions": guard.rules.max_decisions},
        },
        "text": build_brief(dashboards, plans, guard, now),
    }


async def collect_brief() -> str:
    """Live dashboards (ATAS), risk plans and guard status -> brief text."""
    import asyncio

    from app.quant.atas_live import AtasLiveService
    from app.quant.risk_plan import build_risk_plan
    from app.quant.session_guard import guard_status, load_rules
    from app.quant.trade_journal import load_saved_items, normalize

    service = AtasLiveService(record=False)
    dashboards: dict[str, Optional[Mapping[str, Any]]] = {}
    for symbol in ("ES", "NQ"):
        try:
            dashboards[symbol] = await service.get(symbol, force=True)
        except Exception:  # ATAS closed: the brief still has the volatility plan
            dashboards[symbol] = None
    plans = {}
    for symbol in ("ES", "NQ"):
        plans[symbol] = await asyncio.to_thread(build_risk_plan, symbol)
    guard = guard_status(normalize(load_saved_items()), load_rules())
    return build_brief(dashboards, plans, guard)
