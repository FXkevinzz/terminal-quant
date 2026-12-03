from app.ingest.macro_news import MacroNewsEngine


def test_sentiment_scoring():
    engine = MacroNewsEngine()
    label, score = engine.score_text_sentiment("SPX rallies as tech stocks surge to record high")
    assert label == "BULLISH"
    assert score > 0.0

    label_b, score_b = engine.score_text_sentiment("Market plunge as VIX jumps amid steep selloff and rate hike fears")
    assert label_b == "BEARISH"
    assert score_b < 0.0


def test_category_classification():
    engine = MacroNewsEngine()
    assert engine.classify_category("Fed Chair Powell delivers hawkish remarks") == "FED_POLICY"
    assert engine.classify_category("Core CPI and Non-Farm Payrolls beat expectations") == "INFLATION_LABOR"
    assert engine.classify_category("NVDA earnings report shows strong cloud demand") == "EARNINGS"
    assert engine.classify_category("VIX spikes above 28 as volatility accelerates") == "VOLATILITY"


def test_macro_pulse_summary():
    engine = MacroNewsEngine(cache_ttl_seconds=3600)
    pulse = engine.build_macro_pulse(force_refresh=True)

    assert pulse.regime_label in ("RISK_OFF_CAUTION", "RISK_ON_EXPANSION", "NEUTRAL_CONSOLIDATION")
    assert -100.0 <= pulse.macro_sentiment_index <= 100.0
    assert pulse.hard_rule_status in ("LOCKOUT_ACTIVE", "WARNING_UPCOMING", "NORMAL_TRADING")
    assert len(pulse.events) > 0
    assert len(pulse.news) > 0
    assert len(pulse.context_bullets) >= 4
    assert len(pulse.key_focus_bullets) >= 4


def test_unverified_calendar_never_clears_trading():
    # The test session has no network, so both feeds fall back to samples.
    pulse = MacroNewsEngine(cache_ttl_seconds=0).build_macro_pulse(force_refresh=True)

    assert pulse.calendar_source == "fallback"
    assert pulse.news_source == "fallback"
    assert pulse.hard_rule_status != "NORMAL_TRADING"
    assert "NO VERIFICADO" in pulse.hard_rule_message
    assert pulse.macro_sentiment_index == 0.0  # sample headlines carry no signal
    assert len(pulse.data_warnings) == 2
    # Sample headlines may be shown, but always labeled as such.
    for bullet in pulse.context_bullets[1:]:
        assert bullet.startswith("[MUESTRA]") or bullet.startswith("Sin más")
    # The old fixed narrative about a past session is gone from the focus list.
    assert not any("justo encima del Put Wall Major" in b for b in pulse.key_focus_bullets)
    assert "muestra calibrada" in pulse.key_focus_bullets[-1]


def test_live_calendar_without_events_allows_trading(monkeypatch):
    engine = MacroNewsEngine(cache_ttl_seconds=0)

    def live_calendar():
        engine.last_calendar_source = "live"
        return []

    monkeypatch.setattr(engine, "fetch_live_calendar", live_calendar)
    pulse = engine.build_macro_pulse(force_refresh=True)

    assert pulse.calendar_source == "live"
    assert pulse.hard_rule_status == "NORMAL_TRADING"
