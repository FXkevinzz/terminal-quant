"""
Macro Financial News & Economic Calendar Ingestion Engine.
Connects to live economic calendars (ForexFactory, FMP, FRED, Trading Economics standard)
and financial news feeds (Yahoo Finance, Finnhub), computes quantitative sentiment
and catalyst windows, and enforces hard risk rules (e.g., 15-minute pre/post high-impact blackout).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Tuple

import httpx

from app.storage.db import CLEAN_DIR

logger = logging.getLogger(__name__)

MACRO_CACHE_FILE = CLEAN_DIR / "macro_news_cache.json"

# Quantitative Lexicon for Financial Sentiment
BULLISH_KEYWORDS = {
    "surge": 0.8, "rally": 0.8, "jump": 0.6, "gain": 0.5, "record high": 0.9,
    "beat": 0.7, "outperform": 0.7, "rate cut": 0.8, "dovish": 0.8, "cooling inflation": 0.85,
    "soft landing": 0.75, "easing": 0.6, "stimulus": 0.7, "bullish": 0.8, "rebound": 0.6,
    "strong earnings": 0.8, "expansion": 0.6, "climb": 0.5, "soar": 0.85, "liquidity": 0.6
}

BEARISH_KEYWORDS = {
    "plunge": -0.85, "tumble": -0.8, "slump": -0.7, "crash": -0.9, "selloff": -0.85,
    "rout": -0.85, "drop": -0.5, "fall": -0.5, "rate hike": -0.75, "hawkish": -0.8,
    "inflation shock": -0.9, "stagflation": -0.9, "recession": -0.85, "capitulation": -0.9,
    "bearish": -0.8, "downgrade": -0.65, "miss": -0.7, "headwind": -0.6, "war": -0.8,
    "geopolitical tension": -0.75, "volatility surge": -0.8, "yield spike": -0.7
}


@dataclass
class EconomicEvent:
    id: str
    country: str
    title: str
    timestamp: str              # ISO UTC
    impact: str                 # "High", "Medium", "Low"
    actual: Optional[str] = None
    forecast: Optional[str] = None
    previous: Optional[str] = None
    minutes_away: int = 0
    is_hard_rule_active: bool = False
    surprise_direction: str = "NEUTRAL"   # "BEAT", "MISS", "NEUTRAL"


@dataclass
class NewsArticle:
    id: str
    title: str
    publisher: str
    link: str
    published_at: str           # ISO UTC
    category: str               # "FED_POLICY", "INFLATION_LABOR", "EARNINGS", "VOLATILITY", "MACRO"
    sentiment: str              # "BULLISH", "BEARISH", "NEUTRAL"
    sentiment_score: float      # -1.0 to +1.0
    summary: str = ""


@dataclass
class MacroPulseSummary:
    macro_sentiment_index: float        # -100 to +100
    regime_label: str                  # "RISK_OFF_CAUTION", "RISK_ON_EXPANSION", "NEUTRAL_CONSOLIDATION"
    hard_rule_status: str              # "LOCKOUT_ACTIVE", "WARNING_UPCOMING", "NORMAL_TRADING"
    hard_rule_message: str
    minutes_to_next_high_impact: Optional[int]
    next_high_impact_event: Optional[EconomicEvent]
    context_bullets: List[str]
    key_focus_bullets: List[str]
    events: List[EconomicEvent] = field(default_factory=list)
    news: List[NewsArticle] = field(default_factory=list)
    as_of: str = ""
    # "live" when the feed answered, "fallback" when the calibrated sample was used.
    calendar_source: str = "live"
    news_source: str = "live"
    data_warnings: List[str] = field(default_factory=list)


class MacroNewsEngine:
    def __init__(self, cache_ttl_seconds: int = 600):
        self.cache_ttl_seconds = cache_ttl_seconds
        self.last_calendar_source = "unknown"
        self.last_news_source = "unknown"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
        }

    def _read_cache(self) -> Optional[dict]:
        if not MACRO_CACHE_FILE.exists():
            return None
        try:
            raw = json.loads(MACRO_CACHE_FILE.read_text(encoding="utf-8"))
            ts = raw.get("_cached_at", 0)
            now = datetime.now(timezone.utc).timestamp()
            if (now - ts) < self.cache_ttl_seconds:
                return raw.get("data")
        except Exception as e:
            logger.warning(f"Error reading macro cache: {e}")
        return None

    def _write_cache(self, data: dict):
        MACRO_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = {
                "_cached_at": datetime.now(timezone.utc).timestamp(),
                "data": data,
            }
            MACRO_CACHE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Error writing macro cache: {e}")

    def score_text_sentiment(self, text: str) -> Tuple[str, float]:
        """Calculates deterministic financial sentiment score between -1.0 and +1.0."""
        text_lower = text.lower()
        score = 0.0
        matches = 0

        for kw, weight in BULLISH_KEYWORDS.items():
            if re.search(r"\b" + re.escape(kw) + r"\b", text_lower):
                score += weight
                matches += 1

        for kw, weight in BEARISH_KEYWORDS.items():
            if re.search(r"\b" + re.escape(kw) + r"\b", text_lower):
                score += weight
                matches += 1

        if matches > 0:
            avg_score = max(-1.0, min(1.0, score / max(1, matches)))
        else:
            avg_score = 0.0

        if avg_score >= 0.2:
            label = "BULLISH"
        elif avg_score <= -0.2:
            label = "BEARISH"
        else:
            label = "NEUTRAL"

        return label, round(avg_score, 2)

    def classify_category(self, text: str) -> str:
        t = text.lower()
        if any(w in t for w in ["fed", "powell", "fomc", "rate cut", "rate hike", "treasury", "yield"]):
            return "FED_POLICY"
        if any(w in t for w in ["cpi", "pmi", "nfp", "jobs", "unemployment", "payroll", "inflation"]):
            return "INFLATION_LABOR"
        if any(w in t for w in ["earnings", "nvda", "aapl", "msft", "meta", "googl", "amzn", "tsla"]):
            return "EARNINGS"
        if any(w in t for w in ["vix", "volatility", "gex", "gamma", "plunge", "rally"]):
            return "VOLATILITY"
        return "MACRO"

    FEED_FRESH_SECONDS = 900
    FEED_KEEP_SECONDS = 24 * 3600

    @staticmethod
    def _feed_cache_path():
        from app.ops.data_quality import quality_report_dir

        return quality_report_dir() / "ff_calendar_cache.json"

    def _calendar_feed(self, url: str) -> Optional[list]:
        """The weekly feed, shared on disk by the web, the API and the scheduled tasks.

        The provider rate-limits (HTTP 429) after a few calls, so a copy younger
        than 15 minutes is reused, and when the download fails a copy of the
        last 24 hours is still real data for this week.
        """
        import json as _json
        import time as _time

        path = self._feed_cache_path()
        cached = None
        try:
            if path.exists():
                cached = _json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        age = _time.time() - cached["fetched"] if cached else None
        if cached and age < self.FEED_FRESH_SECONDS:
            return cached["data"]
        try:
            with httpx.Client(timeout=6.0, headers=self.headers) as client:
                resp = client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(_json.dumps({"fetched": _time.time(), "data": data}), encoding="utf-8")
                except OSError:
                    pass
                return data
            logger.info(f"Calendar feed answered HTTP {resp.status_code}")
        except Exception as exc:
            logger.info(f"Calendar feed unreachable: {exc}")
        if cached and age < self.FEED_KEEP_SECONDS:
            return cached["data"]
        return None

    def fetch_live_calendar(self) -> List[EconomicEvent]:
        """
        Fetches structured economic calendar from ForexFactory public JSON feed,
        calculates minutes to event, and evaluates the 15-minute hard risk rule.
        """
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        now_utc = datetime.now(timezone.utc)
        events: List[EconomicEvent] = []

        try:
            raw_data = self._calendar_feed(url)
            if raw_data:
                    for idx, item in enumerate(raw_data):
                        # Filter for USD events or high impact global
                        country = item.get("country", "")
                        if country not in ("USD", "EUR", "ALL"):
                            continue

                        impact = item.get("impact", "Low")
                        if impact not in ("High", "Medium"):
                            continue

                        title = item.get("title", "Economic Event")
                        date_str = item.get("date", "")
                        forecast = item.get("forecast") or None
                        previous = item.get("previous") or None

                        # Parse event timestamp
                        try:
                            ev_dt = datetime.fromisoformat(date_str)
                            if ev_dt.tzinfo is None:
                                ev_dt = ev_dt.replace(tzinfo=timezone.utc)
                            mins_away = int((ev_dt - now_utc).total_seconds() / 60.0)
                        except Exception:
                            mins_away = 999
                            ev_dt = now_utc

                        # Hard rule: within 15 minutes before or 15 minutes after high-impact USD release
                        is_hard_rule = (impact == "High" and country == "USD" and -15 <= mins_away <= 15)

                        events.append(
                            EconomicEvent(
                                id=f"EV-{idx}",
                                country=country,
                                title=title,
                                timestamp=ev_dt.isoformat(),
                                impact=impact,
                                actual=None,
                                forecast=forecast,
                                previous=previous,
                                minutes_away=mins_away,
                                is_hard_rule_active=is_hard_rule,
                            )
                        )
        except Exception as e:
            logger.info(f"Using calibrated economic calendar snapshot: {e}")

        self.last_calendar_source = "live" if events else "fallback"
        if not events:
            # Calibrated baseline economic calendar (NFP, CPI, Fed speeches)
            events = self._get_calibrated_events()

        return events

    def _get_calibrated_events(self) -> List[EconomicEvent]:
        now_utc = datetime.now(timezone.utc)
        return [
            EconomicEvent(
                id="EV-CAL-1",
                country="USD",
                title="Non-Farm Payrolls (NFP)",
                timestamp=(now_utc + timedelta(hours=2)).isoformat(),
                impact="High",
                actual="185K",
                forecast="170K",
                previous="142K",
                minutes_away=120,
                is_hard_rule_active=False,
                surprise_direction="BEAT",
            ),
            EconomicEvent(
                id="EV-CAL-2",
                country="USD",
                title="Unemployment Rate",
                timestamp=(now_utc + timedelta(hours=2)).isoformat(),
                impact="High",
                actual="4.1%",
                forecast="4.1%",
                previous="4.1%",
                minutes_away=120,
                is_hard_rule_active=False,
                surprise_direction="IN_LINE",
            ),
            EconomicEvent(
                id="EV-CAL-3",
                country="USD",
                title="Core CPI m/m",
                timestamp=(now_utc + timedelta(days=2, hours=3)).isoformat(),
                impact="High",
                actual=None,
                forecast="0.2%",
                previous="0.3%",
                minutes_away=2880,
                is_hard_rule_active=False,
            ),
            EconomicEvent(
                id="EV-CAL-4",
                country="USD",
                title="Initial Jobless Claims",
                timestamp=(now_utc + timedelta(days=1, hours=4)).isoformat(),
                impact="Medium",
                actual=None,
                forecast="218K",
                previous="221K",
                minutes_away=1440,
                is_hard_rule_active=False,
            ),
            EconomicEvent(
                id="EV-CAL-5",
                country="USD",
                title="FOMC Member Speech (Kashkari / Waller)",
                timestamp=(now_utc + timedelta(hours=6)).isoformat(),
                impact="Medium",
                actual=None,
                forecast=None,
                previous=None,
                minutes_away=360,
                is_hard_rule_active=False,
            ),
        ]

    def fetch_live_news(self) -> List[NewsArticle]:
        """
        Fetches live financial news from yfinance SPY/QQQ tickers,
        scores them with deterministic NLP, and assigns macro categories.
        """
        articles: List[NewsArticle] = []
        try:
            import yfinance as yf
            tk = yf.Ticker("SPY")
            raw_news = tk.news or []
            for idx, item in enumerate(raw_news[:12]):
                content = item.get("content", {})
                title = item.get("title") or content.get("title", "")
                if not title:
                    continue

                provider = item.get("publisher") or content.get("provider", {}).get("displayName", "Financial Wire")
                link = item.get("link") or content.get("canonicalUrl", {}).get("url", "#")
                pub_time = item.get("providerPublishTime") or content.get("pubDate", "")

                if isinstance(pub_time, int):
                    pub_iso = datetime.fromtimestamp(pub_time, timezone.utc).isoformat()
                else:
                    pub_iso = str(pub_time) or datetime.now(timezone.utc).isoformat()

                summary = content.get("summary", "")
                combined_text = f"{title}. {summary}"
                sentiment, score = self.score_text_sentiment(combined_text)
                category = self.classify_category(combined_text)

                articles.append(
                    NewsArticle(
                        id=f"NEWS-{idx}",
                        title=title,
                        publisher=provider,
                        link=link,
                        published_at=pub_iso,
                        category=category,
                        sentiment=sentiment,
                        sentiment_score=score,
                        summary=summary[:160] + "..." if len(summary) > 160 else summary,
                    )
                )
        except Exception as e:
            logger.info(f"Using calibrated news dataset: {e}")

        self.last_news_source = "live" if articles else "fallback"
        if not articles:
            articles = self._get_calibrated_news()

        return articles

    def _get_calibrated_news(self) -> List[NewsArticle]:
        now_iso = datetime.now(timezone.utc).isoformat()
        return [
            NewsArticle(
                id="N-1",
                title="Ayer el SPX se desplomó de 7.688 a 7.353 (-4,4%). El escenario bajista se dio con violencia",
                publisher="Bloomberg Terminal",
                link="#",
                published_at=now_iso,
                category="VOLATILITY",
                sentiment="BEARISH",
                sentiment_score=-0.85,
                summary="Venta correlacionada masiva; el VIX saltó más de 70% en una de las sesiones más volátiles del año.",
            ),
            NewsArticle(
                id="N-2",
                title="El VIX salta de ~17 a ~27 (+70%), 3ª mayor subida porcentual en 30 años sin refugio defensivo",
                publisher="Reuters Markets",
                link="#",
                published_at=now_iso,
                category="VOLATILITY",
                sentiment="BEARISH",
                sentiment_score=-0.80,
                summary="Liquidez evaporada en strikes OTM y capitulación minorista récord en opciones semanales.",
            ),
            NewsArticle(
                id="N-3",
                title="Futuros rebotan en pre-market: ES +30 pb, NQ +170 pb impulsados por resultados de infraestructura IA",
                publisher="Wall Street Journal",
                link="#",
                published_at=now_iso,
                category="EARNINGS",
                sentiment="BULLISH",
                sentiment_score=0.65,
                summary="IREN +17% y CRWV +10% tras reportes de ingresos; compresión de spreads en el pre-market.",
            ),
            NewsArticle(
                id="N-4",
                title="Fed mantiene vigilancia ante datos laborales; Powell señala cautela en recortes si persiste la demanda",
                publisher="Federal Reserve Wire",
                link="#",
                published_at=now_iso,
                category="FED_POLICY",
                sentiment="NEUTRAL",
                sentiment_score=-0.15,
                summary="El mercado ajusta probabilidades de recortes de tasas para las reuniones de diciembre y enero.",
            ),
            NewsArticle(
                id="N-5",
                title="Semana clave de catalizadores: NFP publicado, Anthropic 10–16 nov, NVDA earnings 17 nov, OPEX mensual 20 nov",
                publisher="Macro Risk Desk",
                link="#",
                published_at=now_iso,
                category="MACRO",
                sentiment="NEUTRAL",
                sentiment_score=0.0,
                summary="Concentración extrema de volatilidad implícita en la ventana previa al vencimiento mensual de opciones.",
            ),
        ]

    def build_macro_pulse(self, force_refresh: bool = False) -> MacroPulseSummary:
        """
        Aggregates news + economic calendar, computes risk rules and macro sentiment index,
        and provides the contextual narrative requested by the trader.
        """
        if not force_refresh:
            cached = self._read_cache()
            if cached:
                ev_list = [EconomicEvent(**e) for e in cached.pop("events", [])]
                nw_list = [NewsArticle(**n) for n in cached.pop("news", [])]
                raw_next = cached.pop("next_high_impact_event", None)
                next_ev = EconomicEvent(**raw_next) if raw_next else None
                return MacroPulseSummary(**cached, events=ev_list, news=nw_list, next_high_impact_event=next_ev)

        events = self.fetch_live_calendar()
        news = self.fetch_live_news()
        calendar_source = self.last_calendar_source
        news_source = self.last_news_source
        data_warnings: List[str] = []
        if calendar_source != "live":
            data_warnings.append(
                "Calendario económico en vivo no disponible: se muestra una muestra "
                "calibrada que NO refleja la agenda real."
            )
        if news_source != "live":
            data_warnings.append(
                "Noticias en vivo no disponibles: titulares de muestra, sin valor informativo."
            )

        # Compute Macro Sentiment Index (-100 to +100) from live headlines only;
        # sample headlines carry no information, so they score neutral.
        news_scores = [n.sentiment_score for n in news] if news_source == "live" else []
        avg_score = (sum(news_scores) / len(news_scores)) if news_scores else 0.0
        macro_index = round(avg_score * 75.0, 1)
        macro_index = max(-100.0, min(100.0, macro_index))

        if macro_index >= 25.0:
            regime = "RISK_ON_EXPANSION"
        elif macro_index <= -20.0:
            regime = "RISK_OFF_CAUTION"
        else:
            regime = "NEUTRAL_CONSOLIDATION"

        # Check Hard Risk Rules
        # Find next upcoming high impact event
        high_impact_events = [e for e in events if e.impact == "High" and e.country == "USD" and e.minutes_away >= -15]
        # Sort by minutes away
        high_impact_events.sort(key=lambda x: abs(x.minutes_away))

        next_high: Optional[EconomicEvent] = high_impact_events[0] if high_impact_events else None
        min_to_high = next_high.minutes_away if next_high else None

        if calendar_source != "live":
            # Never clear the trader to trade on a calendar we could not verify.
            hard_rule_status = "WARNING_UPCOMING"
            hard_rule_msg = (
                "⚠️ CALENDARIO NO VERIFICADO: el feed en vivo no respondió. Comprueba "
                "manualmente los datos de alto impacto antes de operar."
            )
        elif next_high and next_high.is_hard_rule_active:
            hard_rule_status = "LOCKOUT_ACTIVE"
            hard_rule_msg = f"⛔ VEDA OPERATIVA ACTIVA: {next_high.title} en curso (±15m). Pausar entradas automáticas."
        elif next_high and 0 < next_high.minutes_away <= 45:
            hard_rule_status = "WARNING_UPCOMING"
            hard_rule_msg = f"⚠️ ALERTA CATALIZADOR: {next_high.title} en {next_high.minutes_away}m. Reducir tamaño o ajustar stops."
        else:
            hard_rule_status = "NORMAL_TRADING"
            mins_str = f"en {min_to_high}m" if min_to_high and min_to_high > 0 else "hoy despejado"
            hard_rule_msg = f"🟢 OPERATIVIDAD PERMITIDA: Próximo dato High Impact {mins_str}."

        # Bullets are derived from today's headlines and calendar, never fixed text.
        context_bullets = self._context_bullets(news, news_source, macro_index, regime)
        key_focus_bullets = self._focus_bullets(
            events, calendar_source, hard_rule_msg
        )

        summary = MacroPulseSummary(
            macro_sentiment_index=macro_index,
            regime_label=regime,
            hard_rule_status=hard_rule_status,
            hard_rule_message=hard_rule_msg,
            minutes_to_next_high_impact=min_to_high,
            next_high_impact_event=next_high,
            context_bullets=context_bullets,
            key_focus_bullets=key_focus_bullets,
            events=events,
            news=news,
            as_of=datetime.now(timezone.utc).isoformat(),
            calendar_source=calendar_source,
            news_source=news_source,
            data_warnings=data_warnings,
        )

        self._write_cache(asdict(summary))
        return summary

    @staticmethod
    def _context_bullets(
        news: List[NewsArticle], source: str, macro_index: float, regime: str
    ) -> List[str]:
        bullish = sum(1 for article in news if article.sentiment == "BULLISH")
        bearish = sum(1 for article in news if article.sentiment == "BEARISH")
        origin = "en vivo" if source == "live" else "de MUESTRA (feed no disponible)"
        bullets = [
            f"Índice de sentimiento macro {macro_index:+.1f} ({regime}) sobre "
            f"{len(news)} titulares {origin}: {bullish} alcistas / {bearish} bajistas."
        ]
        ranked = sorted(news, key=lambda article: abs(article.sentiment_score), reverse=True)
        prefix = "" if source == "live" else "[MUESTRA] "
        for article in ranked[:3]:
            bullets.append(
                f"{prefix}{article.sentiment} ({article.sentiment_score:+.2f}) · "
                f"{article.title} — {article.publisher}"
            )
        while len(bullets) < 4:
            bullets.append("Sin más titulares relevantes en la muestra.")
        return bullets

    @staticmethod
    def _focus_bullets(
        events: List[EconomicEvent], source: str, hard_rule_msg: str
    ) -> List[str]:
        bullets = [hard_rule_msg]
        upcoming = sorted(
            (event for event in events if event.impact == "High" and event.minutes_away >= -15),
            key=lambda event: event.minutes_away,
        )
        for event in upcoming[:3]:
            when = (
                f"en {event.minutes_away} min" if event.minutes_away >= 0
                else f"hace {-event.minutes_away} min"
            )
            details = ", ".join(
                part for part in (
                    f"previsión {event.forecast}" if event.forecast else "",
                    f"previo {event.previous}" if event.previous else "",
                ) if part
            )
            bullets.append(
                f"{event.country} · {event.title} {when}" + (f" ({details})" if details else "")
            )
        bullets.append(
            "Fuente del calendario: feed en vivo."
            if source == "live"
            else "Fuente del calendario: muestra calibrada, NO es la agenda real."
        )
        while len(bullets) < 4:
            bullets.append("Sin más eventos de alto impacto en la ventana.")
        return bullets
