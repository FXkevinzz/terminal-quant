"""
BriefingContext v0.2 - Pydantic Data Contract.
All briefings are deterministically generated from this validated structure.
If a value is not in BriefingContext, it cannot appear in the briefing.
"""

from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class OverallHealthStatus(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    STALE = "stale"


class SourceStatus(str, Enum):
    OK = "ok"
    DELAYED = "delayed"
    DOWN = "down"


class SourceHealth(BaseModel):
    source: str
    last_update: datetime
    age_seconds: float
    status: SourceStatus


class DataHealth(BaseModel):
    overall: OverallHealthStatus
    per_source: List[SourceHealth] = Field(default_factory=list)


class GammaRegime(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class GammaWindow(str, Enum):
    ZERO_DTE = "0DTE"
    SEVEN_D = "7D"
    THIRTY_D = "30D"
    TOTAL = "total"


class VixTermStructure(str, Enum):
    CONTANGO = "contango"
    BACKWARDATION = "backwardation"
    FLAT = "flat"


class CorrelationRegime(str, Enum):
    RISK_ON = "risk_on"
    RISK_OFF_CORRELATED = "risk_off_correlated"
    MIXED = "mixed"


class LiquidityRegime(str, Enum):
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    ILLIQUID = "illiquid"


class ImpliedMove(BaseModel):
    sigma_multiple: float = 1.0
    low: float
    high: float
    method: str = "vix_30d_annualized"


class ExpectedMoveRange(BaseModel):
    low: float
    high: float

    @model_validator(mode="after")
    def validate_order(self) -> "ExpectedMoveRange":
        if self.low >= self.high:
            raise ValueError("Expected-move low must be below high.")
        return self


class VixChange(BaseModel):
    value: float
    unit: Literal["points", "percent"]


class MarketRegime(BaseModel):
    gamma_regime: GammaRegime
    gamma_window: GammaWindow = GammaWindow.TOTAL
    vix: Optional[float] = None
    vix_percentile_1y: Optional[float] = None
    vix_change_pct: Optional[float] = None
    vix_change_percentile_since_1990: Optional[float] = None
    vix_sample_size_since_1990: Optional[int] = None
    vix_as_of_date: Optional[date] = None
    vix_term_structure: Optional[VixTermStructure] = None
    implied_move: Optional[ImpliedMove] = None
    correlation_regime: Optional[CorrelationRegime] = None
    liquidity: Optional[LiquidityRegime] = LiquidityRegime.NORMAL


class BiasLabel(str, Enum):
    MUY_ALCISTA = "muy_alcista"
    ALCISTA = "alcista"
    NEUTRAL = "neutral"
    BAJISTA = "bajista"
    MUY_BAJISTA = "muy_bajista"


class BiasMethod(str, Enum):
    HEURISTIC_V0 = "heuristic_v0"
    REGRESSION_CALIBRATED = "regression_calibrated"
    ML_CHAMPION = "ml_champion"


class BiasFactor(BaseModel):
    name: str
    value: Any
    weight: float
    contribution: float


class BiasSummary(BaseModel):
    score: int = Field(ge=-100, le=100)
    label: BiasLabel
    confidence: int = Field(ge=0, le=100)
    method: BiasMethod = BiasMethod.HEURISTIC_V0
    brier_score: Optional[float] = None
    factors: List[BiasFactor] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)


class PriceLevel(BaseModel):
    price: float
    type: str  # e.g., call_wall, put_wall, major, g_flip, 5g_confluence, 8g_confluence, technical, friction
    source: str  # e.g., gex_levels_v4, spotgamma, manual_confluence
    ts: datetime
    strength: int = Field(ge=1, le=5)
    expiry: Optional[str] = None
    description: Optional[str] = None
    greeks: Optional[List[str]] = None


class InstrumentLevels(BaseModel):
    symbol: str
    spot: float
    spot_ts: datetime
    resistances: List[PriceLevel] = Field(default_factory=list)
    supports: List[PriceLevel] = Field(default_factory=list)
    g_flip: Optional[float] = None
    put_wall_major: Optional[float] = None
    call_wall_major: Optional[float] = None
    max_pain: Optional[float] = None
    max_pain_expiry: Optional[date] = None
    call_open_interest: Optional[int] = None
    put_open_interest: Optional[int] = None
    options_source_timestamp: Optional[str] = None
    options_fetched_at: Optional[datetime] = None
    options_source: Optional[str] = None
    expected_move_1sigma: Optional[float] = None
    prior_close: Optional[float] = None
    change_1d_pct: Optional[float] = None


class PreMarketInstrumentLevels(BaseModel):
    spot: Optional[float] = None
    g_flip: Optional[float] = None
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    max_pain: Optional[float] = None
    resistances: List[float] = Field(default_factory=list)
    supports: List[float] = Field(default_factory=list)


class ScenarioProbabilitySource(str, Enum):
    SUBJECTIVE_V0 = "subjective_v0"
    ANALOG_BASE_RATE = "analog_base_rate"
    CALIBRATED_MODEL = "calibrated_model"


class ScenarioHorizon(str, Enum):
    INTRADAY = "intradia"
    ONE_DAY = "1d"
    ONE_WEEK = "1w"


class ScenarioSize(str, Enum):
    MINIMO = "minimo"
    BAJO = "bajo"
    NORMAL = "normal"
    ALTO = "alto"


class Scenario(BaseModel):
    id: str  # "A", "B", "C"
    name: str
    probability: Optional[float] = None  # None while subjective_v0
    probability_label: str  # Ordinal, e.g. "ligera ventaja", "moderada"
    probability_source: ScenarioProbabilitySource = ScenarioProbabilitySource.SUBJECTIVE_V0
    sample_size: Optional[int] = None
    trigger: List[str]
    invalidation: str
    targets: List[float]
    entry: str
    stop: str
    rr: Optional[float] = None
    horizon: ScenarioHorizon = ScenarioHorizon.INTRADAY
    size: ScenarioSize = ScenarioSize.NORMAL
    notes: Optional[str] = None


class AnalogTier(str, Enum):
    LONG_HISTORY = "long_history"
    GAMMA_CONDITIONAL = "gamma_conditional"


class AnalogGroup(BaseModel):
    tier: AnalogTier
    criteria: str
    sample_size: int
    effective_sample_size: int
    base_rate: float
    ci_low: float  # Wilson 95%
    ci_high: float  # Wilson 95%
    horizon: str = "1d"


class MacroEventType(str, Enum):
    MACRO = "macro"
    EARNINGS = "earnings"
    OPEX = "opex"
    VIX_EXPIRY = "vix_expiry"
    FOMC = "fomc"
    OTHER = "other"


class MacroImpact(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class MacroEvent(BaseModel):
    ts: datetime
    type: MacroEventType
    impact: MacroImpact
    name: str
    consensus: Optional[str] = None
    previous: Optional[str] = None


class BasisQuote(BaseModel):
    future_symbol: str
    index_symbol: str
    basis_value: float
    is_anomalous: bool = False
    notes: Optional[str] = None


class MasterLevel(BaseModel):
    zone_label: str
    spx_zone: str
    spy_equivalent: str
    es_equivalent: str
    above_rules: List[str] = Field(default_factory=list)
    below_rules: List[str] = Field(default_factory=list)


class PreMarketMasterLevel(BaseModel):
    price: float
    label: str
    side: Literal["support", "resistance", "pivot"]
    explicit: bool = False


class SessionType(str, Enum):
    PREMARKET = "premarket"
    CLOSE_PREVIEW = "close_preview"
    INTRADAY = "intraday"
    POSTCLOSE = "postclose"


class BriefingContext(BaseModel):
    schema_version: str = "0.2"
    report_id: str
    generated_at: datetime
    session: SessionType
    data_health: DataHealth
    regime: MarketRegime
    bias: BiasSummary
    yesterday_close: Optional[float] = None
    overnight_high: Optional[float] = None
    overnight_low: Optional[float] = None
    vix_level: Optional[float] = None
    vix_change: Optional[VixChange] = None
    mnq_basis: Optional[float] = None
    expected_move_range: Optional[ExpectedMoveRange] = None
    pre_market_instruments: Dict[str, PreMarketInstrumentLevels] = Field(default_factory=dict)
    instruments: Dict[str, InstrumentLevels] = Field(default_factory=dict)
    scenarios: List[Scenario] = Field(default_factory=list)
    analogs: List[AnalogGroup] = Field(default_factory=list)
    events: List[MacroEvent] = Field(default_factory=list)
    basis_data: Dict[str, BasisQuote] = Field(default_factory=dict)
    master_level: Optional[MasterLevel] = None
    pre_market_master_level: Optional[PreMarketMasterLevel] = None
    warnings: List[str] = Field(default_factory=list)
    diff_from_previous_report_id: Optional[str] = None

    @model_validator(mode="after")
    def validate_probabilities(self) -> "BriefingContext":
        # Rule: If subjective_v0, probability must be None
        for sc in self.scenarios:
            if sc.probability_source == ScenarioProbabilitySource.SUBJECTIVE_V0:
                if sc.probability is not None:
                    raise ValueError(
                        f"Scenario {sc.id} has subjective_v0 source; probability must be null (use probability_label)."
                    )
            elif sc.probability is not None:
                if sc.sample_size is None and sc.probability_source == ScenarioProbabilitySource.ANALOG_BASE_RATE:
                    raise ValueError(
                        f"Scenario {sc.id} has analog_base_rate with probability; sample_size must be declared."
                    )

        # Rule: If all scenarios have numerical probability, sum must be 100 (allowing small float epsilon)
        probabilities = [sc.probability for sc in self.scenarios if sc.probability is not None]
        if probabilities and len(probabilities) == len(self.scenarios):
            total_prob = sum(probabilities)
            if abs(total_prob - 100.0) > 0.5:
                raise ValueError(f"Scenario probabilities must sum to 100.0%, got {total_prob:.2f}%.")

        return self
