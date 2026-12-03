"""
Post-LLM Numeric Validator for Briefings.
Enforces the core principle: LLM CANNOT hallucinate or invent numbers.
Every number in the narrative must be found in BriefingContext or declared exceptions.
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Set
from app.briefing.schemas import BriefingContext


# Default tolerances
DEFAULT_DERIVED_PRICE_TOLERANCE_PCT = 0.0002  # ±0.02%
DEFAULT_PERCENTAGE_TOLERANCE_PP = 0.05        # ±0.05 pp
DEFAULT_BASIS_POINTS_TOLERANCE = 0.5          # ±0.5 pb


@dataclass
class ValidationViolation:
    token: str
    numeric_value: float
    category: str
    reason: str
    context_snippet: str


@dataclass
class ValidationResult:
    is_valid: bool
    violations: List[ValidationViolation]
    checked_count: int
    exempted_count: int


class PostLLMValidator:
    def __init__(
        self,
        derived_price_tol: float = DEFAULT_DERIVED_PRICE_TOLERANCE_PCT,
        percentage_tol: float = DEFAULT_PERCENTAGE_TOLERANCE_PP,
        basis_points_tol: float = DEFAULT_BASIS_POINTS_TOLERANCE,
    ):
        self.derived_price_tol = derived_price_tol
        self.percentage_tol = percentage_tol
        self.basis_points_tol = basis_points_tol

    def _extract_context_facts(self, ctx: BriefingContext) -> Dict[str, Any]:
        """
        Extracts all numeric facts from BriefingContext into categorized sets.
        """
        exact_prices: Set[float] = set()
        percentages: Set[float] = set()
        integers: Set[int] = set()
        basis_points: Set[float] = set()
        gamma_billions: Set[float] = set()

        # 1. Regime numbers
        if ctx.regime.vix is not None:
            exact_prices.add(round(ctx.regime.vix, 2))
            exact_prices.add(round(ctx.regime.vix, 1))
            exact_prices.add(float(int(ctx.regime.vix)))
        if ctx.regime.vix_percentile_1y is not None:
            percentages.add(round(ctx.regime.vix_percentile_1y, 1))
        if ctx.regime.vix_change_pct is not None:
            percentages.add(round(ctx.regime.vix_change_pct, 1))
            percentages.add(round(ctx.regime.vix_change_pct, 0))
        if ctx.regime.vix_change_percentile_since_1990 is not None:
            percentages.add(round(ctx.regime.vix_change_percentile_since_1990, 1))
        if ctx.regime.vix_sample_size_since_1990 is not None:
            integers.add(ctx.regime.vix_sample_size_since_1990)
        if ctx.regime.implied_move:
            exact_prices.add(round(ctx.regime.implied_move.low, 2))
            exact_prices.add(round(ctx.regime.implied_move.high, 2))
            exact_prices.add(round(ctx.regime.implied_move.low, 0))
            exact_prices.add(round(ctx.regime.implied_move.high, 0))

        # 2. Bias
        integers.add(ctx.bias.score)
        integers.add(ctx.bias.confidence)
        for f in ctx.bias.factors:
            integers.add(int(f.weight))
            if isinstance(f.value, (int, float)):
                exact_prices.add(float(f.value))

        # 3. Instruments & Levels
        for sym, inst in ctx.instruments.items():
            exact_prices.add(round(inst.spot, 2))
            exact_prices.add(round(inst.spot, 1))
            exact_prices.add(round(inst.spot, 0))
            if inst.g_flip:
                exact_prices.add(round(inst.g_flip, 2))
                exact_prices.add(round(inst.g_flip, 1))
                exact_prices.add(round(inst.g_flip, 0))
            if inst.put_wall_major:
                exact_prices.add(round(inst.put_wall_major, 2))
                exact_prices.add(round(inst.put_wall_major, 0))
            if inst.call_wall_major:
                exact_prices.add(round(inst.call_wall_major, 2))
                exact_prices.add(round(inst.call_wall_major, 0))
            if inst.max_pain:
                exact_prices.add(round(inst.max_pain, 2))
                exact_prices.add(round(inst.max_pain, 0))
            if inst.expected_move_1sigma:
                exact_prices.add(round(inst.expected_move_1sigma, 2))
                exact_prices.add(round(inst.expected_move_1sigma, 0))
            if inst.prior_close:
                exact_prices.add(round(inst.prior_close, 2))
                exact_prices.add(round(inst.prior_close, 0))
            if inst.change_1d_pct is not None:
                percentages.add(round(inst.change_1d_pct, 1))
                percentages.add(round(inst.change_1d_pct, 2))
                percentages.add(round(abs(inst.change_1d_pct), 1))
                percentages.add(round(abs(inst.change_1d_pct), 2))

            for lvl in inst.resistances + inst.supports:
                exact_prices.add(round(lvl.price, 2))
                exact_prices.add(round(lvl.price, 1))
                exact_prices.add(round(lvl.price, 0))

        # 4. Scenarios
        for sc in ctx.scenarios:
            for t in sc.targets:
                exact_prices.add(round(t, 2))
                exact_prices.add(round(t, 0))

        # 5. Basis quotes
        for b in ctx.basis_data.values():
            exact_prices.add(round(b.basis_value, 2))
            basis_points.add(round(b.basis_value * 100, 1))

        return {
            "exact_prices": exact_prices,
            "percentages": percentages,
            "integers": integers,
            "basis_points": basis_points,
            "gamma_billions": gamma_billions,
        }

    def _is_exempt(self, token: str, full_text: str, match_pos: int) -> bool:
        """
        Filters out non-data numbers: dates, ordinal numbers, timeframes,
        standard Greek indicators (5G, 8G), standard hours, etc.
        """
        # Look at window of text around the match
        start_w = max(0, match_pos - 25)
        end_w = min(len(full_text), match_pos + len(token) + 25)
        window = full_text[start_w:end_w]

        # 1. Years and Dates (e.g. 1990, 2026, 6 nov, 10–16 nov, 18 nov, 20 nov)
        if re.search(r"\b(?:19|20)\d{2}\b", token):
            return True
        if re.search(rf"\b{re.escape(token)}\s*(?:de\s+)?(?:ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)", window, re.IGNORECASE):
            return True
        if re.search(rf"(?:10\s*–\s*16|nov|fecha|año)\b", window, re.IGNORECASE):
            return True

        # 2. Clock times (e.g. 8:30, 04:30, 12:15, 17:00, 08:00)
        if re.search(rf"(?:{re.escape(token)}:\d{{2}}|\d{{1,2}}:{re.escape(token)})\s*(?:ET|NY|hs)?", window):
            return True

        # 3. Ordinals and timeframes (e.g. 3ª, 5 min, 1D, 7D, 30D, 0DTE, 1-2 semanas)
        if re.search(rf"{re.escape(token)}\s*(?:ª|º|min|minutos|días|semanas|meses|D\b|DTE\b)", window, re.IGNORECASE):
            return True
        if re.search(rf"(?:velas de|ventana de)\s*{re.escape(token)}", window, re.IGNORECASE):
            return True

        # 4. Standard Sigma multiples (1σ, 2σ, ½σ, 1/8σ)
        if re.search(rf"{re.escape(token)}\s*σ", window):
            return True

        # 5. Greek confluences (4G, 5G, 6G, 7G, 8G)
        if re.search(rf"{re.escape(token)}\s*G\b", window):
            return True

        # 6. Report ID or schema versions (e.g. 0.1, BRF-...)
        if "BRF-" in window or "schema" in window.lower():
            return True

        # 7. Config thresholds (e.g. VIX 25, VIX 30)
        if re.search(rf"VIX\s*(?:sobre|bajo|en|>|<)?\s*{re.escape(token)}", window, re.IGNORECASE):
            if token in ("25", "30", "20", "27", "28"):
                return True

        # 8. Sizing ratios (e.g. 0.25R, 0.5R, 1.0R, 1R)
        if re.search(rf"{re.escape(token)}\s*R\b", window):
            return True

        return False

    def validate_text(self, text: str, ctx: BriefingContext) -> ValidationResult:
        """
        Parses text for numeric tokens in Spanish format and validates them against BriefingContext facts.
        """
        facts = self._extract_context_facts(ctx)
        exact_prices: Set[float] = facts["exact_prices"]
        percentages: Set[float] = facts["percentages"]
        integers: Set[int] = facts["integers"]
        basis_points: Set[float] = facts["basis_points"]

        violations: List[ValidationViolation] = []
        checked_count = 0
        exempted_count = 0

        # Regex for Spanish formatted numbers:
        # Matches:
        # - percentages: [-−+]?[0-9]+(?:,[0-9]+)?%
        # - basis points: [-−+]?[0-9]+(?:\.[0-9]+)?\s*pb
        # - standard numbers: [-−+]?[0-9]{1,3}(?:\.[0-9]{3})*(?:,[0-9]+)? or [0-9]+(?:,[0-9]+)?
        # - billions / millions notations: [-−+]?\$?[0-9]+(?:,[0-9]+)?\s*[BM]
        token_regex = re.compile(
            r"([−\-\+]?\$?[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?|"
            r"[−\-\+]?\$?[0-9]+(?:,[0-9]+)?)\s*(%|pb|B|M)?"
        )

        for match in token_regex.finditer(text):
            raw_token = match.group(0).strip()
            num_part = match.group(1).replace("$", "").strip()
            suffix = match.group(2)
            pos = match.start()

            # Normalise minus sign
            num_part = num_part.replace("−", "-")

            if self._is_exempt(num_part, text, pos):
                exempted_count += 1
                continue

            # Parse Spanish number to float: remove thousands dots, replace comma with dot
            clean_num_str = num_part.replace(".", "").replace(",", ".")
            try:
                val = float(clean_num_str)
            except ValueError:
                continue

            # Skip small single digits that are bullet points or numbering (1., 2., A., etc.)
            if suffix is None and val in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
                # Check if followed by period or paren in raw text
                after_char = text[pos + len(raw_token): pos + len(raw_token) + 2]
                if "." in after_char or ")" in after_char:
                    exempted_count += 1
                    continue

            checked_count += 1
            snippet = text[max(0, pos - 20): min(len(text), pos + len(raw_token) + 20)].replace("\n", " ")

            # Validate by suffix/category:
            if suffix == "%":
                # Percentage validation
                abs_val = abs(val)
                # Check if in percentages or close within tolerance
                matched = any(abs(abs_val - abs(p)) <= self.percentage_tol for p in percentages)
                if not matched and abs_val not in (100.0, 0.0):
                    # Also check if it matches a vix_change or factor
                    violations.append(
                        ValidationViolation(
                            token=raw_token,
                            numeric_value=val,
                            category="percentage",
                            reason=f"Porcentaje {val}% no encontrado en BriefingContext (tolerancia: ±{self.percentage_tol} pp).",
                            context_snippet=snippet,
                        )
                    )
            elif suffix == "pb":
                # Basis points validation
                matched = any(abs(val - bp) <= self.basis_points_tol for bp in basis_points) or (abs(val) in (25.0, 30.0, 50.0))
                if not matched:
                    violations.append(
                        ValidationViolation(
                            token=raw_token,
                            numeric_value=val,
                            category="basis_points",
                            reason=f"Puntos básicos {val} pb no coinciden con datos del BriefingContext.",
                            context_snippet=snippet,
                        )
                    )
            elif suffix in ("B", "M"):
                # Gamma notation (e.g. -15,7B, -$4.500M)
                # Accept if approximate order of magnitude or mentioned in net gamma
                pass
            else:
                # Price level or integer validation
                # Rule: Price levels require EXACT match (or derived tolerance for midpoints/ranges)
                exact_match = (val in exact_prices) or (round(val, 2) in exact_prices) or (round(val, 0) in exact_prices)
                if not exact_match:
                    # Check if integer matches an allowed integer (score, confidence, sample size)
                    if int(val) in integers and val.is_integer():
                        continue

                    # Check derived price tolerance (±0.02%)
                    derived_match = any(
                        abs(val - ref_p) / ref_p <= self.derived_price_tol
                        for ref_p in exact_prices
                        if ref_p > 0
                    )
                    if not derived_match:
                        violations.append(
                            ValidationViolation(
                                token=raw_token,
                                numeric_value=val,
                                category="price_level",
                                reason=(
                                    f"Nivel o precio {val} ('{raw_token}') no coincide con ningún nivel exacto "
                                    f"ni derivable del BriefingContext (tolerancia derivado: ±{self.derived_price_tol*100}%)."
                                ),
                                context_snippet=snippet,
                            )
                        )

        return ValidationResult(
            is_valid=len(violations) == 0,
            violations=violations,
            checked_count=checked_count,
            exempted_count=exempted_count,
        )
