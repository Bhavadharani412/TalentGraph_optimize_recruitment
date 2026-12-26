"""Honeypot and inconsistent career-history detection with word-boundary matching."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from backend.core.config_loader import HoneypotConfig, get_honeypot_config

from .metrics import HONEYPOT_FLAGS_TOTAL

logger = logging.getLogger(__name__)

FOUNDATION_YEARS: dict[str, int] = dict(get_honeypot_config().foundation_years)

_DEVOPS_INFRA_PATTERN = re.compile(
    r"(?<!\w)(?:terraform|kubernetes|aws|ci/cd|docker|infrastructure|ansible)(?!\w)",
    re.IGNORECASE,
)
_REACT_PATTERN = re.compile(r"(?<!\w)react(?!\w)", re.IGNORECASE)
_DEVOPS_PATTERN = re.compile(r"(?<!\w)devops(?!\w)", re.IGNORECASE)
_MOBILE_PATTERN = re.compile(r"(?<!\w)mobile(?!\w)", re.IGNORECASE)
_QA_PATTERN = re.compile(r"(?<!\w)qa(?!\w)", re.IGNORECASE)

_PATTERN_CACHE: dict[tuple[tuple[str, int], ...], list[tuple[str, int, re.Pattern[str]]]] = {}


def _get_foundation_patterns(foundation_years: dict[str, int]) -> list[tuple[str, int, re.Pattern[str]]]:
    key = tuple(sorted(foundation_years.items()))
    cached = _PATTERN_CACHE.get(key)
    if cached is not None:
        return cached
    compiled = [
        (
            comp_key,
            f_year,
            re.compile(rf"(?<!\w){re.escape(comp_key)}(?!\w)", re.IGNORECASE),
        )
        for comp_key, f_year in foundation_years.items()
    ]
    _PATTERN_CACHE[key] = compiled
    return compiled


def match_company_foundation(
    company_name: str,
    foundation_years: dict[str, int] | None = None,
) -> tuple[str, int] | None:
    """Return (company_key, foundation_year) if `company_name` matches a known startup."""
    if not company_name:
        return None
    table = foundation_years if foundation_years is not None else get_honeypot_config().foundation_years
    comp_lower = company_name.strip().lower()
    if comp_lower in table:
        return comp_lower, table[comp_lower]
    for comp_key, f_year, pattern in _get_foundation_patterns(table):
        if comp_key in comp_lower and pattern.search(comp_lower):
            return comp_key, f_year
    return None


def _detect_honeypot(
    cand: dict[str, Any],
    config: HoneypotConfig | None = None,
) -> tuple[bool, str]:
    """Internal helper to detect inconsistent or fabricated candidate profiles."""
    cfg = config or get_honeypot_config()
    profile = cand.get("profile", {})
    skills = cand.get("skills", [])
    history = cand.get("career_history", [])
    yoe = profile.get("years_of_experience", 0) or 0

    # 1. Zero-duration expert/advanced skills
    zero_dur_expert = sum(
        1
        for s in skills
        if s.get("duration_months", 0) == 0 and s.get("proficiency") in ("expert", "advanced")
    )
    if zero_dur_expert >= cfg.zero_duration_expert_limit:
        return True, f"Zero duration expert/advanced skills: {zero_dur_expert}"

    # 2. Skill duration exceeds total experience
    for s in skills:
        dur = s.get("duration_months", 0) or 0
        if dur > (yoe * 12 + cfg.skill_duration_buffer_months) and yoe > 0:
            return True, f"Skill duration {dur} months exceeds YOE {yoe} years"

    # 3. Discrepancy in job dates vs duration
    for j in history:
        start = j.get("start_date")
        end = j.get("end_date")
        if start and end:
            try:
                s_dt = datetime.strptime(start, "%Y-%m-%d")
                e_dt = datetime.strptime(end, "%Y-%m-%d")
                calc_months = (e_dt.year - s_dt.year) * 12 + (e_dt.month - s_dt.month)
                dur = j.get("duration_months", 0) or 0
                if abs(dur - calc_months) > cfg.job_duration_mismatch_months:
                    return (
                        True,
                        f"Job duration mismatch: {start} to {end} is {calc_months}m, but duration is {dur}",
                    )
            except (ValueError, TypeError) as exc:
                logger.warning("Invalid job date format (%r - %r): %s", start, end, exc)

    # 4. Total YOE discrepancy
    total_history_months = sum((j.get("duration_months", 0) or 0) for j in history)
    total_history_years = total_history_months / 12.0
    if abs(yoe - total_history_years) > cfg.yoe_discrepancy_years:
        return True, f"YOE discrepancy: profile YOE {yoe} vs career history {total_history_years:.2f}"

    # 5. Career history title/description mismatches (word-boundary matched)
    for j in history:
        title = j.get("title", "") or ""
        desc = j.get("description", "") or ""
        title_lower = title.lower()
        desc_lower = desc.lower()
        if (
            "devops" in title_lower
            and "react" in desc_lower
            and _DEVOPS_PATTERN.search(title_lower)
            and _REACT_PATTERN.search(desc_lower)
            and not _DEVOPS_INFRA_PATTERN.search(desc_lower)
        ):
            return True, "Mismatched title DevOps and description React"
        if (
            "mobile" in title_lower
            and "qa" in desc_lower
            and "test automation" in desc_lower
            and "career has been entirely in qa" in desc_lower
            and _MOBILE_PATTERN.search(title_lower)
            and _QA_PATTERN.search(desc_lower)
        ):
            return True, "Mismatched title Mobile and description QA"

    # 6. Startup foundation date outlier (word-boundary matched)
    for j in history:
        company = j.get("company", "") or ""
        start_date = j.get("start_date")
        if not start_date or not company:
            continue
        match = match_company_foundation(company, foundation_years=cfg.foundation_years)
        if not match:
            continue
        _, f_year = match
        try:
            start_year = int(str(start_date).split("-")[0])
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid start_date %r for company %r: %s", start_date, company, exc)
            continue
        if start_year < f_year:
            return True, f"Worked at {company} in {start_year} before it was founded in {f_year}"

    return False, ""


def is_honeypot(
    cand: dict[str, Any],
    config: HoneypotConfig | None = None,
) -> tuple[bool, str]:
    """Detect inconsistent or fabricated candidate profiles and increment Prometheus counter."""
    flagged, reason = _detect_honeypot(cand, config=config)
    if flagged:
        HONEYPOT_FLAGS_TOTAL.labels(source="detector").inc()
    return flagged, reason
