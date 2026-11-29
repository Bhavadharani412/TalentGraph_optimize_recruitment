"""Honeypot and inconsistent career-history detection with word-boundary matching."""

import logging
import re
from datetime import datetime
from typing import Any

from .metrics import HONEYPOT_FLAGS_TOTAL

logger = logging.getLogger(__name__)

FOUNDATION_YEARS: dict[str, int] = {
    "sarvam ai": 2023,
    "krutrim": 2023,
    "rephrase.ai": 2019,
    "cred": 2018,
    "glance": 2019,
    "observe.ai": 2017,
    "aganitha": 2017,
    "saarthi.ai": 2017,
    "niramai": 2016,
    "wysa": 2015,
    "swiggy": 2014,
    "razorpay": 2014,
    "unacademy": 2015,
    "pharmeasy": 2015,
    "upgrad": 2015,
    "phonepe": 2015,
    "meesho": 2015,
    "nykaa": 2012,
    "byju's": 2011,
    "ola": 2010,
    "paytm": 2010,
    "freshworks": 2010,
    "zomato": 2008,
    "dream11": 2008,
    "policybazaar": 2008,
    "inmobi": 2007,
}

# Precompiled word-boundary patterns prevent substring false positives such as
# "ola" matching "Motorola Solutions" or "cred" matching "Credit Suisse"/"accredited".
_FOUNDATION_PATTERNS: list[tuple[str, int, re.Pattern[str]]] = [
    (
        comp_key,
        f_year,
        re.compile(rf"(?<!\w){re.escape(comp_key)}(?!\w)", re.IGNORECASE),
    )
    for comp_key, f_year in FOUNDATION_YEARS.items()
]

_DEVOPS_INFRA_PATTERN = re.compile(
    r"(?<!\w)(?:terraform|kubernetes|aws|ci/cd|docker|infrastructure|ansible)(?!\w)",
    re.IGNORECASE,
)
_REACT_PATTERN = re.compile(r"(?<!\w)react(?!\w)", re.IGNORECASE)
_DEVOPS_PATTERN = re.compile(r"(?<!\w)devops(?!\w)", re.IGNORECASE)
_MOBILE_PATTERN = re.compile(r"(?<!\w)mobile(?!\w)", re.IGNORECASE)
_QA_PATTERN = re.compile(r"(?<!\w)qa(?!\w)", re.IGNORECASE)


def match_company_foundation(company_name: str) -> tuple[str, int] | None:
    """Return (company_key, foundation_year) if `company_name` matches a known startup."""
    if not company_name:
        return None
    comp_lower = company_name.strip().lower()
    if comp_lower in FOUNDATION_YEARS:
        return comp_lower, FOUNDATION_YEARS[comp_lower]
    for comp_key, f_year, pattern in _FOUNDATION_PATTERNS:
        if comp_key in comp_lower and pattern.search(comp_lower):
            return comp_key, f_year
    return None


def _detect_honeypot(cand: dict[str, Any]) -> tuple[bool, str]:
    """Internal helper to detect inconsistent or fabricated candidate profiles."""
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
    if zero_dur_expert >= 3:
        return True, f"Zero duration expert/advanced skills: {zero_dur_expert}"

    # 2. Skill duration exceeds total experience
    for s in skills:
        dur = s.get("duration_months", 0) or 0
        if dur > (yoe * 12 + 24) and yoe > 0:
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
                if abs(dur - calc_months) > 12:
                    return (
                        True,
                        f"Job duration mismatch: {start} to {end} is {calc_months}m, but duration is {dur}",
                    )
            except (ValueError, TypeError) as exc:
                logger.warning("Invalid job date format (%r - %r): %s", start, end, exc)

    # 4. Total YOE discrepancy
    total_history_months = sum((j.get("duration_months", 0) or 0) for j in history)
    total_history_years = total_history_months / 12.0
    if abs(yoe - total_history_years) > 3.0:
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
        match = match_company_foundation(company)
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


def is_honeypot(cand: dict[str, Any]) -> tuple[bool, str]:
    """Detect inconsistent or fabricated candidate profiles and increment Prometheus counter."""
    flagged, reason = _detect_honeypot(cand)
    if flagged:
        HONEYPOT_FLAGS_TOTAL.labels(source="detector").inc()
    return flagged, reason
