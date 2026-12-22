"""Directional biotech catalyst and clinical/regulatory signal extraction.

Separates bullish catalysts (FDA approvals, breakthrough therapy, primary
endpoint met, guidance raises) from bearish risks (CRL, clinical hold,
adverse events/DLT, trial delays, guidance cuts) instead of lumping positive
regulatory wins into a generic risk bucket.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class SignalMatch:
    signal: str
    phrase: str
    start: int
    end: int
    snippet: str


# Legacy 4 broad buckets (maintained for backward compatibility & test stability)
SIGNAL_PATTERNS: Dict[str, List[str]] = {
    "trial_update": [
        r"\bphase\s+(?:i|ii|iii|iv|1|2|3|4)(?:[ab]?)\s*(?:/|and)?\s*(?:i|ii|iii|iv|1|2|3|4)?\b",
        r"\b(?:pivotal|registrational)\s+(?:trial|study)\b",
        r"\btop[- ]line\s+(?:data|results)\b",
        r"\b(?:data|results)\s+(?:readout|read-out)\b",
        r"\b(?:interim|final)\s+analysis\b",
        r"\benroll(?:ment)?\s+(?:complete|completed|finish(?:ed)?|fully)\b",
        r"\bfirst\s+patient\s+(?:dosed|enrolled|treated)\b",
        r"\b(?:initiated|initiation|start(?:ed)?|launch(?:ed)?)\s+(?:the\s+)?(?:trial|study|enrollment)\b",
        r"\b(?:dose[- ]escalation|expansion)\s+cohort\b",
    ],
    "guidance_change": [
        r"\b(?:raise|raised|raising|increase|increased|boost|boosted|lift|lifted)\s+(?:our\s+|full[- ]year\s+)?(?:guidance|outlook|forecast)\b",
        r"\b(?:lower|lowered|lowering|reduce|reduced|cut|cutting|decrease|decreased)\s+(?:our\s+|full[- ]year\s+)?(?:guidance|outlook|forecast)\b",
        r"\b(?:reaffirm|reaffirmed|reiterate|reiterated|maintain|maintained)\s+(?:our\s+|full[- ]year\s+)?(?:guidance|outlook|forecast)\b",
        r"\b(?:update|updated|narrow|narrowed|widen|widened|withdraw|withdrew|suspend|suspended)\s+(?:our\s+|full[- ]year\s+)?(?:guidance|outlook|forecast)\b",
    ],
    "safety_signal": [
        r"\b(?:serious\s+adverse\s+event|adverse\s+event|adverse\s+events)\b",
        r"\b(?:safety\s+signal|safety\s+concern|safety\s+issue|safety\s+event)\b",
        r"\b(?:dose[- ]limiting\s+toxicity|dlt)\b",
        r"\b(?:tolerability|toxicity|toxicities|hepatotoxicity|cardiotoxicity)\b",
        r"\b(?:treatment[- ]related|drug[- ]related)\s+(?:death|fatalit(?:y|ies))\b",
        r"\bpatient\s+death\b",
    ],
    "regulatory_mention": [
        r"\b(?:fda|ema|mhra|pmda|health\s+canada|chmp)\b",
        r"\b(?:bla|nda|snda|sbla|maa|ind)\b",
        r"\b(?:pdufa|crl|complete\s+response\s+letter)\b",
        r"\b(?:adcom|advisory\s+committee)\b",
        r"\b(?:approval|approved|accelerated\s+approval|priority\s+review|fast\s+track|breakthrough\s+therapy)\b",
        r"\b(?:regulatory\s+filing|submission|label(?:ing)?\s+expansion)\b",
        r"\b(?:clinical\s+hold)\b",
    ],
}

# Directional biotech catalysts (v2 core features)
DIRECTIONAL_PATTERNS: Dict[str, List[str]] = {
    "bullish_regulatory": [
        r"\b(?:fda|ema)\s+(?:approved|approval|cleared|clearance|granted)\b",
        r"\b(?:accelerated\s+approval|priority\s+review|fast\s+track|breakthrough\s+therapy|orphan\s+drug)\b",
        r"\b(?:label\s+expansion|positive\s+chmp|chmp\s+positive|accepted\s+(?:our\s+)?(?:bla|nda|sbla|snda))\b",
        r"\b(?:received\s+approval|granted\s+approval|broad\s+label)\b",
    ],
    "bearish_regulatory": [
        r"\b(?:complete\s+response\s+letter|\bcrl\b)\b",
        r"\b(?:partial\s+)?clinical\s+hold\b",
        r"\b(?:warning\s+letter|form\s+483|black\s+box\s+warning|boxed\s+warning)\b",
        r"\b(?:product\s+recall|voluntary\s+recall|refusal\s+to\s+file|regulatory\s+delay)\b",
        r"\b(?:pdufa\s+(?:extension|delay)|extended\s+(?:the\s+)?review\s+period)\b",
    ],
    "bullish_clinical": [
        r"\b(?:met\s+(?:its\s+|the\s+)?primary\s+endpoint|achieved\s+(?:its\s+|the\s+)?primary\s+endpoint)\b",
        r"\b(?:statistically\s+significant|clinically\s+meaningful|compelling\s+(?:efficacy|data|results))\b",
        r"\b(?:positive\s+(?:top[- ]line|phase\s+[123i]+|interim|pivotal)\s+(?:data|results|readout))\b",
        r"\b(?:durable\s+response|overall\s+survival\s+benefit|superior\s+efficacy|favorable\s+safety)\b",
        r"\b(?:ahead\s+of\s+schedule|accelerated\s+enrollment|strong\s+demand|robust\s+launch)\b",
    ],
    "bearish_clinical": [
        r"\b(?:did\s+not\s+meet|failed\s+to\s+meet|missed)\s+(?:its\s+|the\s+)?primary\s+endpoint\b",
        r"\b(?:safety\s+signal|safety\s+concern|serious\s+adverse\s+event|dose[- ]limiting\s+toxicity)\b",
        r"\b(?:trial\s+(?:delay|discontinu|terminat|halt|pause)|enrollment\s+(?:delay|pause|slowdown|challenge))\b",
        r"\b(?:discontinu(?:ed|ing)\s+(?:the\s+)?(?:program|trial|study|development))\b",
        r"\b(?:headwind|supply\s+constraint|pricing\s+pressure|patent\s+(?:cliff|expir)|biosimilar\s+erosion)\b",
    ],
    "guidance_raise": [
        r"\b(?:raise|raised|raising|increase|increased|boost|boosted|lift|lifted)\s+(?:our\s+|full[- ]year\s+|20\d\d\s+)?(?:guidance|outlook|forecast|revenue\s+guidance|eps\s+guidance)\b",
        r"\b(?:above\s+(?:our\s+)?(?:prior\s+)?guidance|exceeded\s+(?:our\s+)?(?:guidance|expectations))\b",
    ],
    "guidance_cut": [
        r"\b(?:lower|lowered|lowering|reduce|reduced|cut|cutting|trim|trimmed|withdraw|withdrew|suspend|suspended)\s+(?:our\s+|full[- ]year\s+|20\d\d\s+)?(?:guidance|outlook|forecast|revenue\s+guidance|eps\s+guidance)\b",
        r"\b(?:below\s+(?:our\s+)?(?:prior\s+)?guidance|revised\s+downward)\b",
    ],
}


def _compile_dict(pattern_dict: Dict[str, List[str]]) -> Dict[str, List[re.Pattern]]:
    return {
        key: [re.compile(pat, flags=re.IGNORECASE) for pat in patterns]
        for key, patterns in pattern_dict.items()
    }


_COMPILED_LEGACY = _compile_dict(SIGNAL_PATTERNS)
_COMPILED_DIRECTIONAL = _compile_dict(DIRECTIONAL_PATTERNS)


def _build_snippet(text: str, start: int, end: int, window: int = 90) -> str:
    left = max(start - window, 0)
    right = min(end + window, len(text))
    snippet = text[left:right].strip()
    return snippet.replace("\n", " ")


def find_signal_matches(
    text: str,
    compiled: Optional[Dict[str, List[re.Pattern]]] = None,
) -> List[SignalMatch]:
    if not text:
        return []
    patterns_map = compiled if compiled is not None else _COMPILED_LEGACY
    matches: List[SignalMatch] = []
    for signal, patterns in patterns_map.items():
        for pattern in patterns:
            for match in pattern.finditer(text):
                matches.append(
                    SignalMatch(
                        signal=signal,
                        phrase=match.group(0),
                        start=match.start(),
                        end=match.end(),
                        snippet=_build_snippet(text, match.start(), match.end()),
                    )
                )
    return matches


def detect_turn_catalysts(text: str) -> List[str]:
    """Return short catalyst tags firing inside a single speaker turn (for waveform UI)."""
    if not text:
        return []
    tags: List[str] = []
    for key, patterns in _COMPILED_DIRECTIONAL.items():
        if any(p.search(text) for p in patterns):
            tags.append(key)
    return tags


def extract_signal_features(text: str) -> dict:
    """Extract legacy 4 signals plus directional bullish/bearish biotech catalysts."""
    text = text or ""
    word_count = max(len(text.split()), 1)

    features: Dict[str, object] = {}

    # 1. Legacy 4 signal groups
    legacy_matches = find_signal_matches(text, compiled=_COMPILED_LEGACY)
    by_legacy: Dict[str, List[SignalMatch]] = {s: [] for s in SIGNAL_PATTERNS}
    for m in legacy_matches:
        by_legacy[m.signal].append(m)

    for signal, sm in by_legacy.items():
        phrases = list(dict.fromkeys(m.phrase for m in sm))
        snippets = list(dict.fromkeys(m.snippet for m in sm))[:3]
        features[f"{signal}_count"] = len(sm)
        features[f"{signal}_flag"] = bool(sm)
        features[f"{signal}_phrases"] = json.dumps(phrases[:8])
        features[f"{signal}_snippets"] = json.dumps(snippets)

    features["signal_total_count"] = sum(int(features[f"{s}_count"]) for s in SIGNAL_PATTERNS)
    features["signal_types_present"] = json.dumps(
        [s for s in SIGNAL_PATTERNS if features.get(f"{s}_flag")]
    )

    # 2. Directional v2 catalyst groups
    dir_matches = find_signal_matches(text, compiled=_COMPILED_DIRECTIONAL)
    by_dir: Dict[str, List[SignalMatch]] = {s: [] for s in DIRECTIONAL_PATTERNS}
    for m in dir_matches:
        by_dir[m.signal].append(m)

    for signal, sm in by_dir.items():
        features[f"{signal}_count"] = len(sm)
        features[f"{signal}_flag"] = bool(sm)

    bullish_total = (
        int(features["bullish_regulatory_count"])
        + int(features["bullish_clinical_count"])
        + int(features["guidance_raise_count"])
    )
    bearish_total = (
        int(features["bearish_regulatory_count"])
        + int(features["bearish_clinical_count"])
        + int(features["guidance_cut_count"])
    )
    features["bullish_catalyst_count"] = bullish_total
    features["bearish_catalyst_count"] = bearish_total
    features["bullish_catalyst_rate"] = 1000.0 * bullish_total / word_count
    features["bearish_catalyst_rate"] = 1000.0 * bearish_total / word_count
    features["net_catalyst_rate"] = 1000.0 * (bullish_total - bearish_total) / word_count
    features["net_guidance_signal"] = int(features["guidance_raise_count"]) - int(features["guidance_cut_count"])

    return features


def add_signal_features(df: pd.DataFrame, text_column: str = "qa_text") -> pd.DataFrame:
    """Add legacy and directional catalyst features to the events DataFrame."""
    rows = []
    for row in df.itertuples(index=False):
        qa_txt = getattr(row, text_column, "") or ""
        prep_txt = getattr(row, "prepared_text", "") or ""
        # Scan full call for directional catalysts while preserving Q&A-specific counts
        qa_feats = extract_signal_features(qa_txt)
        full_feats = extract_signal_features(f"{prep_txt} {qa_txt}".strip())
        qa_feats["full_bullish_catalyst_count"] = full_feats["bullish_catalyst_count"]
        qa_feats["full_bearish_catalyst_count"] = full_feats["bearish_catalyst_count"]
        qa_feats["full_net_catalyst_rate"] = full_feats["net_catalyst_rate"]
        qa_feats["full_net_guidance_signal"] = full_feats["net_guidance_signal"]
        rows.append(qa_feats)

    feature_frame = pd.DataFrame(rows, index=df.index)
    overlap = [c for c in feature_frame.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df.copy()
    return pd.concat([base, feature_frame], axis=1)
