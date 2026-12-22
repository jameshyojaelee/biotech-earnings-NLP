"""High-precision transcript splitter for prepared remarks vs. Q&A.

Fixes the classic failure mode where opening operator boilerplate ("Later, we
will conduct a question-and-answer session...") triggers a premature split at
character ~180 of the transcript. Uses a multi-stage boundary cascade that
verifies position in the call, operator Q&A initiation cues, analyst header
matching, and executive handoff phrasing.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

import pandas as pd

# Opening boilerplate phrases that mention Q&A in advance and must NOT trigger a split.
_OPENING_BOILERPLATE_RE = re.compile(
    r"(?:later[,\s]+we\s+will\s+conduct|will\s+conduct\s+a\s+question[- ]and[- ]answer"
    r"|listen[- ]only\s+mode|following\s+(?:the|our)\s+prepared\s+remarks"
    r"|after\s+(?:our|the|management'?s)?\s*prepared\s+remarks"
    r"|joining\s+us\s+for\s+(?:the\s+)?q\s*&\s*a)",
    re.IGNORECASE,
)

# Operator turns that actually open the Q&A floor.
_OPERATOR_TURN_RE = re.compile(r"\bOperator\s*:", re.IGNORECASE)
_OPERATOR_QA_CUE_RE = re.compile(
    r"(?:first\s+question|our\s+first\s+(?:caller|question)|take\s+our\s+first"
    r"|we'?ll\s+(?:go|take|start)\s+(?:our\s+)?first|go\s+first\s+(?:this|today|to)"
    r"|open\s+the\s+(?:floor|line|lines|call)\s+(?:up\s+)?(?:for|to)\s+(?:your\s+)?questions"
    r"|begin\s+(?:the\s+)?(?:q\s*&\s*a|question[- ]and[- ]answer)"
    r"|question[- ]and[- ]answer\s+session"
    r"|next\s+question\s+comes\s+from"
    r"|question\s+(?:comes|is)\s+from\s+(?:the\s+line\s+of\s+)?[A-Z]"
    r"|go\s+to\s+the\s+line\s+of\s+[A-Z]"
    r"|\[operator\s+instructions\]\s*(?:our|your|we|the|first|ladies|thank))",
    re.IGNORECASE,
)

# Executive closing remarks handing off to Q&A.
_EXEC_HANDOFF_RE = re.compile(
    r"(?:(?:now\s+)?open\s+(?:up\s+)?the\s+(?:call|line|lines|floor)\s+(?:up\s+)?(?:for|to)\s+(?:your\s+)?questions"
    r"|ready\s+(?:to\s+take|for)\s+(?:your\s+)?questions"
    r"|concludes\s+(?:my|our)\s+prepared\s+remarks"
    r"|turn\s+(?:the\s+call|it)\s+(?:back\s+)?(?:over\s+)?to\s+(?:the\s+)?operator\s+(?:for|to\s+begin|to\s+open)\s+(?:the\s+)?(?:q\s*&\s*a|question)"
    r"|operator[,\s]+(?:we\s+are\s+ready|please\s+open|you\s+may\s+open|we\s+can\s+now\s+open)"
    r"|instructions\s+for\s+(?:the\s+)?q\s*&\s*a\s*\?)",
    re.IGNORECASE,
)

# Explicit section headers (common in formatted transcripts and synthetic tests).
_EXPLICIT_QA_HEADER_RE = re.compile(
    r"(?:question[- ]and[- ]answer\s+session|question[- ]and[- ]answer\b|q\s*&\s*a\s+session|\bq\s*&\s*a\b)",
    re.IGNORECASE,
)

# Major sell-side brokerage / equity research firms for analyst speaker detection.
_BROKERAGE_RE = re.compile(
    r"\b(?:J\.?P\.?\s*Morgan|JPMorgan|Goldman\s+Sachs|Morgan\s+Stanley|Bank\s+of\s+America"
    r"|BofA|Merrill\s+Lynch|Citi(?:group)?|UBS|Jefferies|Cowen|Leerink|SVB|Piper\s+(?:Jaffray|Sandler)"
    r"|Evercore|ISI|Bernstein|Wells\s+Fargo|Barclays|Wolfe\s+Research|Truist|SunTrust|BMO"
    r"|Oppenheimer|Stifel|Guggenheim|RBC|Mizuho|Cantor|Deutsche\s+Bank|Credit\s+Suisse"
    r"|Robert\s+W\.?\s*Baird|Baird|Raymond\s+James|William\s+Blair|Needham|Canaccord"
    r"|TD\s+Securities|BTIG|Stephens|KeyBanc|Scotiabank|HSBC|Nomura|Macquarie|Ladenburg"
    r"|Wainwright|Avondale|Janney|Wedbush|Argus|Morningstar|Loop\s+Capital|Chardan|Mizuho)\b",
    re.IGNORECASE,
)

_HEADER_BLOCK_RE = re.compile(
    r"^\s*\ufeff?\s*(?:Executives?\s*:.+?)?(?:Analysts?\s*:.+?)?(?=(?:Operator\s*:|[A-Z][A-Za-z\.\'\-]+(?:\s+[A-Z][A-Za-z\.\'\-]+){1,3}\s*(?:-\s*[^:]{2,60})?\s*:))",
    re.IGNORECASE | re.DOTALL,
)


def normalize_transcript(text: str) -> str:
    """Clean whitespace and BOM characters while keeping speaker punctuation."""
    if text is None:
        return ""
    cleaned = str(text).lstrip("\ufeff").replace("\r", "\n")
    cleaned = re.sub(r"\n{2,}", "\n\n", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def strip_transcript_header(text: str) -> str:
    """Remove leading Executives:/Analysts: roster blocks before body text."""
    if not text:
        return ""
    # Only strip if an Executives: or Analysts: roster appears near the very start.
    head = text[:200]
    if not re.search(r"\b(?:Executives?|Analysts?)\s*:", head, re.IGNORECASE):
        return text
    # Find the first Operator: turn after the header block (typically within first 4000 chars)
    op = _OPERATOR_TURN_RE.search(text, 0, min(len(text), 6000))
    if op:
        return text[op.start() :].strip()
    # Fallback: look for first speaker label after Analysts: block
    analysts = re.search(r"\bAnalysts?\s*:", text[:4000], re.IGNORECASE)
    if analysts:
        # Advance past analyst names to first long sentence turn
        m = re.search(
            r"([A-Z][A-Za-z\.\'\-]+(?:\s+[A-Z][A-Za-z\.\'\-]+){1,3}(?:\s*-\s*[^:]{2,80})?)\s*:\s*(?:Good|Thank|Welcome|Hello|Ladies|Hi|First|Slide|Before)",
            text[analysts.end() : min(len(text), 6500)],
        )
        if m:
            return text[analysts.end() + m.start() :].strip()
    return text


def _is_opening_boilerplate(text: str, pos: int) -> bool:
    window = text[max(0, pos - 90) : min(len(text), pos + 220)]
    return bool(_OPENING_BOILERPLATE_RE.search(window))


def find_qa_start(
    text: str,
    normalized: bool = False,
    analyst_names: Optional[Iterable[str]] = None,
) -> int:
    """Return the character index where Q&A starts, or -1 if no Q&A detected."""
    cleaned = text if normalized else normalize_transcript(text)
    n = len(cleaned)
    if n == 0:
        return -1

    # Short transcripts (e.g., unit tests < 1500 chars) use direct non-boilerplate search.
    is_short = n < 1500
    min_pos = 0 if is_short else max(1200, int(n * 0.06))
    max_pos = n if is_short else int(n * 0.92)

    # 1. Preferred: Operator turn after prepared remarks introducing Q&A / first question
    for op_match in _OPERATOR_TURN_RE.finditer(cleaned, min_pos, max_pos):
        pos = op_match.start()
        turn_preview = cleaned[pos : min(n, pos + 450)]
        # Cut preview at next speaker colon if one appears within 450 chars
        next_colon = re.search(r"\.\s+[A-Z][A-Za-z\.\'\- ]{2,55}\s*:", turn_preview[15:])
        if next_colon:
            turn_preview = turn_preview[: 15 + next_colon.start() + 1]
        if _OPENING_BOILERPLATE_RE.search(turn_preview):
            continue
        if _OPERATOR_QA_CUE_RE.search(turn_preview):
            return pos

    # 2. Explicit Q&A header (not inside opening boilerplate)
    for m in _EXPLICIT_QA_HEADER_RE.finditer(cleaned, min_pos, max_pos):
        if not _is_opening_boilerplate(cleaned, m.start()):
            return m.start()

    # 3. Executive handoff phrase ("That concludes our prepared remarks...", "open the line for questions")
    for m in _EXEC_HANDOFF_RE.finditer(cleaned, min_pos, max_pos):
        if _is_opening_boilerplate(cleaned, m.start()):
            continue
        # Snap forward to the immediately following Operator: or speaker turn if within 400 chars
        after = cleaned[m.end() : min(n, m.end() + 400)]
        op_after = _OPERATOR_TURN_RE.search(after)
        if op_after:
            return m.end() + op_after.start()
        return m.end()

    # 4. First speaker turn with a known sell-side analyst name or brokerage affiliation
    if analyst_names:
        escaped = [re.escape(name.strip()) for name in analyst_names if len(name.strip()) >= 5]
        if escaped:
            name_pat = re.compile(r"\b(?:" + "|".join(escaped[:40]) + r")\b[^:.]{0,60}:", re.IGNORECASE)
            m = name_pat.search(cleaned, min_pos, max_pos)
            if m:
                return m.start()

    brok_speaker = re.compile(
        r"[A-Z][A-Za-z\.\'\-]+(?:\s+[A-Z][A-Za-z\.\'\-]+){1,3}\s*-\s*[^:]{0,60}"
        + _BROKERAGE_RE.pattern
        + r"[^:]{0,30}:",
        re.IGNORECASE,
    )
    m = brok_speaker.search(cleaned, min_pos, max_pos)
    if m:
        return m.start()

    # 5. Short-text / legacy fallback for synthetic snippets
    if is_short:
        fallback = re.search(r"(?:operator\s*:|analyst\s+q\s*:|analyst\s*:)", cleaned, flags=re.IGNORECASE)
        if fallback:
            return fallback.start()
    else:
        # Late-call fallback: first Operator: turn between 12% and 78% of the transcript
        for op_match in _OPERATOR_TURN_RE.finditer(cleaned, int(n * 0.12), int(n * 0.78)):
            preview = cleaned[op_match.start() : min(n, op_match.start() + 300)].lower()
            if "turn the call over to" in preview and "question" not in preview:
                continue
            if "conclude" in preview and "conference" in preview:
                continue
            return op_match.start()

    return -1


def split_prepared_and_qa(text: str, strip_header: bool = True) -> Tuple[str, str]:
    """Return (prepared_remarks, qa_text) cleanly separated."""
    normalized = normalize_transcript(text)
    if not normalized:
        return "", ""

    body = strip_transcript_header(normalized) if strip_header else normalized
    idx = find_qa_start(body, normalized=True)
    if idx == -1:
        return body, ""
    prepared = body[:idx].strip()
    qa = body[idx:].strip()
    return prepared, qa


def add_sections_to_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """Add prepared_text, qa_text, and split diagnostics to events DataFrame."""
    prepared_list: List[str] = []
    qa_list: List[str] = []
    qa_frac_list: List[float] = []

    for row in events_df.itertuples(index=False):
        transcript = getattr(row, "transcript", "") or ""
        prep_text, qa_text = split_prepared_and_qa(transcript)
        prepared_list.append(prep_text)
        qa_list.append(qa_text)
        total = len(prep_text) + len(qa_text)
        qa_frac_list.append(len(prep_text) / total if total > 0 else 0.0)

    out = events_df.copy()
    out["prepared_text"] = prepared_list
    out["qa_text"] = qa_list
    out["qa_start_frac"] = qa_frac_list
    return out
