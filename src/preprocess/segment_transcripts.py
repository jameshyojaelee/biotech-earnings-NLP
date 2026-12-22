"""Speaker-turn segmentation and analyst vs. management role attribution.

Parses single-line and multi-line earnings call transcripts into ordered
speaker turns, accurately distinguishing prepared remarks, analyst questions,
management answers, and operator moderation turns.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, List, Optional, Set, Tuple

import pandas as pd

from .speaker_roles import classify_speaker_role
from .transcript_splitter import (
    _BROKERAGE_RE,
    find_qa_start,
    normalize_transcript,
    split_prepared_and_qa,
    strip_transcript_header,
)

# Speaker turn delimiters in S&P 500 transcript corpora:
#   "Operator : ..."
#   "A - Anat Ashkenazi : ..." / "Q - Geoff Meacham : ..."
#   "Tycho Peterson - JPMorgan : ..."
#   "Dave Ricks : ..."
SPEAKER_COLON_RE = re.compile(
    r"(?:(?<=^)|(?<=[\.\?\!\]\n]))\s*"
    r"(?P<qa_prefix>[QA]\s*[\-–—]\s*)?"
    r"(?P<label>(?:Operator|Analyst|Analysts|Unidentified\s+(?:Analyst|Participant|Company\s+Representative)|"
    r"[A-Z][A-Za-z\.\'\-]+(?:\s+[A-Z][A-Za-z\.\'\-\&]+){1,4}"
    r"(?:\s*[\-–—]\s*[A-Za-z0-9\.,&/\'\-\(\) ]{2,70})?))"
    r"\s*:\s*"
)

# Operator intro cue extracting the next analyst's name, e.g.:
# "Our first question comes from Ralph Giacobbe with Citi."
OPERATOR_CALLER_RE = re.compile(
    r"(?:question\s+(?:comes|is)\s+from|go\s+(?:first\s+|next\s+)?(?:to\s+)?(?:the\s+line\s+of\s+)?|line\s+of\s+|from\s+)"
    r"(?P<name>[A-Z][A-Za-z\.\'\-]+(?:\s+[A-Z][A-Za-z\.\'\-]+){1,2})"
    r"(?:\s+(?:with|from|of|at)\s+(?P<firm>[A-Z][A-Za-z0-9\.\'\-& ]{1,40}))?",
    re.IGNORECASE,
)

TIMESTAMP_REGEX = re.compile(r"^\s*\[?(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]?\s*")

HEADER_EXEC_REGEX = re.compile(
    r"executives?\s*:\s*(?P<body>.+?)(?=(analysts?\s*:|operator\s*:|q\s*&\s*a|question[- ]and[- ]answer|$))",
    flags=re.IGNORECASE | re.DOTALL,
)
HEADER_ANALYST_REGEX = re.compile(
    r"analysts\s*:\s*(?P<body>.+?)(?=(operator\s*:|q\s*&\s*a|question[- ]and[- ]answer|$))",
    flags=re.IGNORECASE | re.DOTALL,
)
NAME_TITLE_REGEX = re.compile(
    r"(?P<name>[A-Z][A-Za-z\.\'\- ]+?)\s*-\s*(?P<title>[^:]+?)(?=(?:[A-Z][A-Za-z\.\'\- ]+?\s*-\s*|$))"
)

IGNORE_LABELS = {
    "executives",
    "executive",
    "analysts",
    "q&a",
    "question-and-answer",
    "note",
    "example",
    "first",
    "second",
    "third",
    "summary",
    "update",
    "highlights",
}
KNOWN_SHORT_LABELS = {"CEO", "CFO", "COO", "CIO", "CTO", "CMO", "CSO", "IR"}

_MGMT_TITLE_RE = re.compile(
    r"\b(?:CEO|CFO|COO|CMO|CSO|CTO|President|Chairman|Chief|Vice\s+President|VP|SVP|EVP"
    r"|Director|Investor\s+Relations|Head\s+of|Officer|General\s+Counsel|Treasurer|Controller)\b",
    re.IGNORECASE,
)


@dataclass
class Segment:
    segment_index: int
    speaker_name: str
    speaker_role: str
    section: str
    text: str
    start_char: int
    end_char: int
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    start_time_seconds: Optional[float] = None
    end_time_seconds: Optional[float] = None
    segment_source: str = "heuristic"


def _parse_time_to_seconds(time_str: Optional[str]) -> Optional[float]:
    if not time_str:
        return None
    parts = time_str.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return float(nums[0] * 60 + nums[1])
    if len(nums) == 3:
        return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


def _extract_timestamp(text: str) -> Tuple[Optional[str], Optional[float], str]:
    match = TIMESTAMP_REGEX.match(text)
    if not match:
        return None, None, text
    ts = match.group("ts")
    remainder = text[match.end() :].strip()
    return ts, _parse_time_to_seconds(ts), remainder


def _extract_header_people(text: str, pattern: re.Pattern) -> Tuple[str, List[str]]:
    match = pattern.search(text[:5000])
    if not match:
        return "", []
    body = match.group("body").strip()
    names = [m.group("name").strip() for m in NAME_TITLE_REGEX.finditer(body)]
    if not names:
        names = [item.strip() for item in re.split(r"[;\|]", body) if item.strip()]
    # Filter overly long fragments
    names = [n for n in names if 3 <= len(n) <= 45]
    return body, names


def extract_transcript_metadata(text: str) -> dict:
    """Extract executive/analyst rosters from a transcript header when present."""
    normalized = normalize_transcript(text)
    exec_raw, exec_names = _extract_header_people(normalized, HEADER_EXEC_REGEX)
    analyst_raw, analyst_names = _extract_header_people(normalized, HEADER_ANALYST_REGEX)
    return {
        "executive_list_raw": exec_raw,
        "analyst_list_raw": analyst_raw,
        "executive_names": exec_names,
        "analyst_names": analyst_names,
        "executive_count": len(exec_names),
        "analyst_count": len(analyst_names),
    }


def _clean_speaker_name(raw_label: str) -> str:
    """Strip affiliation suffix and return canonical speaker name."""
    name = raw_label.split(" - ")[0].strip()
    # Strip trailing leftover words before actual speaker name if needed
    return name


def _is_valid_speaker_label(label: str) -> bool:
    cleaned = label.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if lower in IGNORE_LABELS:
        return False
    if lower in {"operator", "analyst", "analysts"}:
        return True
    if cleaned.upper() in KNOWN_SHORT_LABELS:
        return True
    if len(cleaned) > 90:
        return False
    # Reject labels that look like prose clauses (contain common lowercase stop words before dash)
    base = cleaned.split(" - ")[0].strip()
    words = base.split()
    if len(words) > 5 or len(words) == 0:
        return False
    if any(w.lower() in {"the", "and", "for", "with", "that", "this", "from", "have", "will", "would"} for w in words):
        return False
    return True


def _infer_turn_role(
    raw_label: str,
    qa_prefix: str,
    section: str,
    exec_set: Set[str],
    analyst_set: Set[str],
    prep_speakers: Set[str],
    expected_analyst: Optional[str],
) -> str:
    lower = raw_label.lower().strip()
    if lower == "operator":
        return "operator"
    if qa_prefix:
        p = qa_prefix.strip().upper()
        if p.startswith("Q"):
            return "analyst"
        if p.startswith("A"):
            return "management"

    base_name = _clean_speaker_name(raw_label).lower()
    if "unidentified analyst" in lower or "unidentified participant" in lower:
        return "analyst"
    if "unidentified company" in lower:
        return "management"
    if _BROKERAGE_RE.search(raw_label):
        return "analyst"
    if _MGMT_TITLE_RE.search(raw_label):
        return "management"
    if base_name in exec_set or base_name in prep_speakers:
        return "management"
    if base_name in analyst_set:
        return "analyst"

    # Match against operator-announced analyst name
    if expected_analyst and section == "qa":
        exp_parts = [p for p in expected_analyst.lower().split() if len(p) >= 3]
        if exp_parts and any(p in base_name for p in exp_parts):
            return "analyst"

    # Fall back to standard role classifier
    base_role = classify_speaker_role(raw_label, exec_set, analyst_set)
    if base_role != "other":
        return base_role
    # In prepared remarks, non-operator speakers are management
    return "management" if section == "prepared" else "other"


def segment_transcript_text(
    text: str,
    executive_names: Iterable[str] | None = None,
    analyst_names: Iterable[str] | None = None,
) -> List[Segment]:
    """Split a transcript into ordered speaker turns with accurate section & role labels."""
    normalized = normalize_transcript(text)
    if not normalized:
        return []

    meta = extract_transcript_metadata(normalized)
    exec_list = list(executive_names) if executive_names is not None else meta["executive_names"]
    analyst_list = list(analyst_names) if analyst_names is not None else meta["analyst_names"]
    exec_set = {n.lower().strip() for n in exec_list if n}
    analyst_set = {n.lower().strip() for n in analyst_list if n}

    body = strip_transcript_header(normalized)
    qa_start = find_qa_start(body, normalized=True, analyst_names=analyst_list)

    # Also support short-form synthetic labels like "CEO:" or "CFO:"
    matches = [
        m
        for m in SPEAKER_COLON_RE.finditer(body)
        if _is_valid_speaker_label(m.group("label"))
    ]
    if not matches:
        # Check short-label regex (e.g., "CEO:", "Analyst:")
        short_re = re.compile(
            r"(?:(?<=^)|(?<=[\.\?\!\n]))\s*(?P<label>Operator|Analyst|CEO|CFO|COO|CMO|CSO|IR)\s*:\s*"
        )
        matches = list(short_re.finditer(body))

    if not matches:
        prepared, qa = split_prepared_and_qa(body, strip_header=False)
        segments: List[Segment] = []
        if prepared:
            segments.append(
                Segment(
                    segment_index=0,
                    speaker_name="Management",
                    speaker_role="management",
                    section="prepared",
                    text=prepared,
                    start_char=0,
                    end_char=len(prepared),
                    segment_source="fallback",
                )
            )
        if qa:
            segments.append(
                Segment(
                    segment_index=len(segments),
                    speaker_name="Q&A",
                    speaker_role="other",
                    section="qa",
                    text=qa,
                    start_char=len(prepared),
                    end_char=len(prepared) + len(qa),
                    segment_source="fallback",
                )
            )
        return segments

    segments: List[Segment] = []
    prep_speakers: Set[str] = set()
    expected_analyst: Optional[str] = None
    in_qa = False

    for idx, match in enumerate(matches):
        raw_label = match.group("label").strip()
        qa_prefix = (match.groupdict().get("qa_prefix") or "").strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        seg_text = body[start:end].strip()
        if not seg_text:
            continue

        start_time, start_seconds, cleaned_text = _extract_timestamp(seg_text)
        if qa_start != -1 and match.end() >= qa_start:
            in_qa = True
        section = "qa" if in_qa else "prepared"

        role = _infer_turn_role(
            raw_label=raw_label,
            qa_prefix=qa_prefix,
            section=section,
            exec_set=exec_set,
            analyst_set=analyst_set,
            prep_speakers=prep_speakers,
            expected_analyst=expected_analyst,
        )

        # Learn speaker identities dynamically
        base_name = _clean_speaker_name(raw_label)
        if section == "prepared" and role == "management":
            prep_speakers.add(base_name.lower())
        elif section == "qa" and role == "analyst":
            analyst_set.add(base_name.lower())
            expected_analyst = None
        elif role == "operator" and section == "qa":
            caller_m = OPERATOR_CALLER_RE.search(cleaned_text)
            if caller_m:
                expected_analyst = caller_m.group("name").strip()
                analyst_set.add(expected_analyst.lower())

        # If speaker in Q&A wasn't resolved yet, infer from conversational alternation
        if section == "qa" and role == "other":
            if segments and segments[-1].section == "qa":
                prev_role = segments[-1].speaker_role
                if prev_role == "operator":
                    role = "analyst"
                    analyst_set.add(base_name.lower())
                elif prev_role == "analyst":
                    role = "management"
                    exec_set.add(base_name.lower())
                elif prev_role == "management":
                    # Check if text contains a question mark -> likely analyst follow-up
                    role = "analyst" if "?" in cleaned_text else "management"

        segments.append(
            Segment(
                segment_index=len(segments),
                speaker_name=base_name,
                speaker_role=role,
                section=section,
                text=cleaned_text,
                start_char=start,
                end_char=end,
                start_time=start_time,
                start_time_seconds=start_seconds,
                segment_source="heuristic",
            )
        )

    return segments


def aggregate_role_texts(segments: List[Segment]) -> dict:
    """Build clean prepared, full Q&A, analyst-question, and mgmt-answer strings."""
    prep_parts = [s.text for s in segments if s.section == "prepared" and s.speaker_role != "operator"]
    qa_parts = [s.text for s in segments if s.section == "qa" and s.speaker_role != "operator"]
    analyst_parts = [s.text for s in segments if s.section == "qa" and s.speaker_role == "analyst"]
    mgmt_qa_parts = [s.text for s in segments if s.section == "qa" and s.speaker_role == "management"]

    qa_analysts = {s.speaker_name for s in segments if s.section == "qa" and s.speaker_role == "analyst"}
    qa_turns = [s for s in segments if s.section == "qa" and s.speaker_role != "operator"]

    return {
        "prepared_text": " ".join(prep_parts).strip(),
        "qa_text": " ".join(qa_parts).strip(),
        "qa_analyst_text": " ".join(analyst_parts).strip(),
        "qa_mgmt_text": " ".join(mgmt_qa_parts).strip(),
        "n_segments": len(segments),
        "n_qa_turns": len(qa_turns),
        "n_analyst_turns": len(analyst_parts),
        "n_mgmt_qa_turns": len(mgmt_qa_parts),
        "n_unique_analysts": len(qa_analysts),
    }


def segments_from_structured(
    segments: Iterable[object],
    executive_names: Iterable[str] | None = None,
    analyst_names: Iterable[str] | None = None,
) -> List[Segment]:
    """Normalize structured segments into the common Segment schema."""
    df = pd.DataFrame(segments)
    if df.empty:
        return []

    for candidate in ["text", "content", "segment_text", "body"]:
        if candidate in df.columns and "text" not in df.columns:
            df["text"] = df[candidate]
            break
    if "speaker_role" not in df.columns:
        for candidate in ["speaker", "speaker_name", "role", "speaker_title"]:
            if candidate in df.columns:
                df["speaker_role"] = df[candidate]
                break
    if "speaker_name" not in df.columns:
        for candidate in ["speaker_name", "speaker", "speaker_role"]:
            if candidate in df.columns:
                df["speaker_name"] = df[candidate]
                break

    qa_started = False
    output: List[Segment] = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        role = str(row.get("speaker_role", ""))
        speaker_role = classify_speaker_role(role, executive_names, analyst_names)
        if speaker_role == "analyst":
            qa_started = True
        if speaker_role == "operator" and output:
            qa_started = True
        section = "qa" if qa_started else "prepared"

        start_time = None
        end_time = None
        for candidate in ["timestamp", "start_time", "start", "begin"]:
            value = row.get(candidate)
            if value:
                start_time = str(value)
                break
        for candidate in ["end_time", "end", "finish"]:
            value = row.get(candidate)
            if value:
                end_time = str(value)
                break

        output.append(
            Segment(
                segment_index=len(output),
                speaker_name=str(row.get("speaker_name", role)),
                speaker_role=speaker_role,
                section=section,
                text=text,
                start_char=0,
                end_char=0,
                start_time=start_time,
                end_time=end_time,
                start_time_seconds=_parse_time_to_seconds(start_time),
                end_time_seconds=_parse_time_to_seconds(end_time),
                segment_source="structured",
            )
        )
    return output


def segments_to_frame(segments: Iterable[Segment]) -> pd.DataFrame:
    return pd.DataFrame([segment.__dict__ for segment in segments])
