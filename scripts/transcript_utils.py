import re
from collections import deque
from pathlib import Path
from typing import Iterable, NamedTuple


TIMESTAMP_PREFIX_RE = re.compile(r"^\s*-\s*\d{2}:\d{2}:\d{2}\s*")
TIMESTAMP_CAPTURE_RE = re.compile(r"^\s*-\s*(\d{2}):(\d{2}):(\d{2})\s*(.*)$")
HEADING_RE = re.compile(r"^#+\s.*$")
SESSION_HEADING_RE = re.compile(r"^##\s+Session\b")
SPACE_RE = re.compile(r"\s+")
NOISE_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)
SENTENCE_END_RE = re.compile(r"[。！？!?]$")
CLAUSE_END_RE = re.compile(r"[，,；;：:]$")

SHORT_NOISE = {
    "",
    "。",
    "？",
    "?",
    "!",
    "！",
    ".",
    ",",
    "，",
    "、",
    "1",
    "一",
    "嗯",
    "啊",
    "呃",
    "哦",
}


class TranscriptEntry(NamedTuple):
    second_of_day: int | None
    text: str


def strip_transcript_markers(line: str) -> str:
    """Remove local markdown session headings and timestamp bullets."""
    if HEADING_RE.match(line.strip()):
        return ""
    return TIMESTAMP_PREFIX_RE.sub("", line).strip()


def parse_transcript_entry(line: str) -> TranscriptEntry:
    stripped = line.strip()
    if HEADING_RE.match(stripped):
        return TranscriptEntry(None, "")
    match = TIMESTAMP_CAPTURE_RE.match(stripped)
    if match:
        hour, minute, second, text = match.groups()
        second_of_day = int(hour) * 3600 + int(minute) * 60 + int(second)
        return TranscriptEntry(second_of_day, text.strip())
    return TranscriptEntry(None, stripped)


def normalize_for_dedupe(text: str) -> str:
    """Normalize text for duplicate checks without changing displayed text."""
    text = strip_transcript_markers(text)
    text = SPACE_RE.sub("", text)
    return text.strip().lower()


def is_noise_text(text: str) -> bool:
    normalized = normalize_for_dedupe(text)
    if normalized in SHORT_NOISE:
        return True
    if len(normalized) <= 1:
        return True
    return bool(NOISE_RE.fullmatch(normalized))


def clean_asr_text(text: str) -> str:
    """Clean raw ASR text while preserving readable line breaks."""
    lines = []
    for raw_line in str(text).replace("\r", "\n").splitlines():
        line = strip_transcript_markers(raw_line)
        line = SPACE_RE.sub(" ", line).strip()
        if not line or is_noise_text(line):
            continue
        lines.append(line)
    if not lines:
        return ""
    return "\n".join(dedupe_lines(lines))


def join_chinese_fragments(left: str, right: str) -> str:
    """Join short ASR fragments without inserting awkward spaces in Chinese text."""
    if not left:
        return right
    if not right:
        return left
    if left.endswith((" ", "\n")) or right.startswith((" ", "\n")):
        return left + right
    if left[-1].isascii() and right[0].isascii():
        return left + " " + right
    return left + right


def should_merge_fragment(current: str, new_text: str, gap_seconds: int | None) -> bool:
    if not current:
        return True
    if gap_seconds is not None and gap_seconds > 3:
        return False
    if SENTENCE_END_RE.search(current):
        return False
    if len(normalize_for_dedupe(current)) < 36:
        return True
    if len(normalize_for_dedupe(new_text)) <= 8 and CLAUSE_END_RE.search(current):
        return True
    return False


def coalesce_entries(entries: Iterable[TranscriptEntry], max_chars: int = 52) -> list[str]:
    """Merge short incremental ASR fragments into readable utterance lines."""
    output: list[str] = []
    buffer = ""
    last_second: int | None = None

    def flush() -> None:
        nonlocal buffer
        cleaned = SPACE_RE.sub(" ", buffer).strip()
        if cleaned and not is_noise_text(cleaned):
            output.append(cleaned)
        buffer = ""

    for entry in entries:
        cleaned_text = clean_asr_text(entry.text)
        if not cleaned_text:
            continue
        for part in cleaned_text.splitlines():
            part = part.strip()
            if not part or is_noise_text(part):
                continue
            gap = None
            if entry.second_of_day is not None and last_second is not None:
                gap = max(0, entry.second_of_day - last_second)

            if should_merge_fragment(buffer, part, gap):
                buffer = join_chinese_fragments(buffer, part)
            else:
                flush()
                buffer = part

            last_second = entry.second_of_day if entry.second_of_day is not None else last_second
            if SENTENCE_END_RE.search(buffer) or len(normalize_for_dedupe(buffer)) >= max_chars:
                flush()

    flush()
    return dedupe_lines(output)


def dedupe_lines(lines: Iterable[str], window: int = 80) -> list[str]:
    """Drop repeated lines within a rolling window."""
    recent: deque[str] = deque(maxlen=window)
    output = []
    for line in lines:
        normalized = normalize_for_dedupe(line)
        if not normalized or normalized in recent:
            continue
        recent.append(normalized)
        output.append(line)
    return output


def read_clean_transcript(path: Path, tail_lines: int | None = None) -> str:
    if not path.exists():
        return ""
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return clean_transcript_lines(raw_lines, tail_lines=tail_lines)


def read_clean_latest_session(path: Path, tail_lines: int | None = None) -> str:
    """Read only the latest markdown session to avoid stale hint cards."""
    if not path.exists():
        return ""
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for index in range(len(raw_lines) - 1, -1, -1):
        if SESSION_HEADING_RE.match(raw_lines[index].strip()):
            raw_lines = raw_lines[index + 1 :]
            break
    return clean_transcript_lines(raw_lines, tail_lines=tail_lines)


def clean_transcript_lines(raw_lines: list[str], tail_lines: int | None = None) -> str:
    entries = [parse_transcript_entry(raw_line) for raw_line in raw_lines]
    lines = coalesce_entries(entries)
    if tail_lines is not None:
        lines = lines[-tail_lines:]
    return "\n".join(lines).strip()


def split_recent_sentences(text: str, sentence_count: int, max_chars: int) -> str:
    text = SPACE_RE.sub(" ", text).strip()
    if not text:
        return ""
    sentences = re.split(r"(?<=[。！？!?？])\s*", text)
    recent = "".join(sentences[-sentence_count:]).strip()
    return recent[-max_chars:]
