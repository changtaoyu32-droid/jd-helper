import re
from collections import deque

from transcript_utils import clean_asr_text, join_chinese_fragments, normalize_for_dedupe


QUESTION_END_RE = re.compile(r"[^。！？!?]*[？?]")
UTTERANCE_END_RE = re.compile(r"[。！？!?]$")
QUESTION_TAIL_RE = re.compile(r"(?:吗|嘛|呢|怎么样)$")


def normalize_question_key(text: str) -> str:
    """Normalize punctuation-only ASR revisions to the same question key."""
    return re.sub(r"[\W_]+", "", normalize_for_dedupe(text), flags=re.UNICODE)


def split_question_turns(text: str) -> list[str]:
    """Split multiple explicitly punctuated questions without inventing boundaries."""
    cleaned = clean_asr_text(text).replace("\n", " ").strip()
    if not cleaned:
        return []

    matches = [match.group(0).strip() for match in QUESTION_END_RE.finditer(cleaned)]
    if len(matches) < 2:
        return [cleaned]

    tail_start = max(match.end() for match in QUESTION_END_RE.finditer(cleaned))
    tail = cleaned[tail_start:].strip()
    if tail:
        matches[-1] = f"{matches[-1]}{tail}"
    return matches


def looks_complete_utterance(text: str) -> bool:
    cleaned = clean_asr_text(text).strip()
    return bool(UTTERANCE_END_RE.search(cleaned) or QUESTION_TAIL_RE.search(cleaned))


class QuestionFragmentBuffer:
    """Merge server VAD fragments until a complete question or idle fallback."""

    def __init__(self) -> None:
        self.pending = ""

    def add(self, text: str) -> str | None:
        cleaned = clean_asr_text(text)
        if not cleaned:
            return None
        self.pending = join_chinese_fragments(self.pending, cleaned)
        if looks_complete_utterance(self.pending) or len(normalize_for_dedupe(self.pending)) >= 100:
            return self.flush()
        return None

    def flush(self) -> str | None:
        text = clean_asr_text(self.pending)
        self.pending = ""
        return text or None

    def clear(self) -> None:
        self.pending = ""


class QuestionTurnQueue:
    """Keep completed questions in FIFO order while one answer is streaming."""

    def __init__(self) -> None:
        self.pending: deque[str] = deque()
        self.active: str | None = None

    def submit(self, text: str) -> int:
        existing = {
            normalize_question_key(question)
            for question in ([self.active] if self.active else []) + list(self.pending)
        }
        added = 0
        for question in split_question_turns(text):
            normalized = normalize_question_key(question)
            if not normalized or normalized in existing:
                continue
            self.pending.append(question)
            existing.add(normalized)
            added += 1
        return added

    def start_next(self) -> str | None:
        if self.active is not None or not self.pending:
            return None
        self.active = self.pending.popleft()
        return self.active

    def finish_active(self) -> None:
        self.active = None

    def clear(self) -> None:
        self.pending.clear()
        self.active = None
