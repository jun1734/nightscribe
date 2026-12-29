"""하루치 전사와 요약 결과를 마크다운 일지로 만들어요."""

from dataclasses import dataclass, field
from datetime import date

from .summarize import Notes, unique, unique_items
from .transcribe import RecordingInfo, Segment


@dataclass
class Entry:
    """녹음 하나의 기록. error가 있으면 그 단계에서 실패한 거예요."""

    name: str
    info: RecordingInfo
    segments: list[Segment] = field(default_factory=list)
    notes: Notes | None = None
    error: str | None = None


def format_time(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02}"


def transcript_lines(segments: list[Segment]) -> list[str]:
    return [f"[{format_time(segment.start)}] {segment.text}" for segment in segments]


def render_journal(
    day: date, entries: list[Entry], summary: str | None, *, transcripts: bool = True
) -> str:
    """summary가 None이면 하루 요약에 실패했다고 적어요. transcripts가 거짓이면 전사문을 빼요."""
    notes = [entry.notes for entry in entries if entry.notes]
    decisions = unique(item for note in notes for item in note.decisions)
    todos, ideas, questions = (
        [item.text for item in unique_items(item for note in notes for item in getattr(note, kind))]
        for kind in ("todos", "ideas", "questions")
    )
    total = format_time(sum(entry.info.duration for entry in entries))
    sections = [
        f"# {day:%Y-%m-%d} 업무 일지",
        f"- 녹음: {len(entries)}개\n- 전체 길이: {total}",
        f"## 하루 요약\n\n{summary or '요약하지 못했어요.'}",
        f"## 결정 사항\n\n{_bullets(decisions, '- ')}",
        f"## 할 일\n\n{_bullets(todos, '- [ ] ')}",
        f"## 해보고 싶은 것\n\n{_bullets(ideas, '- ')}",
        f"## 확인할 것\n\n{_bullets(questions, '- ')}",
    ]
    # 전사문을 빼면 녹음 하나짜리 기록에는 하루 요약에 없는 내용이 없어요.
    if transcripts or len(entries) > 1 or entries[0].error:
        sections.append("## 녹음별 기록")
        sections += [_render_entry(entry, len(entries) > 1, transcripts) for entry in entries]
    return "\n\n".join(sections) + "\n"


def _render_entry(entry: Entry, show_summary: bool, transcripts: bool) -> str:
    recorded_at, duration = entry.info.recorded_at, format_time(entry.info.duration)
    parts = [f"### {recorded_at:%H:%M} {entry.name} ({duration})"]
    if entry.error:
        parts.append(f"> 문제가 있었어요: {' '.join(entry.error.split())}")
    if entry.notes and show_summary:
        parts.append(entry.notes.summary)
    if entry.segments and transcripts:
        lines = "\n".join(f"- {line}" for line in transcript_lines(entry.segments))
        parts.append(f"#### 전사문\n\n{lines}")
    elif not entry.segments and not entry.error:
        parts.append("말소리를 찾지 못했어요.")
    return "\n\n".join(parts)


def _bullets(items: list[str], marker: str) -> str:
    return "\n".join(marker + item for item in items) or "없음"
