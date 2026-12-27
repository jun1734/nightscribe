"""전사와 요약 결과를 마크다운 일지로 만들어요."""

from .summarize import Notes
from .transcribe import RecordingInfo, Segment


def format_time(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02}"


def transcript_lines(segments: list[Segment]) -> list[str]:
    return [f"[{format_time(segment.start)}] {segment.text}" for segment in segments]


def render_journal(
    source_name: str, info: RecordingInfo, segments: list[Segment], notes: Notes | None
) -> str:
    """notes가 None이면 요약에 실패했다고 적고 전사문만 남겨요."""
    header = f"""\
# {info.recorded_at:%Y-%m-%d} 업무 일지

- 녹음 파일: {source_name}
- 녹음 시각: {info.recorded_at:%Y-%m-%d %H:%M}
- 길이: {format_time(info.duration)}
"""
    if notes is None:
        body = "## 요약\n\n요약하지 못했어요. 아래 전사문만 남겨요.\n"
    else:
        body = "\n".join(
            [
                f"## 요약\n\n{notes.summary}\n",
                f"## 결정 사항\n\n{_bullets(notes.decisions, '- ')}\n",
                f"## 할 일\n\n{_bullets(notes.todos, '- [ ] ')}\n",
            ]
        )
    transcript = "\n".join(f"- {line}" for line in transcript_lines(segments))
    return f"{header}\n{body}\n## 전사문\n\n{transcript}\n"


def _bullets(items: list[str], marker: str) -> str:
    return "\n".join(marker + item for item in items) or "없음"
