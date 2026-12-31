"""밤 작업. 녹음마다 중간 결과를 남겨서, 도중에 꺼져도 다음 밤에 이어서 해요."""

import json
import traceback
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from .. import summarize, transcribe
from ..cli import find_recordings
from ..errors import NightscribeError
from ..journal import Entry, render_journal, transcript_lines
from ..summarize import Item, Notes
from ..transcribe import Segment
from .wishlist import SECTIONS, Found, add_to_wishlist, source_line, write_file

WISHLIST = "위시리스트.md"
# 계속 실패하는 녹음 하나 때문에 밤마다 몇 시간씩 쓰지 않아요.
MAX_ATTEMPTS = 3
INTERRUPTED = "처리하다가 갑자기 멈췄어요."


@dataclass
class Record:
    """녹음 하나의 중간 결과. published는 메모에 어떤 상태로 실렸는지예요."""

    path: Path
    day: str | None = None  # 어느 날 일지에 실렸는지. 녹음을 지우면 그 일지에서도 빼요
    segments: list[Segment] | None = None
    notes: Notes | None = None
    parts: list[Notes | None] = field(default_factory=list)  # 긴 녹음의 구간별 결과
    listed: list[int] = field(default_factory=list)  # 위시리스트에 이미 넣은 구간
    error: str | None = None
    attempts: int = 0
    published: str | None = None

    @property
    def state(self) -> str | None:
        if self.error:
            # 다시 해서 살린 구간이 늘면 메모도 새로 써요.
            return f"error {sum(part is not None for part in self.parts)}"
        return "done" if self.segments == [] or self.notes else None

    @property
    def pending(self) -> bool:
        return self.state != "done" and self.attempts < MAX_ATTEMPTS

    @classmethod
    def load(cls, path: Path) -> "Record":
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if values["segments"] is not None:
                values["segments"] = [Segment(**segment) for segment in values["segments"]]
            values["notes"] = _load_notes(values["notes"])
            values["parts"] = [_load_notes(part) for part in values["parts"]]
            return cls(path, **values)
        except FileNotFoundError:
            return cls(path)
        except (OSError, ValueError, KeyError, TypeError):
            # 중간 결과가 깨졌으면 녹음에서 다시 만들어요.
            return cls(path)

    def save(self) -> None:
        values = asdict(self)
        del values["path"]
        write_file(self.path, json.dumps(values, ensure_ascii=False))


@dataclass
class Job:
    home: Path
    memo_dir: Path
    stt_model: str
    llm_model: str
    language: str = "ko"
    warnings: list[str] = field(default_factory=list)

    def run(self) -> bool:
        """새 녹음을 모두 처리해요. 문제가 없었으면 True를 돌려줘요."""
        days = self._collect()
        self._forget_deleted(days)
        if not any(
            record.pending or record.state != record.published
            for recordings in days.values()
            for _, _, record in recordings
        ):
            print("새 녹음이 없어요.", flush=True)
            return not self.warnings

        summarize.check_model(self.llm_model)
        model = None
        for day, recordings in sorted(days.items()):
            for path, entry, record in recordings:
                if not record.pending:
                    continue
                if model is None and record.segments is None:
                    model = transcribe.load_model(self.stt_model)
                print(f"{day}: {path.name} 처리 중…", flush=True)
                self._process(model, path, record)
            try:
                self._publish(day, [(entry, record) for _, entry, record in recordings])
            except NightscribeError as error:
                self._warn(f"{day}: {error}")
            except Exception as error:
                traceback.print_exc()
                self._warn(f"{day}: 예상하지 못한 오류예요: {error!r}")
        return not self.warnings

    def _collect(self) -> dict[date, list[tuple[Path, Entry, Record]]]:
        folder = self.home / "recordings"
        days: dict[date, list[tuple[Path, Entry, Record]]] = {}
        try:
            paths = find_recordings([folder])
        except NightscribeError:
            return days  # 아직 녹음이 하나도 없어요.
        for path in paths:
            try:
                info = transcribe.read_recording_info(path)
            except NightscribeError as error:
                self._warn(str(error))
                continue
            day = info.recorded_at.date()
            record = Record.load(self.home / "work" / f"{path.name}.json")
            record.day = f"{day}"
            days.setdefault(day, []).append((path, Entry(path.name, info), record))
        for recordings in days.values():
            recordings.sort(key=lambda item: item[1].info.recorded_at)
        return days

    def _forget_deleted(self, days: dict[date, list[tuple[Path, Entry, Record]]]) -> None:
        """사람이 지운 녹음은 중간 결과와 일지의 전사문도 지워요. 메모와 위시리스트는 그대로 둬요."""
        folder = self.home / "recordings"
        if not folder.is_dir():
            return  # 폴더가 통째로 안 보이면 지운 것인지 알 수 없어요.
        for path in sorted((self.home / "work").glob("*.json")):
            if (folder / path.stem).exists():
                continue
            try:
                if day := Record.load(path).day:
                    self._rewrite_journal(day, days.get(date.fromisoformat(day), []))
                # 일지를 고치지 못했으면 다음 밤에 다시 하도록 중간 결과를 마지막에 지워요.
                path.unlink()
            except (NightscribeError, OSError, ValueError) as error:
                self._warn(f"지운 녹음의 전사문을 지우지 못했어요: {path.stem} ({error})")
            else:
                print(f"녹음이 지워져서 전사문도 지웠어요: {path.stem}", flush=True)

    def _rewrite_journal(self, day: str, recordings: list[tuple[Path, Entry, Record]]) -> None:
        """남은 녹음만으로 일지를 다시 써요. 모델이 실패해도 지울 수 있게 요약은 이어 붙이기만 해요."""
        journal = self.home / "journals" / f"{day}.md"
        entries = [_fill(entry, record) for _, entry, record in recordings if record.published]
        if any(entry.segments or entry.error for entry in entries):
            summary = "\n\n".join(entry.notes.summary for entry in entries if entry.notes) or None
            write_file(journal, render_journal(date.fromisoformat(day), entries, summary))
        else:
            journal.unlink(missing_ok=True)

    def _process(self, model, path: Path, record: Record) -> None:
        # 시작하기 전에 남겨야, 프로그램이 통째로 꺼져도 시도한 횟수가 세어져요.
        record.attempts += 1
        record.error = INTERRUPTED
        record.save()
        try:
            if record.segments is None:
                record.segments = transcribe.transcribe(model, path, self.language)
                record.save()  # 가장 오래 걸리는 단계라서 바로 남겨요.
            if record.segments:
                record.notes = summarize.summarize(
                    transcript_lines(record.segments), self.llm_model, parts=record.parts
                )
            record.error = record.notes.missing or None if record.notes else None
        except NightscribeError as error:
            record.error = str(error)
        except Exception as error:
            # 예상하지 못한 오류여도 나머지 녹음은 계속 처리해요.
            traceback.print_exc()
            record.error = f"예상하지 못한 오류예요: {error!r}"
        if record.error:
            self._warn(f"{path.name}: {record.error}")
        record.save()

    def _publish(self, day: date, recordings: list[tuple[Entry, Record]]) -> None:
        if all(record.state == record.published for _, record in recordings):
            return
        entries = [_fill(entry, record) for entry, record in recordings]

        # 말소리가 없던 날에는 메모를 만들지 않아요.
        if any(entry.segments or entry.error for entry in entries):
            summary = self._summary([entry.notes.summary for entry in entries if entry.notes])
            write_file(self.home / "journals" / f"{day}.md", render_journal(day, entries, summary))
            self._write_memo(day, render_journal(day, entries, summary, transcripts=False))

        found = [
            Found(kind, item.text, source_line(_when(entry, item), item.quote))
            for entry, record in recordings
            for index, part in enumerate(record.parts)
            if part and index not in record.listed
            for kind in SECTIONS
            for item in getattr(part, kind)
        ]
        if found:
            add_to_wishlist(
                self.memo_dir / WISHLIST,
                found,
                lambda text, others: summarize.find_same(text, others, self.llm_model),
            )
        for _, record in recordings:
            record.listed = [index for index, part in enumerate(record.parts) if part]
            record.published = record.state
            record.save()
        print(f"{day}: 정리를 마쳤어요.", flush=True)

    def _summary(self, summaries: list[str]) -> str | None:
        if not summaries:
            return None
        try:
            return summarize.merge_summaries(summaries, self.llm_model)
        except NightscribeError as error:
            self._warn(f"하루 요약을 합치지 못해서 이어 붙였어요: {error}")
            return "\n\n".join(summaries)

    def _write_memo(self, day: date, text: str) -> None:
        """사람이 고친 메모는 덮어쓰지 않고, 옆에 새로 만들어요."""
        path = self.memo_dir / f"{day}.md"
        written = self.home / "work" / f"{day}.memo.md"
        try:
            if path.exists() and (
                not written.exists() or path.read_text(encoding="utf-8") != written.read_text(encoding="utf-8")
            ):
                write_file(self.memo_dir / f"{day} 새 버전.md", text)
                return
        except (OSError, ValueError) as error:
            raise NightscribeError(f"메모를 읽을 수 없어요: {path} ({error})") from error
        write_file(path, text)
        write_file(written, text)

    def _warn(self, message: str) -> None:
        print(f"오류: {message}", flush=True)
        self.warnings.append(message)


def _fill(entry: Entry, record: Record) -> Entry:
    entry.segments, entry.notes, entry.error = record.segments or [], record.notes, record.error
    return entry


def _load_notes(values: dict | None) -> Notes | None:
    if values is None:
        return None
    return Notes(**values | {kind: [Item(**item) for item in values[kind]] for kind in SECTIONS})


def _when(entry: Entry, item: Item) -> str:
    moment: datetime = entry.info.recorded_at
    if item.time:
        hours, minutes, seconds = map(int, item.time.split(":"))
        moment += timedelta(hours=hours, minutes=minutes, seconds=seconds)
    return f"{moment:%Y-%m-%d %H:%M}"
