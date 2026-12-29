"""명령줄 진입점: 녹음을 날짜별로 묶어 하루에 일지 하나를 만들어요."""

import argparse
import sys
from datetime import date
from pathlib import Path

from . import summarize, transcribe
from .errors import NightscribeError
from .journal import Entry, render_journal, transcript_lines
from .recorder import RECORDINGS

DEFAULT_STT_MODEL = "large-v3-turbo"
DEFAULT_LLM_MODEL = "qwen3.5:4b"

# 폴더를 받았을 때 녹음으로 보는 확장자예요. 파일을 직접 고르면 확장자를 따지지 않아요.
AUDIO_SUFFIXES = {
    ".aac", ".aif", ".aiff", ".amr", ".caf", ".flac", ".m4a",
    ".mp3", ".mp4", ".ogg", ".opus", ".wav", ".webm", ".wma",
}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return run(args)
    except NightscribeError as error:
        _warn(error)
        return 1


def run(args: argparse.Namespace) -> int:
    failed = False
    days: dict[date, list[tuple[Path, Entry]]] = {}
    for path in find_recordings(args.recordings):
        try:
            info = transcribe.read_recording_info(path)
        except NightscribeError as error:
            # 파일 하나가 깨졌다고 나머지 녹음까지 멈추지 않아요.
            _warn(error)
            failed = True
            continue
        days.setdefault(info.recorded_at.date(), []).append((path, Entry(path.name, info)))

    pending = []
    for day, recordings in sorted(days.items()):
        output = args.output_dir / f"{day:%Y-%m-%d}.md"
        if output.exists() and not args.force:
            print(f"일지가 이미 있어서 건너뛰어요: {output} (다시 만들려면 --force)")
        else:
            recordings.sort(key=lambda item: item[1].info.recorded_at)
            pending.append((day, output, recordings))
    if not pending:
        return int(failed)

    summarize.check_model(args.llm_model)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise NightscribeError(f"일지 폴더를 만들 수 없어요: {error}") from error
    stt_model = transcribe.load_model(args.stt_model)

    for day, output, recordings in pending:
        if not _write_day(day, output, recordings, stt_model, args):
            failed = True
    return int(failed)


def find_recordings(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        if path.is_dir():
            found += sorted(
                child
                for child in path.iterdir()
                if child.is_file()
                and child.suffix.lower() in AUDIO_SUFFIXES
                and not child.name.startswith(".")
            )
        elif path.is_file():
            found.append(path)
        else:
            raise NightscribeError(f"녹음 파일이 없어요: {path}")
    if not found:
        raise NightscribeError("폴더에 녹음 파일이 없어요.")
    return list({path.resolve(): path for path in found}.values())


def _write_day(
    day: date, output: Path, recordings: list[tuple[Path, Entry]], stt_model, args
) -> bool:
    """하루치 일지를 써요. 모든 단계가 성공하면 True를 돌려줘요."""
    print(f"{day:%Y-%m-%d}: 녹음 {len(recordings)}개를 텍스트로 바꾸고 있어요…", flush=True)
    entries = [entry for _, entry in recordings]
    for path, entry in recordings:
        try:
            entry.segments = transcribe.transcribe(stt_model, path, args.language)
        except NightscribeError as error:
            _warn(error)
            entry.error = str(error)

    spoken = [entry for entry in entries if entry.segments]
    if not spoken:
        _warn(f"{day:%Y-%m-%d} 녹음에서 말소리를 찾지 못해서 일지를 만들지 않았어요.")
        return not any(entry.error for entry in entries)

    print(f"{day:%Y-%m-%d}: 요약하고 있어요…", flush=True)
    for entry in spoken:
        try:
            entry.notes = summarize.summarize(transcript_lines(entry.segments), args.llm_model)
            if entry.notes.missing:
                raise NightscribeError(entry.notes.missing)
        except NightscribeError as error:
            # 오래 걸린 전사 결과를 잃지 않도록 전사문은 일지에 남겨요.
            _warn(f"{entry.name}: {error}")
            entry.error = str(error)

    summary = None
    summaries = [entry.notes.summary for entry in spoken if entry.notes]
    if summaries:
        try:
            summary = summarize.merge_summaries(summaries, args.llm_model)
        except NightscribeError as error:
            _warn(f"하루 요약: {error}")

    output.write_text(render_journal(day, entries, summary), encoding="utf-8")
    complete = summary is not None and not any(entry.error for entry in entries)
    print(f"일지를 만들었어요: {output}" + ("" if complete else " (빠진 내용이 있어요)"))
    return complete


def _warn(message: object) -> None:
    print(f"오류: {message}", file=sys.stderr, flush=True)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nightscribe",
        description="녹음을 이 컴퓨터 안에서 전사하고 요약해, 하루에 하나씩 마크다운 일지로 만들어요.",
    )
    parser.add_argument(
        "recordings", type=Path, nargs="*", default=[RECORDINGS], metavar="녹음",
        help=f"녹음 파일이나 녹음이 든 폴더. 여러 개도 돼요 (기본값: {RECORDINGS})",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("journals"), help="일지를 저장할 폴더 (기본값: %(default)s)"
    )
    parser.add_argument("--stt-model", default=DEFAULT_STT_MODEL, help="Whisper 모델 (기본값: %(default)s)")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="Ollama 모델 (기본값: %(default)s)")
    parser.add_argument("--language", default="ko", help="녹음 언어 코드 (기본값: %(default)s)")
    parser.add_argument("--force", action="store_true", help="이미 있는 일지를 다시 만들어요")
    return parser.parse_args(argv)
