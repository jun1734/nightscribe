"""명령줄 진입점: 녹음 파일 하나를 받아 일지 하나를 만들어요."""

import argparse
import sys
from pathlib import Path

from . import summarize, transcribe
from .errors import NightscribeError
from .journal import render_journal, transcript_lines

DEFAULT_STT_MODEL = "large-v3-turbo"
DEFAULT_LLM_MODEL = "qwen3.5:4b"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return run(args)
    except NightscribeError as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> int:
    recording: Path = args.recording
    if not recording.is_file():
        raise NightscribeError(f"녹음 파일이 없어요: {recording}")
    info = transcribe.read_recording_info(recording)
    output = args.output_dir / f"{info.recorded_at:%Y-%m-%d}-{recording.stem}.md"
    if output.exists() and not args.force:
        raise NightscribeError(f"일지가 이미 있어요: {output} (덮어쓰려면 --force)")
    summarize.check_model(args.llm_model)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise NightscribeError(f"일지 폴더를 만들 수 없어요: {error}") from error

    print("녹음을 텍스트로 바꾸고 있어요…", flush=True)
    segments = transcribe.transcribe(recording, args.stt_model, args.language)
    if not segments:
        raise NightscribeError("녹음에서 말소리를 찾지 못했어요.")

    print("요약하고 있어요…", flush=True)
    failure = None
    try:
        notes = summarize.summarize(transcript_lines(segments), args.llm_model)
    except NightscribeError as error:
        # 오래 걸린 전사 결과를 잃지 않도록 전사문만이라도 저장해요.
        notes, failure = None, error

    output.write_text(render_journal(recording.name, info, segments, notes), encoding="utf-8")
    if failure:
        raise NightscribeError(f"{failure} 전사문만 저장했어요: {output}")
    print(f"일지를 만들었어요: {output}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nightscribe",
        description="녹음 파일 하나를 이 컴퓨터 안에서 전사하고 요약해 마크다운 일지로 만들어요.",
    )
    parser.add_argument("recording", type=Path, help="녹음 파일 (m4a, mp3, wav 등)")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("journals"), help="일지를 저장할 폴더 (기본값: %(default)s)"
    )
    parser.add_argument("--stt-model", default=DEFAULT_STT_MODEL, help="Whisper 모델 (기본값: %(default)s)")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="Ollama 모델 (기본값: %(default)s)")
    parser.add_argument("--language", default="ko", help="녹음 언어 코드 (기본값: %(default)s)")
    parser.add_argument("--force", action="store_true", help="이미 있는 일지를 덮어써요")
    return parser.parse_args(argv)
