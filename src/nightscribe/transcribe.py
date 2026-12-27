"""녹음 파일을 이 컴퓨터 안에서 텍스트로 바꿔요."""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import av

from .errors import NightscribeError


@dataclass(frozen=True)
class Segment:
    start: float
    text: str


@dataclass(frozen=True)
class RecordingInfo:
    recorded_at: datetime
    duration: float


def read_recording_info(path: Path) -> RecordingInfo:
    """녹음 시각과 길이를 읽어요. 파일에 녹음 시각이 없으면 수정 시각을 써요."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise NightscribeError(f"소리가 들어 있지 않은 파일이에요: {path}")
            created = container.metadata.get("creation_time")
            duration = (container.duration or 0) / av.time_base
    except (av.error.FFmpegError, OSError) as error:
        raise NightscribeError(f"녹음 파일을 열 수 없어요: {path} ({error})") from error

    recorded_at = None
    if created:
        try:
            recorded_at = datetime.fromisoformat(created).astimezone()
        except ValueError:
            pass
    # 일부 녹음기는 시각을 모를 때 1904년이나 1970년을 적어요.
    if recorded_at is None or recorded_at.year <= 1970:
        recorded_at = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    return RecordingInfo(recorded_at=recorded_at, duration=duration)


def transcribe(model, path: Path, language: str) -> list[Segment]:
    # Mac에서 속도와 정확도를 잰 설정이에요. 앞 문장을 이어받지 않아야 긴 녹음에서 같은 말을 덜 반복해요.
    try:
        segments, _ = model.transcribe(
            str(path),
            language=language,
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
        )
        return [
            Segment(start=segment.start, text=text)
            for segment in segments
            if (text := segment.text.strip())
        ]
    except (av.error.FFmpegError, OSError, RuntimeError, ValueError) as error:
        raise NightscribeError(f"녹음을 텍스트로 바꾸지 못했어요: {path} ({error})") from error


def load_model(name: str):
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from faster_whisper import WhisperModel

    return _load_model(WhisperModel, name)


def _load_model(model_class, name: str):
    options = {"device": "cpu", "compute_type": "int8", "cpu_threads": os.cpu_count() or 4}
    # 받아 둔 모델이 있으면 네트워크에 전혀 접속하지 않아요.
    try:
        return model_class(name, local_files_only=True, **options)
    except Exception:
        print(f"음성 인식 모델({name})을 내려받아요. 처음 한 번만 필요해요.", flush=True)
    try:
        return model_class(name, **options)
    except Exception as error:
        raise NightscribeError(
            f"음성 인식 모델({name})을 준비하지 못했어요: {error}"
        ) from error
