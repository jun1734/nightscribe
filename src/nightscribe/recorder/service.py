"""언제 마이크를 열고 닫을지 정하고, 들어온 소리를 뒤에서 처리해요."""

import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np

from ..errors import NightscribeError
from . import SAMPLE_RATE
from .config import State, load_config
from .conversation import ConversationSaver, recover_unfinished
from .voice import SpeechAnalyzer, VoiceProfile

# 이만큼 소리가 끊기거나 완전한 무음이면 마이크에 문제가 있다고 봐요.
STALLED_SECONDS = 10
RETRY_SECONDS = 30
# 저장을 시작한 뒤에는 기준을 이만큼 낮춰요. 같은 사람의 말도 점수가 오르내려서,
# 시작할 때의 기준을 그대로 쓰면 대화가 이어지는 도중에 파일이 끝나요.
CONTINUE_MARGIN = 0.1
# 확인이 이만큼 밀렸으면 Mac이 잠들었던 거예요. 녹음 시각이 어긋나지 않게 새로 시작해요.
SLEPT_SECONDS = 10


class Status(Enum):
    LISTENING = "듣는 중이에요. 내 목소리가 들리면 저장해요"
    SAVING = "대화를 저장하고 있어요"
    PAUSED = "오늘은 일시정지했어요"
    OFF_HOURS = "근무 시간이 아니에요"
    LOCKED = "화면이 잠기거나 꺼져서 멈췄어요"
    PROBLEM = "녹음하지 못하고 있어요"


# 근무 시간이라 녹음해야 하는 상태예요.
ACTIVE = {Status.LISTENING, Status.SAVING, Status.PROBLEM}


@dataclass(frozen=True)
class Surroundings:
    """앱이 1초마다 확인하는 Mac의 상태예요."""

    now: datetime
    locked: bool
    input_device: object  # 기본 입력 장치. 바뀌면 마이크를 다시 열어요


class Session:
    """마이크를 한 번 열어서 닫을 때까지예요. 처리는 별도 스레드에서 해요."""

    def __init__(
        self,
        analyzer,
        profile: VoiceProfile,
        threshold: Callable[[], float],
        folder: Path,
        on_speech: Callable[[], None],
    ):
        self._analyzer = analyzer
        self._profile = profile
        self._threshold = threshold
        self._on_speech = on_speech
        self._saver = ConversationSaver(folder, datetime.now().astimezone())
        self._queue: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._discard = False
        self._last_sound = time.monotonic()
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def saving(self) -> bool:
        return self._saver.saving

    @property
    def silent_seconds(self) -> float:
        return time.monotonic() - self._last_sound

    def feed(self, samples: np.ndarray) -> None:
        """오디오 스레드에서 불러요. 오래 걸리는 일은 하지 않아요."""
        # 실제 마이크는 조용해도 잡음이 있어요. 모두 0이면 권한이 없거나 마이크가 꺼진 거예요.
        if samples.any():
            self._last_sound = time.monotonic()
        self._queue.put(samples)

    def close(self, discard: bool = False) -> None:
        self._discard = discard
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        try:
            while (samples := self._queue.get()) is not None:
                if self._discard:
                    continue
                self._saver.add_audio(samples)
                self._add_speeches(self._analyzer.add_audio(samples))
            if self._discard:
                self._saver.discard()
            else:
                self._add_speeches(self._analyzer.finish())
                self._saver.close()
        except Exception as error:  # 스레드가 조용히 죽으면 녹음되는 줄 알게 돼요.
            self.error = f"{type(error).__name__}: {error}"
            self._clean_up()

    def _clean_up(self) -> None:
        try:
            self._saver.discard() if self._discard else self._saver.close()
        except OSError as error:
            _log(f"녹음 파일을 닫지 못했어요: {error}")

    def _add_speeches(self, speeches) -> None:
        for speech in speeches:
            self._on_speech()
            threshold = self._threshold() - (CONTINUE_MARGIN if self._saver.saving else 0)
            mine = (
                speech.voice is not None and self._profile.similarity(speech.voice) >= threshold
            )
            self._saver.add_speech(speech.start, speech.end, mine)


class Recorder:
    """메인 스레드에서 1초마다 update를 부르면 상태에 맞춰 마이크를 열고 닫아요."""

    def __init__(self, home: Path, open_microphone, make_analyzer=None):
        self.config_path = home / "config.toml"
        self.recordings = home / "recordings"
        self.recordings.mkdir(parents=True, exist_ok=True)
        self.config = load_config(self.config_path)
        self.state = State.load(home / "state.json")
        self.problem: str | None = None
        self.config_error: str | None = None
        self.status = Status.OFF_HOURS
        self._config_mtime = self.config_path.stat().st_mtime
        self._voice_path = home / "voice.json"
        self._voice_mtime = self._voice_path.stat().st_mtime if self._voice_path.exists() else None
        self._profile = VoiceProfile.load(self._voice_path)
        self._open_microphone = open_microphone
        self._make_analyzer = make_analyzer or (lambda: SpeechAnalyzer(home / "models"))
        self._make_analyzer()  # 모델이 없으면 켜자마자 알려요.
        self._session: Session | None = None
        self._microphone = None
        self._device: object = None
        self._retry_at = 0.0
        self._updated_at: datetime | None = None
        self._speech_at = time.monotonic()
        recover_unfinished(self.recordings)

    @property
    def needs_display(self) -> bool:
        """화면이 꺼지면 녹음도 멈춰서, 말소리가 이어지는 동안에는 화면을 켜 둬야 해요."""
        if self.status not in ACTIVE:
            return False
        return time.monotonic() - self._speech_at < self.config.quiet_minutes * 60

    def update(self, around: Surroundings) -> Status:
        self._reload_config()
        self._reload_voice()
        previous, self._updated_at = self._updated_at, around.now
        if previous and abs((around.now - previous).total_seconds()) > SLEPT_SECONDS:
            self._stop()
        blocked = self._blocked(around)
        if blocked:
            self._stop()
            self.problem = None
            self._retry_at = 0.0
            self._heard_speech()  # 다시 듣기 시작할 때부터 새로 세요.
            self.status = blocked
            return blocked

        if self._session:
            if self._session.error:
                self._fail(self._session.error)
            elif self._session.silent_seconds > STALLED_SECONDS:
                self._fail("마이크에서 소리가 들어오지 않아요. 마이크 권한과 연결을 확인해요")
            elif around.input_device != self._device:
                self._stop()
        if not self._session and time.monotonic() >= self._retry_at:
            self._start(around.input_device)

        if self._session and self.problem and self._session.silent_seconds < 1:
            self.problem = None
        if self.problem or not self._session:
            self.status = Status.PROBLEM
        else:
            self.status = Status.SAVING if self._session.saving else Status.LISTENING
        return self.status

    def pause(self, now: datetime, discard: bool = False) -> None:
        # 마이크를 먼저 닫아요. 상태를 저장하지 못해도 녹음은 멈춰야 해요.
        self._stop(discard)
        self.state.paused_on = f"{now:%Y-%m-%d}"
        self.state.save()

    def resume(self) -> None:
        self.state.paused_on = None
        self.state.save()

    def close(self) -> None:
        self._stop()

    def _heard_speech(self) -> None:
        self._speech_at = time.monotonic()

    def _blocked(self, around: Surroundings) -> Status | None:
        if self.state.paused_on == f"{around.now:%Y-%m-%d}":
            return Status.PAUSED
        if not self.config.is_work_time(around.now):
            return Status.OFF_HOURS
        if around.locked:
            return Status.LOCKED
        return None

    def _start(self, device: object) -> None:
        self._device = device
        try:
            self._session = Session(
                self._make_analyzer(),
                self._profile,
                lambda: self.config.threshold,
                self.recordings,
                self._heard_speech,
            )
            self._microphone = self._open_microphone(self._session.feed)
        except NightscribeError as error:
            self._fail(str(error))

    def _fail(self, problem: str) -> None:
        if problem != self.problem:
            _log(problem)
        self._stop()
        self.problem = problem
        self._retry_at = time.monotonic() + RETRY_SECONDS

    def _stop(self, discard: bool = False) -> None:
        microphone, self._microphone = self._microphone, None
        session, self._session = self._session, None
        if microphone:
            microphone.close()
        if session:
            session.close(discard)
            if session.error:
                _log(f"녹음을 처리하다 멈췄어요: {session.error}")

    def _reload_config(self) -> None:
        try:
            mtime = self.config_path.stat().st_mtime
            if mtime == self._config_mtime:
                return
            self._config_mtime = mtime
            self.config = load_config(self.config_path)
            self.config_error = None
        except (OSError, NightscribeError) as error:
            # 고치는 중일 수 있으니 마지막으로 읽은 설정으로 계속해요.
            self.config_error = str(error)

    def _reload_voice(self) -> None:
        """목소리를 다시 등록하면, 이전 목소리로 판별하던 녹음을 끝내고 새 목소리로 시작해요."""
        try:
            mtime = self._voice_path.stat().st_mtime
            if mtime == self._voice_mtime:
                return
            profile = VoiceProfile.load(self._voice_path)
        except (OSError, NightscribeError):
            # 저장하는 도중일 수 있으니 이전 목소리로 계속하고 1초 뒤에 다시 읽어요.
            return
        self._voice_mtime = mtime
        self._profile = profile
        self._stop()


def _log(message: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}", file=sys.stderr, flush=True)


def open_microphone(feed: Callable[[np.ndarray], None]):
    """기본 마이크를 열어요. 에코 제거를 쓰지 않아서 스피커로 나온 상대의 말도 담겨요."""
    import sounddevice

    try:
        # PortAudio는 장치 목록을 처음 한 번만 읽어서, 바뀐 장치를 보려면 다시 시작해야 해요.
        sounddevice._terminate()
        sounddevice._initialize()
        stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=SAMPLE_RATE // 10,
            callback=lambda data, frames, when, status: feed(data[:, 0].copy()),
        )
        stream.start()
    except sounddevice.PortAudioError as error:
        raise NightscribeError(f"마이크를 열 수 없어요: {error}") from error
    return stream
