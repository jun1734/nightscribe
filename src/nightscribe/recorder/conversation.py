"""메모리에 담아 둔 소리 가운데 내가 참여한 대화만 파일로 옮겨요.

위치는 모두 마이크를 연 뒤로 받은 샘플 수예요. 말소리 판별은 소리보다 몇 초 늦게 도착해요.
"""

import os
import wave
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE

MEMORY = 60 * SAMPLE_RATE  # 저장하기 전에 메모리에 담아 두는 길이
KEEP_AFTER_ME = 60 * SAMPLE_RATE  # 내 마지막 말 뒤로 저장하는 길이
END_WITHOUT_ME = 180 * SAMPLE_RATE  # 이만큼 내 말이 없으면 대화가 끝난 것으로 봐요
LEAD_IN = SAMPLE_RATE // 2

# 한 번만 비슷해도 저장하면 남의 대화가 자주 담겨요. 메모리에 남은 동안 두 번 들려야 시작해요.
HITS_TO_START = 2


class ConversationSaver:
    def __init__(self, folder: Path, started_at: datetime):
        self._folder = folder
        self._started_at = started_at
        self._memory: deque[tuple[int, np.ndarray]] = deque()
        self._end = 0
        self._speech: list[tuple[int, int, bool]] = []
        self._last_mine = 0
        self._file: _ConversationFile | None = None

    @property
    def saving(self) -> bool:
        return self._file is not None

    def add_audio(self, samples: np.ndarray) -> None:
        """int16 모노 소리를 이어 붙여요."""
        self._memory.append((self._end, samples))
        self._end += len(samples)
        if self._file:
            self._write()
            if self._end - self._last_mine >= END_WITHOUT_ME:
                self._finish()
        if not self._file:
            self._forget_before(self._end - MEMORY)

    def add_speech(self, start: int, end: int, mine: bool) -> None:
        if self._file:
            if mine:
                self._last_mine = max(self._last_mine, end)
                self._write()
            return
        self._speech.append((start, end, mine))
        hits = [end for _, end, is_mine in self._speech if is_mine]
        if len(hits) >= HITS_TO_START:
            self._last_mine = max(hits)
            self._start()

    def close(self) -> None:
        """마이크를 닫을 때 불러요. 저장하던 대화는 남기고 메모리는 비워요."""
        if self._file:
            self._write()
            self._finish()
        self._clear()

    def discard(self) -> None:
        """저장하던 대화를 파일까지 지워요."""
        if self._file:
            self._file.delete()
            self._file = None
        self._clear()

    def _start(self) -> None:
        first_speech = min(start for start, _, _ in self._speech)
        self._forget_before(first_speech - LEAD_IN)
        begin = self._memory[0][0]
        self._file = _ConversationFile(
            self._folder, self._started_at + timedelta(seconds=begin / SAMPLE_RATE)
        )
        self._speech.clear()
        self._write()

    def _write(self) -> None:
        """내 마지막 말 뒤 60초까지만 써요. 그 뒤는 내가 다시 말할 때까지 메모리에만 둬요."""
        limit = self._last_mine + KEEP_AFTER_ME
        ready = []
        while self._memory and self._memory[0][0] < limit:
            position, samples = self._memory.popleft()
            if position + len(samples) > limit:
                cut = limit - position
                self._memory.appendleft((limit, samples[cut:]))
                samples = samples[:cut]
            ready.append(samples)
        if ready:
            self._file.write(np.concatenate(ready))

    def _finish(self) -> None:
        file, self._file = self._file, None
        file.finish()

    def _forget_before(self, position: int) -> None:
        while self._memory and self._memory[0][0] < position:
            start, samples = self._memory.popleft()
            if start + len(samples) > position:
                self._memory.appendleft((position, samples[position - start :]))
        self._speech = [item for item in self._speech if item[1] > position]

    def _clear(self) -> None:
        self._memory.clear()
        self._speech.clear()


class _ConversationFile:
    """쓰는 동안에는 점으로 시작하는 이름을 써서, 일지를 만들 때 덜 끝난 녹음이 섞이지 않게 해요."""

    def __init__(self, folder: Path, started_at: datetime):
        folder.mkdir(parents=True, exist_ok=True)
        self._started_at = started_at
        self._path = folder / f".{started_at:%Y-%m-%d %H-%M-%S}.wav"
        self._wave = wave.open(str(self._path), "wb")
        self._wave.setnchannels(1)
        self._wave.setsampwidth(2)
        self._wave.setframerate(SAMPLE_RATE)

    def write(self, samples: np.ndarray) -> None:
        # writeframes가 매번 길이 정보를 고쳐 써서, 갑자기 꺼져도 그때까지 쓴 소리는 열려요.
        self._wave.writeframes(samples.astype("<i2").tobytes())

    def finish(self) -> None:
        self._wave.close()
        _publish(self._path, self._started_at)

    def delete(self) -> None:
        # 지우는 것이 먼저예요. 디스크가 가득 차서 닫지 못해도 파일은 남기지 않아요.
        self._path.unlink(missing_ok=True)
        self._wave.close()


def recover_unfinished(folder: Path) -> None:
    """지난번에 갑자기 꺼져서 덜 끝난 녹음을 보통 녹음으로 되돌려요."""
    for path in folder.glob(".*.wav"):
        try:
            started_at = datetime.strptime(path.stem[1:], "%Y-%m-%d %H-%M-%S")
        except ValueError:
            continue
        _publish(path, started_at)


def _publish(path: Path, started_at: datetime) -> None:
    # 일지는 파일 수정 시각을 녹음 시각으로 읽어요.
    timestamp = started_at.timestamp()
    os.utime(path, (timestamp, timestamp))
    path.rename(path.with_name(path.name[1:]))
