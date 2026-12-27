"""말소리를 찾고, 등록한 내 목소리인지 이 컴퓨터 안에서 판별해요."""

import hashlib
import json
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import NightscribeError
from . import SAMPLE_RATE

# 판별에 쓰는 말의 길이예요. 1초보다 짧은 말은 누구 목소리인지 믿을 만하게 가리지 못해요.
WINDOW = 3 * SAMPLE_RATE
SHORTEST = SAMPLE_RATE

ENROLL_WINDOWS = 5
# 등록할 때 다른 사람의 말이 섞였는지 보는 기준이에요. 깨끗한 음성의 화자 26명은 모두 넘었어요.
ENROLL_SIMILARITY = 0.5
ENROLL_SHARE = 0.7
VAD_BLOCK = 512


@dataclass(frozen=True)
class Model:
    url: str
    sha256: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_HUB = "https://huggingface.co/csukuangfj"
SPEECH_MODEL = Model(
    f"{_HUB}/vad/resolve/fba88cd2e921609e7675c3aaf51e0b9b295da4bc/silero_vad.onnx",
    "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28",
)
# 한국어 화자 26명으로 고른 모델이에요. 울림과 잡음을 섞었을 때 비교한 모델 가운데 가장 정확했어요.
SPEAKER_MODEL = Model(
    f"{_HUB}/speaker-embedding-models/resolve/7829dca2f727a909e19d85983779c16db91a8f98/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
)


def download_models(folder: Path) -> None:
    import truststore

    folder.mkdir(parents=True, exist_ok=True)
    # python.org에서 설치한 Python은 인증서가 비어 있을 수 있어서 macOS의 인증서를 써요.
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    for model in (SPEECH_MODEL, SPEAKER_MODEL):
        path = folder / model.name
        if path.exists():
            continue
        print(f"모델을 내려받아요. 처음 한 번만 필요해요: {model.name}", flush=True)
        try:
            with urllib.request.urlopen(model.url, timeout=60, context=context) as response:
                data = response.read()
        except OSError as error:
            raise NightscribeError(f"모델을 내려받지 못했어요: {error}") from error
        if hashlib.sha256(data).hexdigest() != model.sha256:
            raise NightscribeError(f"내려받은 모델이 예상한 파일과 달라요: {model.name}")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)


@dataclass(frozen=True)
class Speech:
    start: int
    end: int
    voice: np.ndarray | None  # 목소리 특징. 너무 짧은 말은 None이에요


class SpeechAnalyzer:
    """소리를 이어서 받아 말소리 구간과 그 목소리 특징을 돌려줘요."""

    def __init__(self, models: Path):
        import sherpa_onnx

        for model in (SPEECH_MODEL, SPEAKER_MODEL):
            if not (models / model.name).exists():
                raise NightscribeError("모델이 없어요. nightscribe-recorder enroll을 먼저 실행해요.")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(models / SPEAKER_MODEL.name))
        )
        self._vad = sherpa_onnx.VoiceActivityDetector(
            sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(models / SPEECH_MODEL.name),
                    min_silence_duration=0.3,
                    # 길게 이어 말해도 몇 초 안에 판별하도록 끊어요.
                    max_speech_duration=6,
                ),
                sample_rate=SAMPLE_RATE,
            ),
            buffer_size_in_seconds=60,
        )

    def add_audio(self, samples: np.ndarray) -> list[Speech]:
        # 한 번에 길게 넣으면 VAD가 마지막 상태만 보고 앞의 말소리를 놓쳐요.
        for start in range(0, len(samples), VAD_BLOCK):
            block = samples[start : start + VAD_BLOCK]
            self._vad.accept_waveform(block.astype(np.float32) / 32768)
        return self._collect()

    def finish(self) -> list[Speech]:
        self._vad.flush()
        return self._collect()

    def _collect(self) -> list[Speech]:
        found = []
        while not self._vad.empty():
            segment = self._vad.front
            start, samples = segment.start, np.asarray(segment.samples, dtype=np.float32)
            self._vad.pop()
            for begin, end in windows(len(samples)):
                voice = self._voice(samples[begin:end]) if end - begin >= SHORTEST else None
                found.append(Speech(start + begin, start + end, voice))
        return found

    def _voice(self, samples: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        return _unit(np.array(self._extractor.compute(stream)))


def windows(length: int) -> list[tuple[int, int]]:
    """WINDOW 길이로 나누고, 판별하기에 짧은 꼬리는 앞 구간에 붙여요."""
    starts = list(range(0, length, WINDOW))
    if len(starts) > 1 and length - starts[-1] < SHORTEST:
        starts.pop()
    return list(zip(starts, [*starts[1:], length]))


@dataclass(frozen=True)
class VoiceProfile:
    """등록한 목소리예요. 녹음한 소리가 아니라 특징을 나타내는 숫자만 담아요."""

    voice: np.ndarray

    def similarity(self, voice: np.ndarray) -> float:
        return float(self.voice @ voice)

    @classmethod
    def enroll(cls, speeches: list[Speech]) -> "VoiceProfile":
        voices = [
            speech.voice
            for speech in speeches
            if speech.voice is not None and speech.end - speech.start >= WINDOW * 2 // 3
        ]
        if len(voices) < ENROLL_WINDOWS:
            raise NightscribeError("말소리가 부족해요. 마이크를 확인하고 끝날 때까지 계속 읽어 주세요.")
        profile = cls(_unit(np.mean(voices, axis=0)))
        matching = sum(profile.similarity(voice) >= ENROLL_SIMILARITY for voice in voices)
        if matching < len(voices) * ENROLL_SHARE:
            raise NightscribeError("목소리가 고르지 않아요. 조용한 곳에서 혼자 다시 읽어 주세요.")
        return profile

    def save(self, path: Path) -> None:
        values = {"model": SPEAKER_MODEL.sha256, "voice": self.voice.tolist()}
        path.write_text(json.dumps(values), encoding="utf-8")
        path.chmod(0o600)

    @classmethod
    def load(cls, path: Path) -> "VoiceProfile":
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if values["model"] == SPEAKER_MODEL.sha256:
                return cls(_unit(np.array(values["voice"], dtype=np.float64)))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise NightscribeError(f"등록한 목소리를 읽을 수 없어요: {path} ({error})") from error
        raise NightscribeError("등록한 목소리가 없어요. nightscribe-recorder enroll을 먼저 실행해요.")


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)
