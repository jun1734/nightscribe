import time
import wave
from datetime import datetime, timedelta

import numpy as np
import pytest

from nightscribe import transcribe
from nightscribe.errors import NightscribeError
from nightscribe.recorder import SAMPLE_RATE
from nightscribe.recorder import service as service_module
from nightscribe.recorder.config import DEFAULT_CONFIG, State, load_config
from nightscribe.recorder.conversation import ConversationSaver, recover_unfinished
from nightscribe.recorder.install import agent_settings
from nightscribe.recorder.mac import OutputDevice, is_headphones
from nightscribe.recorder.service import Recorder, Status, Surroundings
from nightscribe.recorder.voice import Speech, VoiceProfile, windows

STARTED = datetime(2026, 1, 5, 9, 0).astimezone()
ME = np.array([1.0, 0.0])
OTHER = np.array([0.0, 1.0])
QUITE_ME = np.array([0.6, 0.8])  # 닮은 정도 0.6. 시작하기에는 모자라고 이어 가기에는 충분해요


class Talk:
    """1초 단위로 대화를 흘려보내요. 소리 값은 그 순간의 초라서, 무엇이 저장됐는지 알 수 있어요."""

    def __init__(self, folder):
        self.folder = folder
        self.saver = ConversationSaver(folder, STARTED)
        self.now = 0

    def run(self, seconds, mine=None):
        for _ in range(seconds):
            self.saver.add_audio(np.full(SAMPLE_RATE, self.now, dtype=np.int16))
            self.now += 1
            if mine is not None:
                end = self.now * SAMPLE_RATE
                self.saver.add_speech(end - SAMPLE_RATE, end, mine)

    def saved(self):
        return {path.name: seconds_in(path) for path in sorted(self.folder.glob("*.wav"))}


def seconds_in(path):
    with wave.open(str(path)) as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16)
    return samples[0], samples[-1]


@pytest.fixture
def talk(tmp_path):
    return Talk(tmp_path)


def test_conversation_without_me_never_reaches_disk(talk):
    talk.run(600, mine=False)
    talk.saver.close()
    assert list(talk.folder.iterdir()) == []


def test_one_match_is_not_enough_to_start(talk):
    talk.run(1, mine=True)
    talk.run(61, mine=False)
    talk.run(1, mine=True)
    assert not talk.saver.saving


def test_conversation_is_saved_with_what_led_to_it(talk):
    talk.run(100, mine=False)
    talk.run(10, mine=True)
    talk.run(400)
    # 두 번째로 내 말이 들린 102초에서 60초 앞부터, 내 마지막 말(110초) 뒤 60초까지예요.
    assert talk.saved() == {"2026-01-05 09-00-42.wav": (42, 169)}
    info = transcribe.read_recording_info(next(talk.folder.glob("*.wav")))
    assert info.recorded_at == STARTED + timedelta(seconds=42)


def test_silence_before_the_conversation_is_left_out(talk):
    talk.run(50)
    talk.run(5, mine=True)
    talk.saver.close()
    assert talk.saved() == {"2026-01-05 09-00-49.wav": (49, 54)}


def test_nothing_beyond_a_minute_after_me_touches_disk_until_i_return(talk):
    talk.run(10, mine=True)
    talk.run(150, mine=False)
    (unfinished,) = talk.folder.iterdir()
    assert seconds_in(unfinished) == (0, 69)
    talk.run(1, mine=True)
    talk.saver.close()
    assert list(talk.saved().values()) == [(0, 160)]


def test_two_conversations_become_two_files(talk):
    talk.run(5, mine=True)
    talk.run(300)
    talk.run(5, mine=True)
    talk.saver.close()
    assert list(talk.saved().values()) == [(0, 64), (304, 309)]


def test_discard_leaves_no_file(talk):
    talk.run(5, mine=True)
    talk.saver.discard()
    assert list(talk.folder.iterdir()) == []


def test_recording_survives_a_crash(talk):
    talk.run(5, mine=True)
    recover_unfinished(talk.folder)
    assert talk.saved() == {"2026-01-05 09-00-00.wav": (0, 4)}


# --- 설정 ---


def at(text):
    return datetime.fromisoformat(text).astimezone()


def test_work_time(tmp_path):
    path = tmp_path / "config.toml"
    default = load_config(path)
    assert default.is_work_time(at("2026-01-05T07:00"))  # 월요일
    assert not default.is_work_time(at("2026-01-05T22:00"))
    assert default.is_work_time(at("2026-01-04T10:00"))  # 일요일
    path.write_text('days = ["월"]\nhours = ["09:00-12:00", "13:00-18:00"]', encoding="utf-8")
    config = load_config(path)
    assert not config.is_work_time(at("2026-01-05T08:59"))
    assert not config.is_work_time(at("2026-01-05T12:30"))
    assert config.is_work_time(at("2026-01-05T17:59"))
    assert not config.is_work_time(at("2026-01-05T18:00"))
    assert not config.is_work_time(at("2026-01-04T10:00"))  # 일요일


@pytest.mark.parametrize(
    "text",
    ['hours = ["18:00-09:00"]', 'hours = ["9시"]', 'hours = "09:00-18:00"', 'days = ["mon"]',
     "threshold = 60", "quiet_minutes = 0", "treshold = 0.5", "hours = ["],
)  # fmt: skip
def test_bad_config_is_explained(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(NightscribeError):
        load_config(path)


# --- 녹음기 ---


class FakeAnalyzer:
    """소리의 첫 값이 1이면 내 목소리, 2면 남의 목소리, 3이면 애매한 목소리, 5면 말소리가 아닌 소리로 봐요."""

    def __init__(self):
        self.position = 0

    def add_audio(self, samples):
        start, self.position = self.position, self.position + len(samples)
        if samples[0] == 9:
            raise RuntimeError("판별 실패")
        if samples[0] == 5:
            return []
        voice = {1: ME, 2: OTHER, 3: QUITE_ME}.get(int(samples[0]))
        return [Speech(start, self.position, voice)]

    def finish(self):
        return []


class FakeMicrophone:
    def __init__(self):
        self.feed = None
        self.opened = 0

    def open(self, feed):
        self.feed = feed
        self.opened += 1
        return self

    def close(self):
        self.feed = None

    def hear(self, value, seconds=1):
        for _ in range(seconds):
            self.feed(np.full(SAMPLE_RATE, value, dtype=np.int16))


class Desk:
    def __init__(self, home):
        self.home = home
        self.microphone = FakeMicrophone()
        self.now = at("2026-01-05T10:00")
        self.locked, self.device = False, 1
        VoiceProfile(ME).save(home / "voice.json")
        self.recorder = self.start()

    def start(self):
        return Recorder(self.home, self.microphone.open, FakeAnalyzer)

    def update(self):
        self.now += timedelta(seconds=1)
        return self.recorder.update(Surroundings(self.now, self.locked, self.device))

    def update_until(self, status):
        deadline = time.monotonic() + 5
        while self.update() is not status:
            assert time.monotonic() < deadline, self.recorder.status
            time.sleep(0.01)

    def files(self):
        return sorted(path.name[0] for path in (self.home / "recordings").iterdir())


@pytest.fixture
def desk(tmp_path):
    desk = Desk(tmp_path)
    yield desk
    desk.recorder.close()


def test_my_conversation_is_saved_and_others_are_not(desk):
    assert desk.update() is Status.LISTENING
    desk.microphone.hear(2, seconds=30)
    desk.microphone.hear(1, seconds=3)
    desk.update_until(Status.SAVING)
    desk.recorder.close()
    assert desk.files() == ["2"]


def test_uncertain_voice_continues_a_conversation_but_never_starts_one(desk):
    desk.update()
    desk.microphone.hear(3, seconds=30)
    time.sleep(0.1)
    assert desk.update() is Status.LISTENING
    desk.microphone.hear(1, seconds=2)
    for _ in range(3):
        desk.microphone.hear(2, seconds=100)
        desk.microphone.hear(3)
    desk.recorder.close()
    (path,) = (desk.home / "recordings").iterdir()
    assert transcribe.read_recording_info(path).duration == 30 + 2 + 303


@pytest.mark.parametrize("change", ["lock", "evening", "pause"])
def test_microphone_closes_when_it_should_not_listen(desk, change):
    desk.update()
    desk.microphone.hear(1, seconds=3)
    if change == "lock":
        desk.locked, expected = True, Status.LOCKED
    elif change == "evening":
        desk.now, expected = at("2026-01-05T22:00"), Status.OFF_HOURS
    else:
        desk.recorder.pause(desk.now)
        expected = Status.PAUSED
    assert desk.update() is expected
    assert desk.microphone.feed is None
    assert desk.files() == ["2"]


def test_pause_survives_restart_and_ends_the_next_day(desk):
    desk.recorder.pause(desk.now)
    desk.recorder = desk.start()
    assert desk.update() is Status.PAUSED
    desk.now = at("2026-01-06T10:00")
    assert desk.update() is Status.LISTENING
    desk.recorder.pause(desk.now)
    desk.recorder.resume()
    assert desk.update() is Status.LISTENING


def test_discard_and_pause_deletes_the_conversation(desk):
    desk.update()
    desk.microphone.hear(1, seconds=3)
    desk.update_until(Status.SAVING)
    desk.recorder.pause(desk.now, discard=True)
    assert desk.files() == []
    assert desk.update() is Status.PAUSED


def test_silent_microphone_is_reported_and_retried(desk, monkeypatch):
    monkeypatch.setattr(service_module, "STALLED_SECONDS", 0.05)
    monkeypatch.setattr(service_module, "RETRY_SECONDS", 0.05)
    desk.update()
    desk.microphone.hear(0)  # 권한이 없으면 macOS는 0만 보내요
    time.sleep(0.1)
    assert desk.update() is Status.PROBLEM
    assert "마이크" in desk.recorder.problem
    time.sleep(0.1)
    desk.update()
    assert desk.microphone.opened == 2


def test_processing_failure_is_visible(desk):
    desk.update()
    desk.microphone.hear(9)
    desk.update_until(Status.PROBLEM)
    assert "판별 실패" in desk.recorder.problem


@pytest.mark.parametrize("change", ["device", "sleep"])
def test_microphone_reopens(desk, change):
    desk.update()
    if change == "device":
        desk.device = 2
    else:
        desk.now += timedelta(minutes=5)
    assert desk.update() is Status.LISTENING
    assert desk.microphone.opened == 2


def test_config_change_applies_without_restart(desk):
    path = desk.recorder.config_path
    desk.update()

    def edit(text, mtime):
        import os

        path.write_text(text, encoding="utf-8")
        os.utime(path, (mtime, mtime))

    edit("hours = [", 1)
    assert desk.update() is Status.LISTENING
    assert desk.recorder.config_error
    edit(DEFAULT_CONFIG.replace("07:00-22:00", "13:00-22:00"), 2)
    assert desk.update() is Status.OFF_HOURS
    assert desk.recorder.config_error is None


def test_new_enrollment_applies_without_restart(desk):
    import os

    desk.update()
    path = desk.home / "voice.json"
    VoiceProfile(OTHER).save(path)
    os.utime(path, (1, 1))
    desk.update()
    desk.microphone.hear(1, seconds=3)  # 이전 목소리
    time.sleep(0.1)
    assert desk.update() is Status.LISTENING
    desk.microphone.hear(2, seconds=3)  # 새로 등록한 목소리
    desk.update_until(Status.SAVING)
    path.write_text("{", encoding="utf-8")
    assert desk.update() is Status.SAVING


def test_display_stays_on_until_speech_stops(desk, monkeypatch):
    clock = [time.monotonic()]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])

    def later(minutes, heard):
        clock[0] += minutes * 60
        desk.microphone.hear(heard)
        # 뒤에서 처리하는 스레드가 따라올 때까지 기다려요.
        time.sleep(0.1)
        desk.update()
        return desk.recorder.needs_display

    desk.update()
    assert desk.recorder.needs_display
    assert later(14, heard=2)  # 남의 말소리도 말소리예요
    assert later(14, heard=5)  # 말소리가 아닌 소리
    assert not later(2, heard=5)
    assert later(1, heard=1)

    desk.locked = True
    clock[0] += 3600
    desk.update()
    assert not desk.recorder.needs_display
    desk.locked = False
    desk.update()
    assert desk.recorder.needs_display


def test_recorder_needs_an_enrolled_voice(tmp_path):
    with pytest.raises(NightscribeError, match="enroll"):
        Recorder(tmp_path, None, FakeAnalyzer)


# --- 목소리 ---


def test_windows_cover_speech_without_short_tails():
    second = SAMPLE_RATE
    assert windows(second // 2) == [(0, second // 2)]
    assert windows(int(6.5 * second)) == [(0, 3 * second), (3 * second, int(6.5 * second))]
    assert windows(7 * second)[-1] == (6 * second, 7 * second)


def speeches(voices, seconds=3):
    return [Speech(0, seconds * SAMPLE_RATE, voice) for voice in voices]


def test_enroll_and_reload(tmp_path):
    profile = VoiceProfile.enroll(speeches([ME] * 5))
    profile.save(tmp_path / "voice.json")
    loaded = VoiceProfile.load(tmp_path / "voice.json")
    assert loaded.similarity(ME) == pytest.approx(1)
    assert loaded.similarity(OTHER) == pytest.approx(0)


@pytest.mark.parametrize(
    "given, message",
    [
        (speeches([ME] * 4), "부족"),
        (speeches([ME] * 9, seconds=1), "부족"),
        (speeches([ME, ME, ME, ME, OTHER, OTHER]), "고르지"),
    ],
)
def test_poor_enrollment_is_refused(given, message):
    with pytest.raises(NightscribeError, match=message):
        VoiceProfile.enroll(given)


# --- 헤드폰과 설치 ---


def output(**changes):
    values = dict(
        uid="x", name="x", transport="bltn", source="ispk", terminals=frozenset(), plugged_in=True
    )
    return OutputDevice(**(values | changes))


@pytest.mark.parametrize(
    "device, expected",
    [
        (output(), False),
        (output(source="hdpn"), True),
        (output(source="hdpn", plugged_in=False), False),
        (output(transport="blue", source=""), True),
        (output(transport="usb ", source="", terminals=frozenset({0x0302})), True),
        (output(transport="usb ", source="", terminals=frozenset({0x0301})), False),
        (output(transport="hdmi", source=""), False),
    ],
)
def test_headphones(device, expected):
    assert is_headphones(device) is expected


def test_state_round_trip(tmp_path):
    state = State.load(tmp_path / "state.json")
    state.not_headphones.append("스피커")
    state.save()
    assert State.load(tmp_path / "state.json") == state


def test_app_restarts_only_after_a_crash(tmp_path):
    settings = agent_settings(tmp_path / "Nightscribe.app", tmp_path)
    assert settings["RunAtLoad"]
    assert settings["KeepAlive"] == {"SuccessfulExit": False}
