"""녹음기 명령줄: 목소리 등록, 확인, 설치, 실행."""

import argparse
import fcntl
import os
import sys

import numpy as np

from ..errors import NightscribeError
from . import HOME, RECORDINGS, SAMPLE_RATE
from .config import load_config
from .voice import SpeechAnalyzer, VoiceProfile, download_models

ENROLL_SECONDS = 40
CHECK_SECONDS = 10

PASSAGE = """\
  오늘은 제 목소리를 등록하고 있어요. 평소에 회의할 때처럼 편하게 읽을게요.
  아침에는 메일을 확인하고, 오전 회의에서 이번 주에 할 일을 정리했어요.
  점심을 먹고 나서는 동료와 새 기능의 일정에 대해 이야기했어요.
  개발은 다음 주 수요일까지 끝내고, 목요일에 함께 시험해 보기로 했어요.
  중간에 문제가 생기면 바로 알려 주고, 필요하면 일정을 다시 잡으면 돼요.
  저녁에는 오늘 나눈 이야기를 정리해서 내일 아침에 다시 볼 거예요.
  다 읽었는데 시간이 남으면 처음부터 다시 읽어요."""


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # 녹음과 목소리 정보는 이 Mac의 다른 사용자가 읽지 못하게 해요.
    os.umask(0o077)
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        HOME.chmod(0o700)
        args.action()
    except NightscribeError as error:
        print(f"오류: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def enroll() -> None:
    load_config(HOME / "config.toml")
    download_models(HOME / "models")
    print(f"\n평소 앉는 자리에서, 평소 목소리로 {ENROLL_SECONDS}초 동안 읽어 주세요.\n\n{PASSAGE}\n")
    input("준비되면 Enter를 눌러요. ")
    speeches = _listen(ENROLL_SECONDS)
    VoiceProfile.enroll(speeches).save(HOME / "voice.json")
    print("목소리를 등록했어요. 읽은 소리는 저장하지 않았어요.")


def check() -> None:
    config = load_config(HOME / "config.toml")
    profile = VoiceProfile.load(HOME / "voice.json")
    print(f"{CHECK_SECONDS}초 동안 말해 보세요. 이 소리는 저장하지 않아요.", flush=True)
    scores = [
        profile.similarity(speech.voice)
        for speech in _listen(CHECK_SECONDS)
        if speech.voice is not None
    ]
    if not scores:
        raise NightscribeError("1초보다 긴 말소리를 찾지 못했어요.")
    for score in scores:
        print(f"  닮은 정도 {score:.2f}: {'내 목소리' if score >= config.threshold else '다른 목소리'}")
    print(f"기준은 {config.threshold}이고, {HOME / 'config.toml'}에서 바꿀 수 있어요.")


def run() -> None:
    lock = open(HOME / "recorder.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise NightscribeError("녹음기가 이미 켜져 있어요. 메뉴 막대를 확인해요.") from None
    _require_mac()
    from . import menubar

    menubar.run(HOME)


def install() -> None:
    _require_mac()
    from . import install as installer

    # 앱이 켜지자마자 멈추지 않도록 필요한 것을 먼저 확인해요.
    load_config(HOME / "config.toml")
    VoiceProfile.load(HOME / "voice.json")
    installer.install(HOME)
    print(
        "설치했어요. 메뉴 막대에 녹음 상태가 나와요. 마이크 권한을 물으면 허용을 눌러요.\n"
        f"설정: {HOME / 'config.toml'}\n녹음: {RECORDINGS}"
    )


def uninstall() -> None:
    _require_mac()
    from . import install as installer

    installer.uninstall()
    print(f"앱과 자동 실행을 지웠어요. 녹음과 목소리 정보는 {HOME}에 그대로 있어요.")


def _listen(seconds: int):
    import sounddevice

    analyzer = SpeechAnalyzer(HOME / "models")
    try:
        audio = sounddevice.rec(
            seconds * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="int16"
        )
        sounddevice.wait()
    except sounddevice.PortAudioError as error:
        raise NightscribeError(f"마이크를 열 수 없어요: {error}") from error
    if not np.any(audio):
        raise NightscribeError(
            "마이크에서 소리가 들어오지 않아요. 시스템 설정 > 개인정보 보호 및 보안 > 마이크에서 "
            "터미널을 허용한 뒤 다시 실행해요."
        )
    return analyzer.add_audio(audio[:, 0]) + analyzer.finish()


def _require_mac() -> None:
    if sys.platform != "darwin":
        raise NightscribeError("이 명령은 Mac에서만 쓸 수 있어요.")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nightscribe-recorder", description="근무 시간에 내가 참여한 대화만 이 Mac에 저장해요."
    )
    commands = parser.add_subparsers(required=True, metavar="명령")
    for name, action, text in (
        ("enroll", enroll, "내 목소리를 등록해요. 처음 한 번 필요해요"),
        ("check", check, "지금 말하는 목소리가 나로 판별되는지 봐요"),
        ("install", install, "로그인하면 저절로 켜지게 하고 지금 바로 켜요"),
        ("uninstall", uninstall, "앱과 자동 실행을 지워요. 녹음은 남겨요"),
        ("run", run, "설치하지 않고 이 터미널에서 켜요"),
    ):
        commands.add_parser(name, help=text, description=text).set_defaults(action=action)
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
