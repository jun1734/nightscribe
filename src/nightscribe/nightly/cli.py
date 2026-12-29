"""밤 작업 명령줄: 설치, 제거, 지금 실행."""

import argparse
import fcntl
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

from .. import summarize, transcribe
from ..cli import DEFAULT_LLM_MODEL, DEFAULT_STT_MODEL
from ..errors import NightscribeError
from ..recorder import HOME
from . import mac
from .job import Job
from .wishlist import write_file

MEMO = Path.home() / "Documents" / "memo"
IS_MAC = sys.platform == "darwin"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # 전사문은 이 Mac의 다른 사용자가 읽지 못하게 해요.
    os.umask(0o077)
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        HOME.chmod(0o700)
        return args.action(args)
    except NightscribeError as error:
        print(f"오류: {error}", file=sys.stderr, flush=True)
        if args.action is run and IS_MAC:
            mac.notify(f"밤 작업을 하지 못했어요. {error}")
        return 1
    except Exception:
        # 예상하지 못한 오류로 꺼져도 아침에 알 수 있게 해요.
        traceback.print_exc()
        if args.action is run and IS_MAC:
            mac.notify(f"밤 작업이 갑자기 멈췄어요. 기록: {HOME / 'nightly.log'}")
        return 1


def run(args: argparse.Namespace) -> int:
    if check := os.environ.get("NIGHTSCRIBE_CHECK"):
        return _check(args.memo_dir, Path(check))
    print(f"--- {datetime.now():%Y-%m-%d %H:%M} 밤 작업", flush=True)
    lock = open(HOME / "nightly.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise NightscribeError("밤 작업이 이미 돌고 있어요.") from None
    if IS_MAC:
        mac.check_not_synced(args.memo_dir)
        mac.stay_awake()
        mac.start_ollama(args.llm_model)
    job = Job(HOME, args.memo_dir, args.stt_model, args.llm_model)
    if job.run():
        return 0
    if IS_MAC:
        mac.notify(f"밤 작업에서 문제가 {len(job.warnings)}개 있었어요. 기록: {HOME / 'nightly.log'}")
    return 1


def install(args: argparse.Namespace) -> int:
    from . import install as installer

    _require_mac()
    mac.check_not_synced(args.memo_dir)
    # 밤에 처음으로 모델을 받다가 실패하지 않도록 필요한 것을 먼저 확인해요.
    mac.start_ollama(DEFAULT_LLM_MODEL)
    summarize.check_model(DEFAULT_LLM_MODEL)
    transcribe.load_model(DEFAULT_STT_MODEL)
    installer.install(HOME, args.memo_dir)
    installer.schedule_wake()
    print(f"설치했어요. 평일 {installer.HOUR}:{installer.MINUTE}에 돌고, 메모는 {args.memo_dir}에 생겨요.")
    return 0


def uninstall(args: argparse.Namespace) -> int:
    from . import install as installer

    _require_mac()
    installer.uninstall()
    print("예약을 지웠어요. 메모와 일지는 그대로 있어요.\n깨우기도 끄려면: sudo pmset repeat cancel")
    return 0


def _check(memo_dir: Path, result: Path) -> int:
    probe = memo_dir / ".nightscribe-check"
    try:
        write_file(probe, "확인")
        list(memo_dir.iterdir())
        probe.unlink()
        answer = "ok"
    except (NightscribeError, OSError) as error:
        answer = str(error)
    write_file(result, answer)
    return 0


def _require_mac() -> None:
    if not IS_MAC:
        raise NightscribeError("이 명령은 Mac에서만 쓸 수 있어요.")


def _folder(text: str) -> Path:
    return Path(text).expanduser().absolute()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nightscribe-nightly", description="밤마다 녹음을 전사하고 요약해서 메모와 위시리스트를 만들어요."
    )
    commands = parser.add_subparsers(required=True, metavar="명령")
    for name, action, text in (
        ("install", install, "평일 밤마다 저절로 돌게 해요"),
        ("uninstall", uninstall, "예약을 지워요. 메모는 남겨요"),
        ("run", run, "지금 바로 한 번 돌려요"),
    ):
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(action=action)
        if action is not uninstall:
            command.add_argument(
                "--memo-dir", type=_folder, default=MEMO, help="메모를 저장할 폴더 (기본값: %(default)s)"
            )
        if action is run:
            command.add_argument("--stt-model", default=DEFAULT_STT_MODEL, help="Whisper 모델 (기본값: %(default)s)")
            command.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="Ollama 모델 (기본값: %(default)s)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
