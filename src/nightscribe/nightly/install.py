"""평일 밤마다 저절로 돌도록 Mac 앱과 launchd 작업, 깨우기 예약을 만들어요."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..errors import NightscribeError
from ..recorder.install import agent_path, build_app, start_agent, stop_agent

LABEL = "com.github.jun1734.nightscribe.nightly"
HOUR, MINUTE = 22, 30
WAKE = ["wakeorpoweron", "MTWRF", f"{HOUR}:{MINUTE}:00"]
CHECK_SECONDS = 180


def app_path() -> Path:
    return Path.home() / "Applications" / "Nightscribe Memo.app"


def install(home: Path, memo_dir: Path) -> None:
    command = [sys.executable, "-m", "nightscribe.nightly.cli", "run", "--memo-dir", str(memo_dir)]
    usage = "하루 메모와 위시리스트를 이 폴더에 저장해요. 밖으로 보내지 않아요."
    build_app(
        app_path(), command, LABEL, "Nightscribe Memo", {"NSDocumentsFolderUsageDescription": usage}
    )
    # 문서 폴더 권한은 이 앱이 처음 쓸 때 물어요. 밤에 묻고 멈춰 있지 않도록 지금 한 번 써 봐요.
    result = home / "nightly-check.txt"
    result.unlink(missing_ok=True)
    start_agent(agent_path(LABEL), agent_settings(app_path(), home, check=result))
    print("문서 폴더를 써도 되는지 물으면 허용을 눌러요.", flush=True)
    answer = _wait_for(result)
    result.unlink(missing_ok=True)
    if answer != "ok":
        uninstall()
        raise NightscribeError(
            f"메모 폴더에 쓰지 못해서 설치하지 않았어요: {answer or '시간 안에 답이 없었어요.'} "
            "시스템 설정 > 개인정보 보호 및 보안 > 파일 및 폴더에서 Nightscribe Memo를 허용한 뒤 다시 해요."
        )
    start_agent(agent_path(LABEL), agent_settings(app_path(), home))


def uninstall() -> None:
    """앱과 예약만 지워요. 메모와 일지는 남겨요."""
    stop_agent(LABEL)
    agent_path(LABEL).unlink(missing_ok=True)
    shutil.rmtree(app_path(), ignore_errors=True)


def schedule_wake() -> None:
    """잠든 Mac을 깨우는 예약은 관리자 암호가 필요해요."""
    manual = f"sudo pmset repeat {' '.join(WAKE)}"
    current = subprocess.run(["pmset", "-g", "sched"], capture_output=True, text=True).stdout
    if "Repeating power events" in current:
        # 반복 예약은 하나뿐이라서, 다른 예약이 있으면 덮어쓰지 않아요.
        print(f"반복 깨우기 예약이 이미 있어서 그대로 뒀어요. 바꾸려면 직접 실행해요: {manual}")
        return
    print("평일 밤에 Mac을 깨우도록 예약해요. 이 Mac의 암호를 물어요.", flush=True)
    if subprocess.run(["sudo", "pmset", "repeat", *WAKE]).returncode:
        print(f"깨우기를 예약하지 못했어요. Mac이 잠들어 있으면 다음에 깰 때 돌아요. 직접 하려면: {manual}")


def agent_settings(app: Path, home: Path, check: Path | None = None) -> dict:
    log = str(home / "nightly.log")
    environment = {"NIGHTSCRIBE_HOME": str(home), "PYTHONUTF8": "1"}
    settings = {
        "Label": LABEL,
        "ProgramArguments": [str(app / "Contents" / "MacOS" / "Nightscribe")],
        "EnvironmentVariables": environment,
        "Nice": 10,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }
    if check:
        environment["NIGHTSCRIBE_CHECK"] = str(check)
        return settings | {"RunAtLoad": True}
    return settings | {
        "StartCalendarInterval": [
            {"Weekday": weekday, "Hour": HOUR, "Minute": MINUTE} for weekday in range(1, 6)
        ]
    }


def _wait_for(path: Path) -> str | None:
    for _ in range(CHECK_SECONDS):
        if path.exists() and (text := path.read_text(encoding="utf-8")):
            return text
        time.sleep(1)
    return None
