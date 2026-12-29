"""로그인하면 저절로 켜지도록 Mac 앱과 launchd 작업을 만들어요."""

import json
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from ..errors import NightscribeError

LABEL = "com.github.jun1734.nightscribe.recorder"

# 마이크 권한은 앱 단위로 주어져요. 이 작은 앱이 파이썬을 자식으로 실행해서,
# 권한 창과 시스템 설정에 python 대신 Nightscribe가 나오게 해요.
LAUNCHER = """\
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <errno.h>
#include <unistd.h>

extern char **environ;
static pid_t child;

static void forward(int number) { if (child > 0) kill(child, number); }

int main(void) {
    char *arguments[] = {%s, NULL};
    if (posix_spawn(&child, arguments[0], NULL, NULL, arguments, environ)) return 1;
    signal(SIGTERM, forward);
    signal(SIGINT, forward);
    int status;
    while (waitpid(child, &status, 0) < 0) if (errno != EINTR) return 1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
"""


def app_path() -> Path:
    return Path.home() / "Applications" / "Nightscribe.app"


def agent_path(label: str) -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"


def install(home: Path) -> None:
    command = [sys.executable, "-m", "nightscribe.recorder.cli", "run"]
    build_app(
        app_path(),
        command,
        LABEL,
        "Nightscribe",
        {
            "NSMicrophoneUsageDescription": (
                "근무 시간에 내 목소리가 들리는 대화만 이 Mac에 저장해요. 소리는 밖으로 보내지 않아요."
            )
        },
    )
    start_agent(agent_path(LABEL), agent_settings(app_path(), home))


def uninstall() -> None:
    """앱과 자동 실행만 지워요. 녹음과 설정은 남겨요."""
    stop_agent(LABEL)
    agent_path(LABEL).unlink(missing_ok=True)
    shutil.rmtree(app_path(), ignore_errors=True)


def agent_settings(app: Path, home: Path) -> dict:
    log = str(home / "recorder.log")
    return {
        "Label": LABEL,
        "ProgramArguments": [str(app / "Contents" / "MacOS" / "Nightscribe")],
        "EnvironmentVariables": {"NIGHTSCRIBE_HOME": str(home), "PYTHONUTF8": "1"},
        "RunAtLoad": True,
        # 오류로 꺼지면 다시 켜고, 메뉴에서 종료하면 다음 로그인까지 꺼 둬요.
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 30,
        "ProcessType": "Interactive",
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }


def build_app(app: Path, command: list[str], label: str, name: str, permissions: dict) -> None:
    shutil.rmtree(app, ignore_errors=True)
    contents = app / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    info = {
        "CFBundleIdentifier": label,
        "CFBundleName": name,
        "CFBundleExecutable": "Nightscribe",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "0.1.0",
        "LSUIElement": True,
        **permissions,
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    arguments = ", ".join(json.dumps(part, ensure_ascii=False) for part in command)
    executable = str(contents / "MacOS" / "Nightscribe")
    _run("xcrun", "clang", "-O2", "-x", "c", "-o", executable, "-", input=LAUNCHER % arguments)
    _run("codesign", "--force", "--sign", "-", str(app))


def start_agent(path: Path, settings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(settings))
    stop_agent(settings["Label"])
    _run("launchctl", "bootstrap", f"gui/{os.getuid()}", str(path))


def stop_agent(label: str) -> None:
    subprocess.run(["launchctl", "bootout", "--wait", f"gui/{os.getuid()}/{label}"], capture_output=True)


def _run(*command: str, input: str | None = None) -> None:
    try:
        subprocess.run(command, input=input, text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        raise NightscribeError(f"{command[0]} 실행에 실패했어요: {error.stderr.strip()}") from error
    except FileNotFoundError as error:
        raise NightscribeError(f"{command[0]}이 없어요. xcode-select --install을 먼저 실행해요.") from error
