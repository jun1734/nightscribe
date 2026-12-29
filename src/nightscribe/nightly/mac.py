"""밤 작업에 필요한 macOS 기능: 동기화 확인, 잠자기 막기, 알림, Ollama 켜기."""

import json
import os
import subprocess
import time
from pathlib import Path

from .. import summarize
from ..errors import NightscribeError


def check_not_synced(folder: Path) -> None:
    """메모가 컴퓨터 밖으로 나가는 폴더면 멈춰요."""
    home = Path.home().resolve()
    folder = folder.expanduser().resolve()
    synced = any(
        folder.is_relative_to(home / "Library" / name) for name in ("Mobile Documents", "CloudStorage")
    )
    for name, key in (("Documents", "FXICloudDriveDocuments"), ("Desktop", "FXICloudDriveDesktop")):
        if folder.is_relative_to(home / name):
            result = subprocess.run(
                ["defaults", "read", "com.apple.finder", key], capture_output=True, text=True
            )
            synced = synced or result.stdout.strip() == "1"
    if synced:
        raise NightscribeError(
            f"{folder}는 iCloud 같은 곳으로 동기화되는 폴더라서 메모를 저장하지 않았어요. "
            "동기화를 끄거나 다른 폴더를 골라 주세요."
        )


def stay_awake() -> None:
    """이 작업이 끝날 때까지 Mac이 잠들지 않게 해요. 화면은 꺼져도 돼요."""
    subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])


def notify(message: str) -> None:
    script = f"display notification {json.dumps(message, ensure_ascii=False)} with title \"Nightscribe\""
    subprocess.run(["osascript", "-e", script], capture_output=True)


def start_ollama(model: str) -> None:
    """Ollama가 꺼져 있으면 켜고, 요약 모델을 쓸 수 있을 때까지 기다려요."""
    if _ollama_is_on():
        return
    subprocess.run(["open", "-gja", "Ollama"], capture_output=True)
    for _ in range(30):
        time.sleep(2)
        if _ollama_is_on():
            return
    summarize.check_model(model)


def _ollama_is_on() -> bool:
    try:
        with summarize._opener.open(summarize.OLLAMA_URL + "/api/version", timeout=5):
            return True
    except OSError:
        return False
