"""근무 시간 같은 설정과, 앱이 기억해야 하는 상태를 읽고 써요."""

import json
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path

from ..errors import NightscribeError

WEEKDAYS = "월화수목금토일"

DEFAULT_CONFIG = """\
# Nightscribe 녹음기 설정이에요. 저장하면 바로 반영돼요.

# 녹음할 요일
days = ["월", "화", "수", "목", "금", "토", "일"]

# 녹음할 시간. 점심시간을 빼려면 ["07:00-12:00", "13:00-22:00"]처럼 나눠 적어요.
hours = ["07:00-22:00"]

# 저장을 시작할 때 내 목소리로 볼 기준이에요. 남의 대화가 저장되면 올리고, 내 대화를 놓치면 내려요.
# 저장을 시작한 뒤에는 이보다 0.1 낮은 기준으로 대화가 이어지는지 봐요.
threshold = 0.65

# 이만큼(분) 말소리가 없으면 화면이 저절로 꺼질 수 있게 해요. 화면이 꺼지면 녹음도 멈춰요.
quiet_minutes = 15
"""


@dataclass(frozen=True)
class Config:
    days: frozenset[int]
    hours: tuple[tuple[time, time], ...]
    threshold: float
    quiet_minutes: float

    def is_work_time(self, now: datetime) -> bool:
        return now.weekday() in self.days and any(
            start <= now.time() < end for start, end in self.hours
        )


def load_config(path: Path) -> Config:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG, encoding="utf-8")
    try:
        values = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise NightscribeError(f"설정 파일을 읽을 수 없어요: {path} ({error})") from error

    defaults = tomllib.loads(DEFAULT_CONFIG)
    if unknown := values.keys() - defaults.keys():
        raise NightscribeError(f"설정 파일에 모르는 항목이 있어요: {', '.join(sorted(unknown))}")
    values = defaults | values

    days, hours, threshold = values["days"], values["hours"], values["threshold"]
    if not isinstance(days, list) or not all(day in list(WEEKDAYS) for day in days):
        raise NightscribeError('days는 ["월", "화"]처럼 적어요.')
    if not isinstance(hours, list):
        raise NightscribeError('hours는 ["09:00-18:00"]처럼 적어요.')
    if type(threshold) not in (int, float) or not 0 < threshold < 1:
        raise NightscribeError("threshold는 0과 1 사이의 숫자로 적어요.")
    quiet_minutes = values["quiet_minutes"]
    if type(quiet_minutes) not in (int, float) or not 1 <= quiet_minutes <= 24 * 60:
        raise NightscribeError("quiet_minutes는 1 이상의 분으로 적어요.")
    return Config(
        days=frozenset(WEEKDAYS.index(day) for day in days),
        hours=tuple(_parse_range(item) for item in hours),
        threshold=float(threshold),
        quiet_minutes=float(quiet_minutes),
    )


def _parse_range(text: object) -> tuple[time, time]:
    try:
        match = re.fullmatch(r"(\d{1,2}):(\d\d)-(\d{1,2}):(\d\d)", str(text).replace(" ", ""))
        numbers = [int(number) for number in match.groups()]
        start, end = time(*numbers[:2]), time(*numbers[2:])
    except (AttributeError, ValueError):
        raise NightscribeError(f'시간은 "09:00-18:00"처럼 적어요: {text}') from None
    if start >= end:
        raise NightscribeError(f"끝나는 시간이 시작하는 시간보다 늦어야 해요: {text}")
    return start, end


@dataclass
class State:
    """앱이 다시 켜져도 남아야 하는 것들이에요."""

    path: Path
    paused_on: str | None = None  # 일시정지한 날짜. 다음 날에는 저절로 풀려요
    not_headphones: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "State":
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            return cls(path, values["paused_on"], list(values["not_headphones"]))
        except FileNotFoundError:
            return cls(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise NightscribeError(f"상태 파일을 읽을 수 없어요: {path} ({error})") from error

    def save(self) -> None:
        values = {"paused_on": self.paused_on, "not_headphones": self.not_headphones}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)
