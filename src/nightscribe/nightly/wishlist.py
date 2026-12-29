"""날짜와 상관없이 계속 쌓이는 위시리스트 파일이에요.

사람이 직접 고치는 파일이라서, 있던 줄은 바꾸지 않고 새 줄만 끼워 넣어요.
"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..errors import NightscribeError

SECTIONS = {"todos": "할 일", "ideas": "해보고 싶은 것", "questions": "확인할 것"}
CANDIDATES = "새 후보"

TEMPLATE = f"""\
# 위시리스트

밤마다 새로 찾은 것이 "{CANDIDATES}"에 들어와요. 남길 것은 아래 칸으로 옮기고, 필요 없는 것은 지우고, 끝낸 것은 체크해요.

## {CANDIDATES}

## 할 일

## 해보고 싶은 것

## 확인할 것
"""

_ITEM = re.compile(r"[-*+] \[([ xX])\] +(.+)")
_TAG = re.compile(rf"\((?:{'|'.join(SECTIONS.values())})\) *")
QUOTE_CHARS = 120
# 겹치는지 모델에 물어볼 항목 수예요. 글자가 많이 겹치는 것부터 골라요.
MAX_COMPARED = 10


@dataclass(frozen=True)
class Found:
    """녹음에서 찾은 항목 하나. source는 녹음 시각과 원문 한 줄이에요."""

    kind: str
    text: str
    source: str


def source_line(when: str, quote: str) -> str:
    if len(quote) > QUOTE_CHARS:
        quote = quote[:QUOTE_CHARS] + "…"
    return f"{when} “{quote}”" if quote else f"{when} (원문 줄을 찾지 못했어요)"


def add_to_wishlist(
    path: Path, found: list[Found], find_same: Callable[[str, list[str]], int | None]
) -> None:
    """겹치는 항목에는 근거만 더하고, 새 항목은 후보에 넣어요."""
    for _ in range(3):
        before = _read(path)
        lines = (TEMPLATE if before is None else before).splitlines()
        for item in found:
            _add(lines, item, find_same)
        # 겹치는 항목을 찾는 동안 사람이 파일을 고쳤으면 고친 파일로 다시 해요.
        if _read(path) == before:
            write_file(path, "\n".join(lines) + "\n")
            return
    raise NightscribeError(f"위시리스트가 계속 바뀌고 있어서 쓰지 못했어요: {path}")


def _add(lines: list[str], item: Found, find_same) -> None:
    source = f"  - {item.source}"
    if source in lines and item.text in [text for _, text in _open_items(lines)]:
        return
    items = _open_items(lines)
    position = _find(item.text, items, find_same)
    if position is None:
        end = _candidates_end(lines)
        lines[end:end] = [f"- [ ] ({SECTIONS[item.kind]}) {item.text}", source]
        return
    end = position + 1
    while end < len(lines) and lines[end].startswith((" ", "\t")) and lines[end].strip():
        end += 1
    if source not in lines[position:end]:
        lines.insert(end, source)


def _open_items(lines: list[str]) -> list[tuple[int, str]]:
    """아직 체크하지 않은 항목이에요. 끝낸 일이 다시 나오면 새 일로 봐요."""
    items = []
    for number, line in enumerate(lines):
        match = _ITEM.fullmatch(line.rstrip())
        if match and match[1] == " ":
            items.append((number, _TAG.sub("", match[2], count=1)))
    return items


def _find(text: str, items: list[tuple[int, str]], find_same) -> int | None:
    pairs = _pairs(text)
    similar = []
    for position, other in items:
        if _squash(other) == _squash(text):
            return position
        others = _pairs(other)
        score = 2 * len(pairs & others) / ((len(pairs) + len(others)) or 1)
        if score >= 0.2:
            similar.append((score, position, other))
    similar = sorted(similar, reverse=True)[:MAX_COMPARED]
    if not similar:
        return None
    same = find_same(text, [other for _, _, other in similar])
    return None if same is None else similar[same][1]


def _squash(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def _pairs(text: str) -> set[str]:
    squashed = _squash(text)
    return {squashed[index : index + 2] for index in range(len(squashed) - 1)}


def _candidates_end(lines: list[str]) -> int:
    """후보 칸의 마지막 항목 다음 자리예요. 칸을 지웠으면 맨 끝에 다시 만들어요."""
    heading = f"## {CANDIDATES}"
    stripped = [line.rstrip() for line in lines]
    if heading not in stripped:
        lines += ["", heading, ""]
        return len(lines)
    start = stripped.index(heading) + 1
    end = start
    while end < len(lines) and not re.match(r"#{1,2} ", lines[end]):
        end += 1
    if not any(stripped[start:end]):
        # 빈 칸이면 제목과 항목, 항목과 다음 제목 사이를 한 줄씩 띄워요.
        lines[start:end] = ["", ""]
        return start + 1
    while not lines[end - 1].strip():
        end -= 1
    return end


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise NightscribeError(f"파일을 읽을 수 없어요: {path} ({error})") from error


def write_file(path: Path, text: str) -> None:
    """쓰다가 꺼져도 있던 파일이 깨지지 않게 해요."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except OSError as error:
        raise NightscribeError(f"파일을 쓸 수 없어요: {path} ({error})") from error
