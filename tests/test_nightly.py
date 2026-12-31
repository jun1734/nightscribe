import json
import os
import wave
from datetime import datetime
from pathlib import Path

import pytest

from nightscribe import summarize, transcribe
from nightscribe.errors import NightscribeError
from nightscribe.nightly import cli
from nightscribe.nightly.install import agent_settings
from nightscribe.nightly.job import Job
from nightscribe.nightly.wishlist import Found, add_to_wishlist, source_line
from nightscribe.transcribe import Segment

SPEECH = [Segment(0.0, "안녕하세요."), Segment(125.0, "제가 견적서를 보낼게요.")]


def notes(*todos, summary="요약", ideas=()):
    return {
        "summary": summary,
        "decisions": [],
        "todos": [{"text": text, "time": "00:02:05"} for text in todos],
        "ideas": [{"text": text, "time": ""} for text in ideas],
        "questions": [],
    }


@pytest.fixture
def night(ollama, tmp_path, monkeypatch):
    """음성 인식만 고정된 결과로 바꾸고 나머지는 실제로 실행해요."""

    class Night:
        home, memo = tmp_path / "home", tmp_path / "memo"
        transcribed: list[str] = []
        speech: dict = {}

        def record(self, name, recorded_at):
            path = self.home / "recordings" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(b"\0\0" * 16000)
            timestamp = datetime.fromisoformat(recorded_at).timestamp()
            os.utime(path, (timestamp, timestamp))

        def run(self, *replies):
            ollama.replies = [
                (200, json.dumps(reply, ensure_ascii=False), "stop") if isinstance(reply, dict) else reply
                for reply in replies
            ]
            result = Job(self.home, self.memo, "stt", "llm").run()
            assert ollama.replies == []
            return result

        def read(self, name):
            return (self.memo / name).read_text(encoding="utf-8")

    def fake_transcribe(model, path, language):
        night.transcribed.append(path.name)
        result = night.speech.get(path.name, SPEECH)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(transcribe, "load_model", lambda name: None)
    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    for name in ("check_model", "summarize", "merge_summaries", "find_same"):
        monkeypatch.setattr(getattr(summarize, name), "__defaults__", (ollama.url,))
    night = Night()
    night.transcribed, night.speech = [], {}
    return night


BROKEN = (500, "", "stop")


def test_night_writes_memo_and_wishlist(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes("견적서 보내기", ideas=["새 도구 써 보기"]))
    memo = night.read("2026-01-05.md")
    assert "## 할 일\n\n- [ ] 견적서 보내기" in memo
    # 메모 폴더에는 전사문을 넣지 않고, 일지에만 남겨요.
    assert "안녕하세요" not in memo
    assert "안녕하세요" in (night.home / "journals" / "2026-01-05.md").read_text(encoding="utf-8")
    assert (
        "## 새 후보\n\n"
        "- [ ] (할 일) 견적서 보내기\n"
        "  - 2026-01-05 14:02 “제가 견적서를 보낼게요.”\n"
        "- [ ] (해보고 싶은 것) 새 도구 써 보기\n"
        "  - 2026-01-05 14:00 (원문 줄을 찾지 못했어요)\n"
        "\n## 할 일\n"
    ) in night.read("위시리스트.md")


def test_finished_recordings_are_not_repeated(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes("견적서 보내기"))
    (night.memo / "위시리스트.md").write_text("비웠어요\n", encoding="utf-8")
    assert night.run()
    assert night.transcribed == ["a.wav"]
    assert night.read("위시리스트.md") == "비웠어요\n"


def test_late_recording_only_adds_its_own_items(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes("견적서 보내기"))
    (night.memo / "위시리스트.md").write_text("", encoding="utf-8")
    night.record("b.wav", "2026-01-05T16:00")
    assert night.run(notes("회의실 예약하기"), {"summary": "하루"})
    assert night.transcribed == ["a.wav", "b.wav"]
    assert "견적서 보내기" not in night.read("위시리스트.md")
    assert "회의실 예약하기" in night.read("위시리스트.md")
    assert "견적서 보내기" in night.read("2026-01-05.md") and "하루" in night.read("2026-01-05.md")


def test_failed_summary_is_retried_without_transcribing_again(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert not night.run(BROKEN)
    assert "문제가 있었어요" in night.read("2026-01-05.md")
    assert night.run(notes("견적서 보내기"))
    assert night.transcribed == ["a.wav"]
    assert "문제가 있었어요" not in night.read("2026-01-05.md")
    assert "견적서 보내기" in night.read("위시리스트.md")


def test_hopeless_recording_is_given_up(night):
    night.record("a.wav", "2026-01-05T14:00")
    night.speech = {"a.wav": NightscribeError("끊겼어요")}
    for _ in range(3):
        assert not night.run()
    assert night.run()
    assert len(night.transcribed) == 3


@pytest.mark.parametrize("failure", [(200, "", "cut"), RuntimeError("이상해요")])
def test_one_recording_never_blocks_the_others(night, failure):
    night.record("a.wav", "2026-01-05T14:00")
    night.record("b.wav", "2026-01-06T14:00")
    replies = [failure] if isinstance(failure, tuple) else []
    if not replies:
        night.speech = {"a.wav": failure}
    assert not night.run(*replies, notes("회의실 예약하기"))
    assert "회의실 예약하기" in night.read("2026-01-06.md")
    assert "문제가 있었어요" in night.read("2026-01-05.md")
    for _ in range(2):
        assert not night.run(*replies)
    assert night.run()


def test_crash_while_processing_counts_as_a_try(night):
    night.record("a.wav", "2026-01-05T14:00")
    night.speech = {"a.wav": KeyboardInterrupt()}
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            night.run()
    night.run()
    assert len(night.transcribed) == 3
    assert "갑자기 멈췄어요" in night.read("2026-01-05.md")


def test_retried_part_only_adds_its_own_items(night):
    night.record("a.wav", "2026-01-05T14:00")
    night.speech = {"a.wav": [Segment(0, "말" * 3000), Segment(9, "글" * 3000)]}
    assert not night.run(notes("견적서 보내기"), BROKEN)
    assert "견적서 보내기" in night.read("위시리스트.md")
    assert "2구간 중 1구간" in night.read("2026-01-05.md")
    (night.memo / "위시리스트.md").write_text("", encoding="utf-8")
    assert night.run(notes("회의실 예약하기"), {"summary": "하루"})
    assert "견적서 보내기" not in night.read("위시리스트.md")
    assert "회의실 예약하기" in night.read("위시리스트.md")
    assert "구간" not in night.read("2026-01-05.md")


def test_unexpected_crash_is_reported(tmp_path, monkeypatch, capsys):
    messages = []
    monkeypatch.setattr(cli, "HOME", tmp_path / "home")
    monkeypatch.setattr(cli, "IS_MAC", True)
    for name in ("check_not_synced", "stay_awake", "start_ollama"):
        monkeypatch.setattr(cli.mac, name, lambda *args: None)
    monkeypatch.setattr(cli.mac, "notify", messages.append)

    def broken(job):
        raise RuntimeError("이상해요")

    monkeypatch.setattr(Job, "run", broken)
    assert cli.main(["run", "--memo-dir", str(tmp_path / "memo")]) == 1
    assert "갑자기 멈췄어요" in messages[0]
    assert "이상해요" in capsys.readouterr().err


def test_deleted_recording_takes_its_transcript_along(night, ollama):
    night.record("a.wav", "2026-01-05T14:00")
    night.record("b.wav", "2026-01-05T16:00")
    night.speech = {"a.wav": [Segment(0, "남의 비밀")], "b.wav": [Segment(0, "내 회의")]}
    assert night.run(notes(summary="비밀 요약"), notes(summary="회의 요약"), {"summary": "하루"})
    memo, wishes = night.read("2026-01-05.md"), night.memo / "위시리스트.md"
    journal = night.home / "journals" / "2026-01-05.md"
    assert "남의 비밀" in journal.read_text(encoding="utf-8")

    def files_with(text):
        return [
            path for path in night.home.rglob("*")
            if path.suffix in {".md", ".json"} and text in path.read_text(encoding="utf-8")
        ]

    (night.home / "recordings" / "a.wav").unlink()
    ollama.requests.clear()
    assert night.run()
    assert ollama.requests == []  # 모델이 실패해도 지울 수 있어야 해요.
    assert files_with("남의 비밀") == []
    text = journal.read_text(encoding="utf-8")
    assert "내 회의" in text and "회의 요약" in text and "비밀" not in text

    (night.home / "recordings" / "b.wav").unlink()
    assert night.run()
    assert not journal.exists() and files_with("내 회의") == []
    # 사람이 고치는 메모는 건드리지 않아요.
    assert night.read("2026-01-05.md") == memo and not wishes.exists()


def test_transcripts_stay_when_a_recording_is_only_unreadable_or_the_folder_is_missing(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes())
    work = night.home / "work" / "a.wav.json"
    recording = night.home / "recordings" / "a.wav"
    recording.write_bytes(b"")
    assert not night.run()
    assert work.exists()
    recording.unlink()
    recording.parent.rmdir()
    assert night.run()
    assert work.exists()


def test_failed_cleanup_is_tried_again(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes())
    journal = night.home / "journals" / "2026-01-05.md"
    text = journal.read_text(encoding="utf-8")
    journal.unlink()
    journal.mkdir()  # 지울 수 없는 상황을 만들어요.
    (night.home / "recordings" / "a.wav").unlink()
    assert not night.run()
    journal.rmdir()
    journal.write_text(text, encoding="utf-8")
    assert night.run()
    assert not journal.exists() and not (night.home / "work" / "a.wav.json").exists()


def test_edited_memo_is_not_overwritten(night):
    night.record("a.wav", "2026-01-05T14:00")
    assert night.run(notes("견적서 보내기"))
    (night.memo / "2026-01-05.md").write_text("내가 고쳤어요", encoding="utf-8")
    night.record("b.wav", "2026-01-05T16:00")
    assert night.run(notes(), {"summary": "하루"})
    assert night.read("2026-01-05.md") == "내가 고쳤어요"
    assert "하루" in night.read("2026-01-05 새 버전.md")


def test_day_without_speech_makes_no_memo(night):
    night.record("a.wav", "2026-01-05T14:00")
    night.speech = {"a.wav": []}
    assert night.run()
    assert not night.memo.exists()


def test_no_recordings_is_fine(night):
    assert night.run()


def test_damaged_progress_file_is_rebuilt(night):
    night.record("a.wav", "2026-01-05T14:00")
    work = night.home / "work"
    work.mkdir()
    (work / "a.wav.json").write_text("{", encoding="utf-8")
    assert night.run(notes("견적서 보내기"))


def add(path, *found, same=None):
    asked = []

    def find_same(text, others):
        asked.append((text, others))
        return same

    add_to_wishlist(path, list(found), find_same)
    return path.read_text(encoding="utf-8"), asked


def test_duplicates_keep_every_source_and_hand_edits(tmp_path):
    path = tmp_path / "위시리스트.md"
    path.write_text(
        "# 위시리스트\n내 메모\n\n## 새 후보\n\n## 할 일\n- [ ] 견적서 보내기\n  - 월요일\n- [x] 회의실 예약\n",
        encoding="utf-8",
    )
    text, asked = add(
        path, Found("todos", "견적서 보내기!", "화요일"), Found("todos", "회의실 예약", "수요일")
    )
    assert asked == []
    assert text == (
        "# 위시리스트\n내 메모\n\n## 새 후보\n\n- [ ] (할 일) 회의실 예약\n  - 수요일\n\n"
        "## 할 일\n- [ ] 견적서 보내기\n  - 월요일\n  - 화요일\n- [x] 회의실 예약\n"
    )


def test_similar_items_are_decided_by_the_model(tmp_path):
    path = tmp_path / "위시리스트.md"
    add(path, Found("todos", "거래처에 견적서 보내기", "월요일"), Found("ideas", "주간 회의 줄이기", "월요일"))
    found = Found("todos", "견적서를 거래처에 전달하기", "화요일")
    text, asked = add(path, found, same=0)
    assert asked == [(found.text, ["거래처에 견적서 보내기"])]
    assert "- [ ] (할 일) 거래처에 견적서 보내기\n  - 월요일\n  - 화요일\n" in text
    text, _ = add(path, Found("todos", "거래처 견적서 다시 받기", "수요일"), same=None)
    assert "- [ ] (할 일) 거래처 견적서 다시 받기\n  - 수요일\n" in text
    # 같은 근거를 두 번 넣지 않아요.
    assert add(path, found, same=0)[0] == text


def test_edits_made_while_comparing_are_kept(tmp_path):
    path = tmp_path / "위시리스트.md"
    add(path, Found("todos", "거래처에 견적서 보내기", "월요일"))

    def find_same(text, others):
        if "직접" not in path.read_text(encoding="utf-8"):
            path.write_text(path.read_text(encoding="utf-8") + "- [ ] 직접 쓴 일\n", encoding="utf-8")
        return None

    add_to_wishlist(path, [Found("todos", "거래처 견적서 확인", "화요일")], find_same)
    text = path.read_text(encoding="utf-8")
    assert "직접 쓴 일" in text and "거래처 견적서 확인" in text


def test_missing_candidate_section_is_made_again(tmp_path):
    path = tmp_path / "위시리스트.md"
    path.write_text("# 내 목록\n", encoding="utf-8")
    text, _ = add(path, Found("questions", "예산 확인", "월요일"))
    assert text == "# 내 목록\n\n## 새 후보\n\n- [ ] (확인할 것) 예산 확인\n  - 월요일\n"


def test_long_quote_is_cut():
    assert source_line("t", "말" * 500) == f"t “{'말' * 120}…”"


def test_find_same_ignores_numbers_out_of_range(ollama):
    for answer, expected in ((1, 0), (0, None), (3, None)):
        ollama.replies = [(200, json.dumps({"same": answer}), "stop")]
        assert summarize.find_same("가", ["나", "다"], "m", ollama.url) == expected


def test_agent_runs_on_weekday_nights_only():
    settings = agent_settings(Path("/앱"), Path("/집"))
    times = settings["StartCalendarInterval"]
    assert [(time["Weekday"], time["Hour"], time["Minute"]) for time in times] == [
        (weekday, 22, 30) for weekday in range(1, 6)
    ]
    assert "RunAtLoad" not in settings
    check = agent_settings(Path("/앱"), Path("/집"), Path("/결과"))
    assert check["RunAtLoad"] and "StartCalendarInterval" not in check


def test_check_reports_whether_the_folder_is_writable(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "HOME", tmp_path / "home")
    monkeypatch.setenv("NIGHTSCRIBE_CHECK", str(tmp_path / "결과"))
    memo = tmp_path / "memo"
    assert cli.main(["run", "--memo-dir", str(memo)]) == 0
    assert (tmp_path / "결과").read_text(encoding="utf-8") == "ok"
    assert list(memo.iterdir()) == []
    (tmp_path / "파일").write_text("")
    assert cli.main(["run", "--memo-dir", str(tmp_path / "파일")]) == 0
    assert "쓸 수 없어요" in (tmp_path / "결과").read_text(encoding="utf-8")
