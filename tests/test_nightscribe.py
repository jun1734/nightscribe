import json
import os
import threading
import wave
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from nightscribe import cli, summarize, transcribe
from nightscribe.errors import NightscribeError
from nightscribe.journal import Entry, render_journal
from nightscribe.summarize import Notes, split_chunks
from nightscribe.transcribe import RecordingInfo, Segment

SEGMENTS = [Segment(0.0, "배포는 금요일에 하기로 했어요."), Segment(3725.4, "제가 문서를 고칠게요.")]
NOTES = {"summary": "배포 일정을 정했어요.", "decisions": ["금요일 배포"], "todos": ["문서 고치기"]}


@pytest.fixture
def ollama():
    """실제 HTTP로 통신하는 가짜 Ollama. replies에 넣은 순서대로 답해요."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, body))
            if self.path == "/api/show":
                status, reply = self.server.show
            else:
                status, content, reason = self.server.replies.pop(0)
                reply = {"message": {"content": content}, "done_reason": reason}
            payload = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies, server.show = [], [], (200, {})
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def reply(content, reason="stop", status=200):
    return status, json.dumps(content, ensure_ascii=False), reason


def make_wav(path, recorded_at="2026-01-02T09:30", seconds=2):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000 * seconds)
    timestamp = datetime.fromisoformat(recorded_at).timestamp()
    os.utime(path, (timestamp, timestamp))
    return path


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "녹음"
    path.mkdir()
    return path


@pytest.fixture
def recording(folder):
    return make_wav(folder / "회의.wav")


@pytest.fixture
def run_cli(ollama, folder, tmp_path, monkeypatch):
    """음성 인식만 고정된 결과로 바꾸고 나머지는 실제로 실행해요."""

    def fake_transcribe(model, path, language):
        run.transcribed.append(path.name)
        result = run.speech.get(path.name, SEGMENTS)
        if isinstance(result, Exception):
            raise result
        return result

    def run(*args):
        return cli.main([*map(str, args or [folder]), "-o", str(run.out)])

    monkeypatch.setattr(transcribe, "load_model", lambda name: None)
    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    for function in (summarize.check_model, summarize.summarize, summarize.merge_summaries):
        monkeypatch.setattr(function, "__defaults__", (ollama.url,))
    run.transcribed, run.speech, run.out = [], {}, tmp_path / "일지"
    return run


def test_recording_becomes_journal(run_cli, ollama, recording):
    ollama.replies = [reply(NOTES)]
    assert run_cli(recording) == 0
    text = (run_cli.out / "2026-01-02.md").read_text(encoding="utf-8")
    assert text.startswith("# 2026-01-02 업무 일지\n\n- 녹음: 1개\n- 전체 길이: 00:00:02\n")
    assert "## 하루 요약\n\n배포 일정을 정했어요." in text
    assert "## 결정 사항\n\n- 금요일 배포" in text
    assert "## 할 일\n\n- [ ] 문서 고치기" in text
    assert "### 09:30 회의.wav (00:00:02)" in text
    assert "- [01:02:05] 제가 문서를 고칠게요." in text
    assert text.count("배포 일정을 정했어요.") == 1


def test_recordings_are_grouped_into_one_journal_per_day(run_cli, ollama, folder):
    make_wav(folder / "가.wav", "2026-01-02T15:00")
    make_wav(folder / "나.wav", "2026-01-02T09:30")
    make_wav(folder / "다.wav", "2026-01-03T10:00")
    (folder / "메모.txt").write_text("녹음이 아니에요")
    ollama.replies = [
        reply({"summary": "오전", "decisions": ["금요일 배포"], "todos": ["문서"]}),
        reply({"summary": "오후", "decisions": ["금요일 배포"], "todos": ["시험"]}),
        reply({"summary": "하루 전체"}),
        reply({**NOTES, "summary": "다음 날"}),
    ]
    assert run_cli() == 0
    assert run_cli.transcribed == ["나.wav", "가.wav", "다.wav"]
    assert sorted(path.name for path in run_cli.out.iterdir()) == ["2026-01-02.md", "2026-01-03.md"]
    text = (run_cli.out / "2026-01-02.md").read_text(encoding="utf-8")
    assert "- 녹음: 2개\n- 전체 길이: 00:00:04" in text
    assert "## 하루 요약\n\n하루 전체" in text
    assert "## 결정 사항\n\n- 금요일 배포\n\n## 할 일\n\n- [ ] 문서\n- [ ] 시험\n" in text
    assert text.index("### 09:30 나.wav") < text.index("오전") < text.index("### 15:00 가.wav") < text.index("오후")


def test_existing_day_is_skipped_unless_forced(run_cli, ollama, folder, recording, capsys):
    ollama.replies = [reply(NOTES), reply(NOTES), reply({**NOTES, "summary": "새 요약"})]
    assert run_cli() == 0
    make_wav(folder / "다음날.wav", "2026-01-03T10:00")
    assert run_cli() == 0
    assert "건너뛰어요" in capsys.readouterr().out
    assert run_cli.transcribed == ["회의.wav", "다음날.wav"]
    assert run_cli(recording, "--force") == 0
    assert "새 요약" in (run_cli.out / "2026-01-02.md").read_text(encoding="utf-8")


def test_one_bad_recording_does_not_stop_the_day(run_cli, ollama, folder, recording, capsys):
    (folder / "깨짐.m4a").write_text("소리가 아니에요")
    make_wav(folder / "실패.wav", "2026-01-02T11:00")
    make_wav(folder / "조용함.wav", "2026-01-02T12:00")
    run_cli.speech = {"실패.wav": NightscribeError("중간에 끊겼어요"), "조용함.wav": []}
    ollama.replies = [reply(NOTES)]
    assert run_cli() == 1
    text = (run_cli.out / "2026-01-02.md").read_text(encoding="utf-8")
    assert "## 하루 요약\n\n배포 일정을 정했어요." in text
    assert "### 11:00 실패.wav (00:00:02)\n\n> 문제가 있었어요: 중간에 끊겼어요" in text
    assert "### 12:00 조용함.wav (00:00:02)\n\n말소리를 찾지 못했어요." in text
    assert "깨짐.m4a" in capsys.readouterr().err


def test_day_without_speech_makes_no_journal(run_cli, recording):
    run_cli.speech = {"회의.wav": []}
    assert run_cli() == 0
    assert list(run_cli.out.iterdir()) == []


def test_transcript_survives_summary_failure(run_cli, ollama, recording):
    ollama.replies = [reply(NOTES, status=500)]
    assert run_cli() == 1
    text = (run_cli.out / "2026-01-02.md").read_text(encoding="utf-8")
    assert "요약하지 못했어요" in text
    assert "배포는 금요일에" in text


def test_recording_given_twice_is_used_once(folder, recording):
    assert cli.find_recordings([folder, recording]) == [recording]


@pytest.mark.parametrize(
    ("show", "message"),
    [
        ((404, {"error": "not found"}), "ollama pull"),
        ((200, {"remote_host": "https://ollama.com:443"}), "클라우드 모델"),
    ],
)
def test_unusable_model_stops_before_transcribing(run_cli, ollama, recording, capsys, show, message):
    ollama.show = show
    assert run_cli() == 1
    assert message in capsys.readouterr().err
    assert run_cli.transcribed == []
    assert [path for path, _ in ollama.requests] == ["/api/show"]


def test_missing_and_invalid_recordings(tmp_path, capsys):
    assert cli.main([str(tmp_path / "없음.m4a")]) == 1
    broken = tmp_path / "깨짐.m4a"
    broken.write_text("소리가 아니에요")
    assert cli.main([str(broken)]) == 1
    err = capsys.readouterr().err
    assert "녹음 파일이 없어요" in err
    assert "열 수 없어요" in err


def test_long_transcript_is_summarized_in_parts(ollama):
    ollama.replies = [
        reply({"summary": "앞", "decisions": ["가"], "todos": ["나"]}),
        reply({"summary": "뒤", "decisions": ["가"], "todos": ["다"]}),
        reply({"summary": "앞뒤"}),
    ]
    notes = summarize.summarize(["말" * 3000, "글" * 3000], "m", ollama.url)
    assert notes == Notes("앞뒤", ["가"], ["나", "다"])
    sent = [body["messages"][1]["content"] for _, body in ollama.requests]
    assert sent == ["말" * 3000, "글" * 3000, "앞\n뒤"]
    assert all(body["truncate"] is False for _, body in ollama.requests)


@pytest.mark.parametrize(
    "bad", [reply(NOTES, reason="length"), (200, "JSON 아님", "stop"), reply({"summary": "만"}), reply([])]
)
def test_unusable_summary_is_an_error(ollama, bad):
    ollama.replies = [bad]
    with pytest.raises(NightscribeError):
        summarize.summarize(["말"], "m", ollama.url)


def test_ollama_not_running():
    with pytest.raises(NightscribeError, match="연결할 수 없어요"):
        summarize.check_model("m", "http://127.0.0.1:1")


def test_transcript_never_goes_through_a_proxy(ollama, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    ollama.replies = [reply(NOTES)]
    assert summarize.summarize(["말"], "m", ollama.url).summary == NOTES["summary"]
    assert summarize.OLLAMA_URL.startswith("http://127.0.0.1:")


def test_split_chunks_keeps_everything():
    assert split_chunks(["가나", "다라", "마"], limit=5) == ["가나\n다라", "마"]
    assert split_chunks(["가나다라마바사"], limit=3) == ["가나다", "라마바", "사"]
    assert split_chunks([]) == []


def test_downloaded_stt_model_is_loaded_offline():
    calls = []

    def model(name, **options):
        calls.append(options.get("local_files_only", False))

    transcribe._load_model(model, "tiny")
    assert calls == [True]


def test_faster_whisper_can_decode_recording(recording):
    # 설치된 PyAV와 faster-whisper가 서로 맞는지 모델 없이 확인해요.
    from faster_whisper import decode_audio

    assert len(decode_audio(str(recording))) == 32000


def test_empty_sections_say_none():
    entry = Entry("a.m4a", RecordingInfo(datetime(2026, 1, 2, 9, 30), 60), SEGMENTS, Notes("요약"))
    text = render_journal(date(2026, 1, 2), [entry], "요약")
    assert "## 결정 사항\n\n없음" in text
    assert "## 할 일\n\n없음" in text
