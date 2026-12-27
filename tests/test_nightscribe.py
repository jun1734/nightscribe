import json
import threading
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from nightscribe import cli, summarize, transcribe
from nightscribe.errors import NightscribeError
from nightscribe.journal import render_journal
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


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "회의.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 32000)
    return path


@pytest.fixture
def run_cli(ollama, recording, tmp_path, monkeypatch):
    """음성 인식만 고정된 결과로 바꾸고 나머지는 실제로 실행해요."""
    calls = []

    def fake_transcribe(*args):
        calls.append(args)
        return SEGMENTS

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    for function in (summarize.check_model, summarize.summarize):
        monkeypatch.setattr(function, "__defaults__", (ollama.url,))
    out = tmp_path / "일지"

    def run(*extra):
        return cli.main([str(recording), "-o", str(out), *extra])

    run.calls, run.out = calls, out
    return run


def test_recording_becomes_journal(run_cli, ollama):
    ollama.replies = [reply(NOTES)]
    assert run_cli() == 0
    [journal] = run_cli.out.glob("*-회의.md")
    text = journal.read_text(encoding="utf-8")
    assert "- 길이: 00:00:02" in text
    assert "## 요약\n\n배포 일정을 정했어요." in text
    assert "## 결정 사항\n\n- 금요일 배포" in text
    assert "## 할 일\n\n- [ ] 문서 고치기" in text
    assert "- [01:02:05] 제가 문서를 고칠게요." in text


def test_existing_journal_is_kept_unless_forced(run_cli, ollama):
    ollama.replies = [reply(NOTES), reply({**NOTES, "summary": "새 요약"})]
    assert run_cli() == 0
    assert run_cli() == 1
    assert len(run_cli.calls) == 1
    assert run_cli("--force") == 0
    [journal] = run_cli.out.iterdir()
    assert "새 요약" in journal.read_text(encoding="utf-8")


def test_transcript_survives_summary_failure(run_cli, ollama, capsys):
    ollama.replies = [reply(NOTES, status=500)]
    assert run_cli() == 1
    [journal] = run_cli.out.iterdir()
    text = journal.read_text(encoding="utf-8")
    assert "요약하지 못했어요" in text
    assert "배포는 금요일에" in text
    assert "전사문만 저장했어요" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("show", "message"),
    [
        ((404, {"error": "not found"}), "ollama pull"),
        ((200, {"remote_host": "https://ollama.com:443"}), "클라우드 모델"),
    ],
)
def test_unusable_model_stops_before_transcribing(run_cli, ollama, capsys, show, message):
    ollama.show = show
    assert run_cli() == 1
    assert message in capsys.readouterr().err
    assert run_cli.calls == []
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
    info = RecordingInfo(datetime(2026, 1, 2, 9, 30), 60)
    text = render_journal("a.m4a", info, SEGMENTS, Notes("요약"))
    assert text.startswith("# 2026-01-02 업무 일지\n")
    assert "## 결정 사항\n\n없음" in text
    assert "## 할 일\n\n없음" in text
