import json
import stat
import sys
import wave

import pytest

import bench


def test_normalize_ignores_punctuation_case_and_unicode_form():
    assert bench.normalize("안녕, API!  \n테스트。") == "안녕 api 테스트"
    assert bench.normalize("\u1112\u1161\u11ab") == "한"  # macOS식 자모 분리


def test_score_counts_edits_without_spaces():
    s = bench.score("오늘 회의 했다", "오늘회의를 핸다")
    assert (s["ref_chars"], s["substitutions"], s["insertions"], s["deletions"]) == (6, 1, 1, 0)
    assert (s["ref_words"], s["word_edits"]) == (3, 3)


def test_score_perfect_and_empty_output():
    assert bench.score("가나다", "가 나다.")["char_edits"] == 0
    assert bench.score("가나다", "")["deletions"] == 3


def test_summary_weights_files_by_length():
    files = [
        {"seconds": 10, "audio_seconds": 100, "score": bench.score("가" * 90, "가" * 90)},
        {"seconds": 40, "audio_seconds": 100, "score": bench.score("가" * 10, "")},
        {"seconds": 0, "audio_seconds": 50},
    ]
    summary = bench.summarize(files)
    assert summary["cer"] == pytest.approx(0.1)
    assert summary["rtf"] == pytest.approx(0.2)


def test_find_samples_pairs_reference(tmp_path):
    (tmp_path / "a.m4a").touch()
    (tmp_path / "a.txt").write_text("정답", encoding="utf-8")
    (tmp_path / "b.WAV").touch()
    assert [(s["name"], s["reference"]) for s in bench.find_samples(tmp_path)] == [("a", "정답"), ("b", None)]


def fake_cli(tmp_path, body):
    path = tmp_path / "whisper-cli"
    path.write_text(f"#!{sys.executable}\nimport sys\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_whisper_cli_subtracts_load_time(tmp_path):
    cli = fake_cli(
        tmp_path,
        "assert '-nt' not in sys.argv  # 긴 녹음에서 문장이 빠져요\n"
        "import time; time.sleep(0.3)\n"
        "open(sys.argv[sys.argv.index('-of') + 1] + '.txt', 'w', encoding='utf-8').write('안녕')\n"
        "print('whisper_print_timings:     load time =   200.00 ms', file=sys.stderr)\n",
    )
    text, seconds, load = bench.run_whisper_cli(cli, "model", "a.wav", 2)
    assert (text, load) == ("안녕", 0.2)
    assert 0.1 <= seconds < 5


def test_whisper_cli_failure_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="실패"):
        bench.run_whisper_cli(fake_cli(tmp_path, "sys.exit(3)"), "model", "a.wav", 2)


def test_failed_combo_does_not_stop_report(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    with wave.open(str(data / "a.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\0\0" * 16000)
    (data / "a.txt").write_text("가나", encoding="utf-8")

    def combo(engine, model, samples, *_):
        if engine == "mlx":
            return {"engine": engine, "model": model, "error": "망가짐"}
        files = [{"name": "a", "text": "가다", "seconds": 0.5, "audio_seconds": samples[0]["duration"],
                  "score": bench.score("가나", "가다")}]
        return {"engine": engine, "model": model, "load_seconds": 1.0, "peak_memory_gb": 1.0,
                "files": files, **bench.summarize(files)}

    monkeypatch.setattr(bench, "run_combo", combo)
    monkeypatch.setattr(bench, "available_engines", lambda _: ["faster-whisper", "mlx"])
    monkeypatch.setattr(sys, "argv", ["bench.py", "run", "--models", "tiny", "--data", str(data),
                                      "--results", str(tmp_path / "out")])
    assert bench.main() == 1
    (run,) = (tmp_path / "out").iterdir()
    report = (run / "report.md").read_text(encoding="utf-8")
    assert "| faster-whisper | tiny | 50.0% | 100.0% | 0.50 | 4.0시간 |" in report
    assert "mlx / tiny: 망가짐" in report
    assert len(json.loads((run / "results.json").read_text(encoding="utf-8"))["results"]) == 2
