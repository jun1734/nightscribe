#!/usr/bin/env python3
"""Whisper 계열 STT 후보를 로컬에서 비교해요. 사용법은 README.md를 봐요."""

import argparse
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
AUDIO_SUFFIXES = {".wav", ".m4a", ".mp3", ".aac", ".aiff", ".aif", ".caf", ".flac", ".ogg", ".mp4", ".mov"}
ENGINES = ("faster-whisper", "whisper.cpp", "mlx")
MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
}
MODELS = tuple(MLX_REPOS)
DEFAULT_MODELS = "small,large-v3-turbo"
GGML_REPO = "ggerganov/whisper.cpp"


# ---------- 컴퓨터 사양 ----------


def sysctl(name):
    try:
        done = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return done.stdout.strip() or None


def machine_info():
    apple_silicon = sysctl("hw.optional.arm64") == "1"
    cores = sysctl("hw.perflevel0.physicalcpu") or sysctl("hw.physicalcpu") or os.cpu_count()
    memory = sysctl("hw.memsize")
    return {
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine(),
        "apple_silicon": apple_silicon,
        # Apple Silicon에서 Intel용 Python을 쓰면 MLX를 설치할 수 없고 다른 엔진도 느려져요.
        "rosetta": apple_silicon and platform.machine() == "x86_64",
        "threads": int(cores),
        "memory_gb": round(int(memory) / 1024**3) if memory else None,
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform(),
        "python": f"{platform.python_version()} ({platform.machine()})",
    }


def describe_machine(info):
    memory = f"{info['memory_gb']}GB" if info["memory_gb"] else "알 수 없음"
    lines = [
        f"- 칩: {info['chip']} ({'Apple Silicon' if info['apple_silicon'] else 'Apple Silicon 아님'})",
        f"- 메모리: {memory}",
        f"- 기본 스레드 수: {info['threads']}",
        f"- 운영체제: {info['os']}",
        f"- Python: {info['python']}",
    ]
    if info["rosetta"]:
        lines.append("- 주의: Intel용 Python이 Rosetta로 돌고 있어요. arm64용 Python으로 다시 설치해 주세요.")
    return "\n".join(lines)


# ---------- 정확도 ----------


def normalize(text):
    """문장부호와 대소문자 차이를 없애요. 숫자 표기(3시/세 시)는 맞춰 주지 않아요."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return " ".join(text.split())


def score(reference, hypothesis):
    from rapidfuzz.distance import Levenshtein

    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_chars, hyp_chars = ref.replace(" ", ""), hyp.replace(" ", "")
    if not ref_chars:
        raise ValueError("정답 텍스트가 비어 있어요")
    kinds = [op.tag for op in Levenshtein.editops(ref_chars, hyp_chars)]
    return {
        "ref_chars": len(ref_chars),
        "substitutions": kinds.count("replace"),
        "deletions": kinds.count("delete"),
        "insertions": kinds.count("insert"),
        "char_edits": len(kinds),
        "ref_words": len(ref.split()),
        "word_edits": Levenshtein.distance(ref.split(), hyp.split()),
    }


# ---------- 엔진 ----------


def find_whisper_cli(explicit=None):
    candidates = [explicit] if explicit else [
        HERE / "vendor/whisper.cpp/build/bin/whisper-cli",
        shutil.which("whisper-cli"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(Path(path).resolve())
    return None


def available_engines(whisper_cli):
    import importlib.util

    found = {}
    found["faster-whisper"] = importlib.util.find_spec("faster_whisper") is not None
    found["whisper.cpp"] = whisper_cli is not None
    found["mlx"] = importlib.util.find_spec("mlx_whisper") is not None
    return [e for e in ENGINES if found[e]]


def load_wav(path):
    import numpy as np

    with wave.open(str(path), "rb") as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0


# 세 엔진의 조건을 맞춰요: 한국어 고정, greedy(MLX는 beam search가 없어요),
# 이전 문장을 이어받지 않기(반복 출력이 번지는 것을 줄여요).
# 각 함수는 (불러오기 초, 파일 하나를 받아 (텍스트, 변환 초)를 돌려주는 함수)를 돌려줘요.


def open_faster_whisper(job):
    from faster_whisper import WhisperModel

    start = time.perf_counter()
    model = WhisperModel(
        job["model"], device="cpu", compute_type="int8", cpu_threads=job["threads"], local_files_only=True
    )
    load = time.perf_counter() - start

    def transcribe(wav):
        audio = load_wav(wav)
        start = time.perf_counter()
        segments, _ = model.transcribe(audio, language="ko", beam_size=1, condition_on_previous_text=False)
        text = "".join(s.text for s in segments)  # 제너레이터라서 여기서 실제 변환이 돌아요
        return text, time.perf_counter() - start

    return load, transcribe


def open_mlx(job):
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder, transcribe as mlx_transcribe

    repo = MLX_REPOS[job["model"]]
    start = time.perf_counter()
    ModelHolder.get_model(repo, mx.float16)
    load = time.perf_counter() - start

    def transcribe(wav):
        audio = load_wav(wav)
        start = time.perf_counter()
        result = mlx_transcribe(audio, path_or_hf_repo=repo, language="ko", condition_on_previous_text=False)
        return result["text"], time.perf_counter() - start

    return load, transcribe


def open_whisper_cpp(job):
    from huggingface_hub import hf_hub_download

    model = hf_hub_download(GGML_REPO, f"ggml-{job['model']}.bin", local_files_only=True)
    return None, lambda wav: run_whisper_cli(job["whisper_cli"], model, wav, job["threads"])


def run_whisper_cli(cli, model, wav, threads):
    """whisper-cli는 파일마다 모델을 새로 불러와요. 그 시간은 로그에서 읽어 빼요."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        # -nt(시각 끄기)는 쓰지 않아요. 긴 녹음에서 문장이 통째로 빠져요. -otxt에는 어차피 시각이 안 들어가요.
        command = [cli, "-m", model, "-f", str(wav), "-l", "ko", "-t", str(threads)]
        command += ["-bs", "1", "-bo", "1", "-mc", "0", "-otxt", "-of", str(out)]
        start = time.perf_counter()
        done = subprocess.run(command, capture_output=True, text=True, errors="replace")
        elapsed = time.perf_counter() - start
        text_file = Path(f"{out}.txt")
        if done.returncode != 0 or not text_file.exists():
            raise RuntimeError(f"whisper-cli 실패 (코드 {done.returncode}): {done.stderr[-500:]}")
        text = text_file.read_text(encoding="utf-8", errors="replace")
    load = re.search(r"load time =\s*([\d.]+) ms", done.stderr)
    if not load:
        raise RuntimeError("whisper-cli 로그에서 모델 불러오기 시간을 찾지 못했어요")
    load_seconds = float(load.group(1)) / 1000
    return text, elapsed - load_seconds, load_seconds


OPENERS = {"faster-whisper": open_faster_whisper, "whisper.cpp": open_whisper_cpp, "mlx": open_mlx}


def worker(job_path):
    """엔진·모델 조합 하나를 별도 프로세스에서 돌려요. 그래야 메모리 최고치가 섞이지 않아요."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    load, transcribe = OPENERS[job["engine"]](job)
    files = []
    for item in job["files"]:
        text, seconds, *file_load = transcribe(item["wav"])
        if file_load:
            load = max(load or 0, file_load[0])
        files.append({"name": item["name"], "text": text.strip(), "seconds": seconds})
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    result = {"load_seconds": load, "peak_memory_gb": peak_bytes / 1024**3, "files": files}
    Path(job["output"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


# ---------- 명령 ----------


def find_samples(data_dir):
    samples = []
    for audio in sorted(p for p in data_dir.glob("*") if p.suffix.lower() in AUDIO_SUFFIXES):
        if any(s["name"] == audio.stem for s in samples):
            raise SystemExit(f"이름이 같은 녹음이 두 개 있어요: {audio.stem}")
        text = audio.with_suffix(".txt")
        reference = text.read_text(encoding="utf-8-sig") if text.exists() else None
        if reference is not None and not normalize(reference):
            raise SystemExit(f"정답 텍스트가 비어 있어요: {text}")
        samples.append({"name": audio.stem, "audio": audio, "reference": reference})
    return samples


def to_wav(source, target):
    from faster_whisper.audio import decode_audio

    pcm = (decode_audio(str(source), sampling_rate=SAMPLE_RATE) * 32768.0).astype("int16")
    if not len(pcm):
        raise SystemExit(f"소리가 없는 파일이에요: {source}")
    with wave.open(str(target), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())
    return len(pcm) / SAMPLE_RATE


def run_combo(engine, model, samples, threads, whisper_cli, tmp):
    job = {
        "engine": engine,
        "model": model,
        "threads": threads,
        "whisper_cli": whisper_cli,
        "files": [{"name": s["name"], "wav": str(s["wav"])} for s in samples],
        "output": str(Path(tmp) / "result.json"),
    }
    Path(job["output"]).unlink(missing_ok=True)
    job_path = Path(tmp) / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    # 시험 중에는 모델 저장소에도 접속하지 않아요.
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    done = subprocess.run(
        [sys.executable, __file__, "_worker", str(job_path)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace",
    )
    if done.returncode != 0:
        lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
        error = lines[-1] if lines else f"코드 {done.returncode}"
        if "LocalEntryNotFoundError" in error:
            error = f"모델이 없어요. 먼저 받아 주세요: python bench.py download --engines {engine} --models {model}"
        return {"engine": engine, "model": model, "error": error}
    result = json.loads(Path(job["output"]).read_text(encoding="utf-8"))
    for item, sample in zip(result["files"], samples):
        item["audio_seconds"] = sample["duration"]
        if sample["reference"] is not None:
            item["score"] = score(sample["reference"], item["text"])
    return {"engine": engine, "model": model, **result, **summarize(result["files"])}


def summarize(files):
    scores = [f["score"] for f in files if "score" in f]
    total = lambda key: sum(s[key] for s in scores)  # noqa: E731
    return {
        "rtf": sum(f["seconds"] for f in files) / sum(f["audio_seconds"] for f in files),
        "cer": total("char_edits") / total("ref_chars") if scores else None,
        "wer": total("word_edits") / total("ref_words") if scores else None,
    }


def percent(value):
    return "-" if value is None else f"{value * 100:.1f}%"


def render_report(info, threads, samples, results, hours):
    total = sum(s["duration"] for s in samples)
    lines = [
        "# STT 비교 결과", "", describe_machine(info), f"- 이번 시험의 스레드 수: {threads}",
        f"- 녹음: {len(samples)}개, 모두 {total / 60:.1f}분", "",
        f"| 엔진 | 모델 | CER | WER | 처리 시간 비율 | {hours:g}시간 녹음 예상 | 모델 불러오기 | 최대 메모리 |",
        "| --- | --- | --: | --: | --: | --: | --: | --: |",
    ]
    good = [r for r in results if "error" not in r]
    for r in sorted(good, key=lambda r: (r["cer"] is None, r["cer"] or 0, r["rtf"])):
        lines.append(
            f"| {r['engine']} | {r['model']} | {percent(r['cer'])} | {percent(r['wer'])} | {r['rtf']:.2f} "
            f"| {r['rtf'] * hours:.1f}시간 | {r['load_seconds']:.1f}초 | {r['peak_memory_gb']:.1f}GB |"
        )
    lines += ["", "CER과 WER은 낮을수록 정확해요. 처리 시간 비율이 0.5면 1시간 녹음에 30분이 걸려요.", ""]
    lines += ["## 파일별", "", "| 녹음 | 엔진 | 모델 | CER | 틀림 | 빠짐 | 덧붙음 | 처리 시간 비율 |",
              "| --- | --- | --- | --: | --: | --: | --: | --: |"]
    for r in good:
        for f in r["files"]:
            s = f.get("score")
            detail = (percent(s["char_edits"] / s["ref_chars"]), s["substitutions"], s["deletions"], s["insertions"]) if s else ("-",) * 4
            name = f["name"].replace("|", "\\|")
            lines.append(f"| {name} | {r['engine']} | {r['model']} | " + " | ".join(map(str, detail))
                         + f" | {f['seconds'] / f['audio_seconds']:.2f} |")
    failed = [r for r in results if "error" in r]
    if failed:
        lines += ["", "## 실패", ""] + [f"- {r['engine']} / {r['model']}: {r['error']}" for r in failed]
    return "\n".join(lines) + "\n"


def command_download(args):
    for engine in args.engines:
        for model in args.models:
            print(f"받는 중: {engine} / {model}", flush=True)
            if engine == "faster-whisper":
                from faster_whisper import download_model

                download_model(model)
            elif engine == "whisper.cpp":
                from huggingface_hub import hf_hub_download

                hf_hub_download(GGML_REPO, f"ggml-{model}.bin")
            else:
                from huggingface_hub import snapshot_download

                snapshot_download(MLX_REPOS[model])


def command_run(args):
    samples = find_samples(args.data)
    if not samples:
        raise SystemExit(f"녹음이 없어요. {args.data} 폴더에 녹음과 같은 이름의 .txt 정답을 넣어 주세요.")
    for s in samples:
        if s["reference"] is None:
            print(f"정답이 없어 시간만 재요: {s['name']}")
    info = machine_info()
    threads = args.threads or info["threads"]
    out = args.results / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, s in enumerate(samples):
            s["wav"] = Path(tmp) / f"{i}.wav"
            s["duration"] = to_wav(s["audio"], s["wav"])
        for engine in args.engines:
            for model in args.models:
                print(f"시험 중: {engine} / {model}", flush=True)
                result = run_combo(engine, model, samples, threads, args.whisper_cli, tmp)
                results.append(result)
                if "error" in result:
                    print(f"  실패: {result['error']}")
                else:
                    print(f"  CER {percent(result['cer'])}, 처리 시간 비율 {result['rtf']:.2f}")
                    folder = out / "transcripts" / f"{engine}-{model}"
                    folder.mkdir(parents=True)
                    for f in result["files"]:
                        (folder / f"{f['name']}.txt").write_text(f["text"] + "\n", encoding="utf-8")
                # 중간에 멈춰도 끝난 조합은 남도록 매번 새로 써요.
                report = render_report(info, threads, samples, results, args.hours)
                (out / "report.md").write_text(report, encoding="utf-8")
                (out / "results.json").write_text(
                    json.dumps({"machine": info, "threads": threads, "results": results}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
    print(f"\n{report}\n저장한 곳: {out}")
    return 1 if any("error" in r for r in results) else 0


def choice_list(allowed):
    def parse(text):
        items = [x.strip() for x in text.split(",") if x.strip()]
        unknown = [x for x in items if x not in allowed]
        if unknown or not items:
            raise argparse.ArgumentTypeError(f"{', '.join(allowed)} 중에서 골라 주세요: {text}")
        return list(dict.fromkeys(items))

    return parse


def main():
    if sys.argv[1:2] == ["_worker"]:
        return worker(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="컴퓨터 사양과 쓸 수 있는 엔진을 보여줘요")
    for name, text in (("download", "모델을 미리 받아요"), ("run", "녹음으로 비교 시험을 해요")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--engines", type=choice_list(ENGINES), help="쉼표로 구분해요. 기본값은 설치된 엔진 전부예요")
        sub.add_argument("--models", type=choice_list(MODELS), default=DEFAULT_MODELS, help=f"기본값: {DEFAULT_MODELS}")
        sub.add_argument("--whisper-cli", help="whisper-cli 실행 파일 경로")
        if name == "run":
            sub.add_argument("--data", type=Path, default=HERE / "data")
            sub.add_argument("--results", type=Path, default=HERE / "results")
            sub.add_argument("--threads", type=int)
            sub.add_argument("--hours", type=float, default=8, help="하룻밤에 처리할 녹음 시간 (기본값 8)")
    args = parser.parse_args()

    if args.command == "info":
        print(describe_machine(machine_info()))
        print("- 쓸 수 있는 엔진: " + (", ".join(available_engines(find_whisper_cli())) or "없음"))
        return 0
    args.whisper_cli = find_whisper_cli(args.whisper_cli)
    installed = available_engines(args.whisper_cli)
    args.engines = args.engines or installed
    missing = [e for e in args.engines if e not in installed]
    if missing or not args.engines:
        raise SystemExit(f"설치되지 않은 엔진이에요: {', '.join(missing) or '전부'}. README.md의 설치 단계를 봐 주세요.")
    return command_download(args) if args.command == "download" else command_run(args)


if __name__ == "__main__":
    sys.exit(main())
