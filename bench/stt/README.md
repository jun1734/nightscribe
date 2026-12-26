# 한국어 음성 변환(STT) 비교 시험

Mac에서 Whisper 계열 후보를 돌려 정확도와 처리 시간을 비교해요. 녹음은 이 컴퓨터 밖으로 나가지 않아요. 인터넷은 설치와 모델 받기에만 쓰고, 시험 중에는 모델 저장소 접속도 꺼요.

## 후보

| 엔진 | Intel Mac | Apple Silicon | 계산 방식 |
| --- | --- | --- | --- |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | 됨 | 됨 | CPU, int8 |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | 됨 | 됨 | Intel은 CPU, Apple Silicon은 GPU(Metal), 16비트 |
| [mlx-whisper](https://pypi.org/project/mlx-whisper/) | 안 됨 | 됨 | GPU, 16비트 |

모델은 `tiny`, `small`, `medium`, `large-v3-turbo`, `large-v3` 중에서 골라요. 기본값은 `small`과 `large-v3-turbo`예요. `tiny`는 설치 확인용이에요.

## 1. 설치

Python 3.12나 3.13, Xcode 명령줄 도구(`xcode-select --install`)가 필요해요. macOS는 13 이상이어야 해요. Apple Silicon이면 arm64용 Python을 써야 해요.

```sh
cd bench/stt
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

whisper.cpp는 소스에서 빌드해요. 마지막 줄은 칩에 맞는 것 하나만 실행해요.

```sh
git clone --depth 1 --branch v1.9.5 https://github.com/ggml-org/whisper.cpp vendor/whisper.cpp
cd vendor/whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF   # Intel Mac
cmake -B build -DCMAKE_BUILD_TYPE=Release                    # Apple Silicon
```

```sh
cmake --build build -j --config Release --target whisper-cli
cd ../..
python bench.py info
```

`info`가 칩, 메모리, 쓸 수 있는 엔진을 보여줘요. whisper.cpp를 빌드하지 않으면 그 엔진만 빠져요.

## 2. 모델 받기

```sh
python bench.py download
```

모델은 `~/.cache/huggingface`에 저장돼요. whisper.cpp 기준으로 `small`은 약 0.5GB, `large-v3-turbo`는 약 1.5GB, `large-v3`는 약 2.9GB예요. 엔진마다 따로 받아요.

## 3. 녹음과 정답 준비

`bench/stt/data/`에 녹음과, 이름이 같은 `.txt` 정답을 넣어요. 이 폴더와 `results/`는 `.gitignore`에 있어서 저장소에 올라가지 않아요.

```
data/
├── 회의.m4a
├── 회의.txt
├── 혼잣말.m4a
└── 혼잣말.txt
```

- 3~5분짜리 녹음 3개 이상을 권해요. 조용한 메모, 여러 명이 말하는 회의, 마이크에서 먼 소리처럼 실제 상황을 섞어요.
- 정답은 들리는 대로 직접 적어요. 모델이 만든 글을 고쳐 쓰면 그 모델에 유리해져요.
- 말한 사람 이름과 시각은 적지 않아요. 적으면 모두 오류로 세요.
- 문장부호와 대소문자는 무시해요. 숫자 표기는 맞춰 주지 않아서 "세 시"와 "3시"는 다르게 세요.
- 정답이 없는 녹음은 처리 시간만 재요.

## 4. 시험

전원을 연결하고 다른 무거운 앱을 닫은 뒤 실행해요. `caffeinate`는 도중에 Mac이 잠들지 않게 해요.

```sh
caffeinate -i python bench.py run
```

처음에는 `python bench.py download --models tiny`와 `python bench.py run --models tiny`로 짧게 확인하는 것이 좋아요. 더 큰 모델은 같은 방식으로 `--models medium,large-v3`를 써요.

## 5. 결과 읽기

`results/<날짜-시각>/`에 `report.md`, `results.json`, 엔진별 변환문(`transcripts/`)이 생겨요. 변환문에는 녹음 내용이 그대로 들어 있어요. 공유할 때는 `report.md`의 표만 보내요. 표에도 녹음 파일 이름은 나와요.

- **CER**: 띄어쓰기를 뺀 글자 오류율이에요. 한국어는 띄어쓰기가 흔들려서 이 값을 먼저 봐요.
- **WER**: 띄어쓰기로 나눈 단어 오류율이에요. 참고용이에요.
- **처리 시간 비율**: 처리 시간 ÷ 녹음 길이예요. 모델 불러오기는 빼요.
- **예상 시간**: 8시간 녹음을 처리할 때 걸릴 시간이에요. `--hours`로 바꿔요. 밤 안에 끝나는지 여기서 봐요.
- **덧붙음**: 말하지 않은 글자예요. 이 값이 크면 조용한 구간에서 문장을 지어냈을 수 있으니 변환문을 확인해요.
- **최대 메모리**: 프로세스 기준이라, GPU를 쓰는 엔진은 실제보다 작게 나올 수 있어요.

## 조건과 한계

- 세 엔진 모두 한국어로 고정하고, 탐색은 greedy로 맞췄어요. mlx-whisper에 beam search가 없기 때문이에요. 다른 엔진은 beam search를 켜면 더 정확하고 느려질 수 있어요.
- 숫자 정밀도는 위 표처럼 엔진마다 달라요. 같은 모델이어도 CER이 조금 다를 수 있어요.
- 긴 침묵을 건너뛰는 기능(VAD)은 켜지 않았어요. 실제 업무 녹음은 침묵이 많아서 예상 시간과 다를 수 있어요.
- **추측**: Intel Mac의 AMD GPU는 결과가 불확실해서 Metal을 끄고 CPU로 재요.

## 측정 기록: Intel iMac (2026-12-26)

3.7GHz 6코어 Core i5, 메모리 32GB, macOS 15.8.5에서 쟀어요. 공개 음성 [FLEURS](https://huggingface.co/datasets/google/fleurs) 한국어를 이어 붙인 8.2분이에요.

| 엔진 | 모델 | CER | 처리 시간 비율 | 8시간 녹음 예상 | 최대 메모리 |
| --- | --- | --: | --: | --: | --: |
| faster-whisper | large-v3-turbo | 5.9% | 0.25 | 2.0시간 | 3.3GB |
| whisper.cpp | large-v3-turbo | 7.3% | 0.33 | 2.6시간 | 재지 않음 |
| faster-whisper | large-v3 | 11.6% | 0.39 | 3.1시간 | 4.2GB |
| faster-whisper | small | 19.7% | 0.07 | 0.6시간 | 1.7GB |

- 문장을 또박또박 읽은 짧은 음성이라 실제 회의 녹음의 정확도와는 다를 수 있어요. `large-v3`가 `turbo`보다 나쁜 것도 이 표본에서의 결과예요.
- 빌드나 Ollama가 CPU를 함께 쓸 때는 `large-v3-turbo`의 처리 시간 비율이 faster-whisper 0.30, whisper.cpp 0.60까지 올라갔어요(whisper.cpp 값은 `-nt`를 빼기 전에 쟀어요).
- whisper.cpp의 다른 모델은 `-nt` 옵션 문제를 고친 뒤 다시 재지 않아서 뺐어요.
