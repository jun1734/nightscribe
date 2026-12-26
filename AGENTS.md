# 에이전트 지침

## 응답 규칙

- 한국어로 답변해요. 문체는 "~해요"를 써요.

## 프로젝트

Nightscribe: 업무 시간에 녹음하고, 잠자는 동안 분석해서, 원하는 형식으로 기록을 만들어 주는 로컬 도구. 자세한 내용은 `README.md`를 봐요.

## Agent skills

### Issue tracker

로컬 Markdown 이슈 트래커를 써요. 이슈는 `.scratch/<feature-slug>/` 아래에 있어요. 자세한 내용은 `docs/agents/issue-tracker.md`를 봐요.

### Triage labels

기본 트리아지 라벨 다섯 가지를 그대로 써요 (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). 자세한 내용은 `docs/agents/triage-labels.md`를 봐요.

### Domain docs

단일 컨텍스트 구조예요. `GLOSSARY.md`와 `docs/adr/`를 루트에 둬요. 자세한 내용은 `docs/agents/domain.md`를 봐요.
