# Issue tracker: 로컬 Markdown

이 저장소의 이슈와 스펙은 `.scratch/` 아래 마크다운 파일로 관리해요. 공개 저장소이므로 `.scratch/`에 민감한 정보(키, 개인 녹음 데이터 등)를 적지 않도록 주의해요.

## 규칙

- 기능 하나당 디렉터리 하나: `.scratch/<feature-slug>/`
- 스펙은 `.scratch/<feature-slug>/spec.md`
- 구현 이슈는 티켓 하나당 파일 하나: `.scratch/<feature-slug>/issues/<NN>-<slug>.md` (`01`부터 번호를 매겨요. 여러 티켓을 한 파일에 합치지 않아요)
- 트리아지 상태는 각 이슈 파일 상단의 `Status:` 줄로 기록해요 (역할 문자열은 `triage-labels.md` 참고)
- 댓글과 대화 기록은 파일 하단의 `## Comments` 제목 아래에 덧붙여요

## "이슈 트래커에 게시" 지시를 받았을 때

`.scratch/<feature-slug>/` 아래에 새 파일을 만들어요 (디렉터리가 없으면 먼저 만들어요).

## "관련 티켓을 가져와" 지시를 받았을 때

참조된 경로의 파일을 읽어요. 보통 사용자가 경로나 이슈 번호를 직접 알려줘요.

## Wayfinding 작업

`/wayfinder`에서 사용해요. **맵**은 티켓 하나당 **자식 파일** 하나를 가지는 파일이에요.

- **맵**: `.scratch/<effort>/map.md` (Notes / Decisions-so-far / Fog 본문)
- **자식 티켓**: `.scratch/<effort>/issues/NN-<slug>.md` (`01`부터 번호), 본문에 질문을 적어요. `Type:` 줄은 `research` / `prototype` / `grilling` / `task` 중 하나, `Status:` 줄은 `claimed` / `resolved` 중 하나예요.
- **차단**: 상단의 `Blocked by: NN, NN` 줄. 나열된 파일이 모두 `resolved`여야 진행할 수 있어요.
- **다음 작업 후보(Frontier)**: `.scratch/<effort>/issues/`에서 열려 있고, 차단되지 않았고, 아직 claim되지 않은 파일 중 번호가 가장 낮은 것.
- **Claim**: 작업 전에 `Status: claimed`로 바꾸고 저장해요.
- **Resolve**: `## Answer` 제목 아래에 답을 적고 `Status: resolved`로 바꾼 뒤, `map.md`의 `## Decisions so far` 제목 아래에 요약과 링크를 추가해요.
