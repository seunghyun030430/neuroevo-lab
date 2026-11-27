#!/usr/bin/env bash
# SessionStart: 로컬 환경(.venv · uv)을 빠르게 점검한다(네트워크 호출 없음).
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0

notes=()

if ! command -v uv >/dev/null 2>&1; then
  notes+=("없는 도구: uv")
fi

if [ ! -x ".venv/bin/python" ]; then
  notes+=(".venv 없음 (실행: uv sync)")
fi

[ ${#notes[@]} -eq 0 ] && exit 0
msg="환경 점검 경고 — $(IFS='; '; echo "${notes[*]}")"
printf '{"systemMessage":"%s","hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"%s. 실험이나 테스트 전에 해당 항목을 먼저 해결한다."}}\n' "$msg" "$msg"
