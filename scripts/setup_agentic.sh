#!/usr/bin/env bash
# Prostředí pro agentní běh (python -m labeler.agentic) — bez GPU a bez dockeru.
# Instaluje jen to, co potřebuje reader + finalize: pydantic, httpx, stanza
# (CPU torch) a český Stanza model. LLM volání obstarají CLI `claude` a `codex`.
# --worker: jen pro pomocníka společného běhu (labeler.shards) — bez torch a Stanza.
set -euo pipefail
cd "$(dirname "$0")/.."
worker=false
[ "${1:-}" = "--worker" ] && worker=true

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv 2>/dev/null || {
    # Debian/Ubuntu bez python3-venv: venv bez pipu + bootstrap pipu
    rm -rf .venv
    python3 -m venv --without-pip .venv
    curl -sSf https://bootstrap.pypa.io/get-pip.py | .venv/bin/python - -q
  }
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q pydantic==2.10.4 httpx==0.28.1 pytest
if ! $worker; then
  # torch 2.16+ odmítá starší formát, ve kterém jsou modely Stanza 1.11; lemmatizace by se
  # pak ve finalize jen tiše přeskočila.
  .venv/bin/python -m pip install -q 'torch<2.16' --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/python -m pip install -q stanza==1.11.1
  .venv/bin/python -c "import stanza; stanza.download('${STANZA_LANG:-cs}', processors='tokenize,mwt,pos,lemma', verbose=False)"
fi

for cli in claude codex; do
  command -v "$cli" >/dev/null || echo "POZOR: CLI '$cli' není v PATH — fáze, které ho používají, selžou." >&2
done
$worker || .venv/bin/python -c "from labeler.lemma import get_lemmatizer as g; assert g().available"
echo "OK — .venv připraveno. Test: .venv/bin/python -m pytest tests/test_agentic.py -q"
