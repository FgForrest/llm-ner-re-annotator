#!/usr/bin/env python3
"""
Hlídač dlouhého agentního běhu: pouští `python -m labeler.agentic <args>` znovu,
dokud fáze nedoběhnou, a přečká vyčerpání 5h i týdenního limitu předplatného Claude.

    scripts/agentic_supervise.py --log runs/X/run.log --status runs/X/status.log \
        -- all --data-dir runs/X/data --checkpoint-dir runs/X/checkpoints ...

Chování podle návratového kódu labeler.agentic:
  0      hotovo → konec (exit 0)
  2      backend selhal. Opakuje se JEN když log obsahuje hlášku o 5h limitu
         ("hit your … limit · resets 3:10am (UTC)") — hlídač počká do resetu
         (+ rezerva) a pustí stejný příkaz znovu (běh navazuje). Jakákoli jiná
         příčina (odmítnutý požadavek, odhlášení, síť) → konec s exit 2, aby se
         neopakovala pořád stejná dávka.
  jiný   chyba → konec se stejným kódem.

Pouštěj ho odpojeně od terminálu / session, např.:
    setsid nohup scripts/agentic_supervise.py ... > /dev/null 2>&1 &
Průběh: `tail runs/X/status.log`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
import time
from pathlib import Path

LIMIT_RE = re.compile(
    r"hit your [^\n]*?limit[^\n]*?resets\s+(?:([A-Z][a-z]{2})\s+(\d{1,2}),\s*)?"
    r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*\((UTC)\)",
    re.IGNORECASE,
)


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_reset(text: str, ref: dt.datetime) -> dt.datetime | None:
    """Poslední hláška o limitu v textu → nejbližší budoucí okamžik resetu (UTC)."""
    matches = list(LIMIT_RE.finditer(text))
    if not matches:
        return None
    mon, day, h, m, ampm, _tz = matches[-1].groups()
    hour = int(h) % 12 + (12 if ampm.lower() == "pm" else 0)
    reset = ref.replace(hour=hour, minute=int(m or 0), second=0, microsecond=0)
    if mon:  # týdenní limit: "resets Dec 8, 7am (UTC)"
        month = dt.datetime.strptime(mon, "%b").month
        reset = reset.replace(month=month, day=int(day))
        if reset < ref - dt.timedelta(days=180):
            reset = reset.replace(year=reset.year + 1)
        return max(reset, ref)
    # Hláška nese jen čas; reset je vždy do ~5 h od ní. Čas daleko v minulosti
    # = zítra (přes půlnoc), čas těsně v minulosti = limit už se obnovil.
    if reset < ref - dt.timedelta(hours=6):
        reset += dt.timedelta(days=1)
    return max(reset, ref)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="Log, do kterého se připisuje výstup běhu")
    ap.add_argument("--status", required=True, help="Stručný stavový log hlídače")
    ap.add_argument("--python", default=".venv/bin/python")
    ap.add_argument("--max-restarts", type=int, default=20)
    ap.add_argument("--margin-min", type=int, default=5, help="Rezerva po resetu limitu [min]")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="-- argumenty pro labeler.agentic")
    a = ap.parse_args()
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    log, status = Path(a.log), Path(a.status)
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(msg: str) -> None:
        with open(status, "a", encoding="utf-8") as f:
            f.write(f"{now():%Y-%m-%d %H:%M:%S} UTC  {msg}\n")

    cmd = [a.python, "-m", "labeler.agentic", *args]
    note(f"start: {' '.join(cmd)}")
    for attempt in range(1, a.max_restarts + 2):
        start_size = log.stat().st_size if log.exists() else 0
        with open(log, "ab") as fo:
            code = subprocess.call(cmd, stdout=fo, stderr=subprocess.STDOUT)
        if code == 0:
            note(f"hotovo (běh {attempt})")
            return 0
        with open(log, "rb") as f:
            f.seek(start_size)
            tail = f.read().decode("utf-8", "replace")
        if code != 2:
            note(f"chyba exit={code} (běh {attempt}) — konec, viz {log}")
            return code
        reset = parse_reset(tail, now())
        if reset is None:
            note(f"backend selhal jinak než limitem (běh {attempt}) — konec, viz {log}")
            return 2
        if attempt > a.max_restarts:
            note(f"vyčerpáno {a.max_restarts} restartů — konec")
            return 2
        wake = reset + dt.timedelta(minutes=a.margin_min)
        note(f"5h limit (běh {attempt}) — čekám do {wake:%Y-%m-%d %H:%M} UTC")
        while now() < wake:
            time.sleep(min(300, max(1, (wake - now()).total_seconds())))
        note("pokračuji po resetu limitu")
    return 2


if __name__ == "__main__":
    sys.exit(main())
