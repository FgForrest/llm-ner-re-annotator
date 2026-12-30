"""
Stav týdenních limitů předplatného pro dlouhé agentní běhy.

  codex   `codex app-server`, metoda account/rateLimits/read
  claude  `claude -p "/usage"` (textový výpis)

Když stav nejde přečíst, vrací None: běh kvůli tomu nestojí, vyčerpaný limit se
pozná i z návratového kódu 2 příkazu labeler.agentic.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_CLAUDE_RE = re.compile(
    r"Current week \(all models\):\s*(\d+)% used.*?resets\s+"
    r"(?:([A-Z][a-z]{2})\s+(\d{1,2}),\s*(?:(\d{4}),\s*)?)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*\(UTC\)",
)


@dataclass(frozen=True)
class Usage:
    percent: float
    resets_at: dt.datetime  # UTC


def parse_claude_usage(text: str, now: dt.datetime) -> Optional[Usage]:
    m = _CLAUDE_RE.search(text)
    if m is None:
        return None
    pct, month, day, year, hour, minute, ampm = m.groups()
    reset = now.replace(
        hour=int(hour) % 12 + (12 if ampm == "pm" else 0), minute=int(minute or 0),
        second=0, microsecond=0,
    )
    if month:
        reset = reset.replace(month=dt.datetime.strptime(month, "%b").month, day=int(day))
        if year:
            reset = reset.replace(year=int(year))
        elif reset < now - dt.timedelta(days=180):  # reset až v lednu
            reset = reset.replace(year=reset.year + 1)
    elif reset < now:
        reset += dt.timedelta(days=1)
    return Usage(float(pct), reset)


def claude_usage() -> Optional[Usage]:
    with tempfile.TemporaryDirectory(prefix="labeler-limits-") as cwd:
        out = subprocess.run(
            ["claude", "-p", "/usage"], capture_output=True, text=True, timeout=90, cwd=cwd,
            stdin=subprocess.DEVNULL,
        ).stdout
    return parse_claude_usage(out, dt.datetime.now(dt.timezone.utc))


def parse_codex_limits(result: dict) -> Optional[Usage]:
    """Nejvytíženější okno z odpovědi account/rateLimits/read."""
    limits = result.get("rateLimits") or {}
    windows = [w for w in (limits.get("primary"), limits.get("secondary")) if w]
    if not windows:
        return None
    w = max(windows, key=lambda w: w["usedPercent"])
    return Usage(
        float(w["usedPercent"]), dt.datetime.fromtimestamp(w["resetsAt"], dt.timezone.utc)
    )


def codex_usage() -> Optional[Usage]:
    requests = [
        {"id": 1, "method": "initialize",
         "params": {"clientInfo": {"name": "labeler", "version": "1"}}},
        {"method": "initialized"},
        {"id": 2, "method": "account/rateLimits/read"},
    ]
    with subprocess.Popen(
        ["codex", "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True,
    ) as proc:
        killer = threading.Timer(45, proc.kill)
        killer.start()
        try:
            for r in requests:
                proc.stdin.write(json.dumps(r) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                msg = json.loads(line)
                if msg.get("id") == 2:
                    return parse_codex_limits(msg.get("result") or {})
        finally:
            killer.cancel()
            proc.kill()
    return None


def read_usage(backend: str) -> Optional[Usage]:
    """Stav limitu pro backend "claude" | "codex"; None = nepodařilo se zjistit."""
    try:
        return {"claude": claude_usage, "codex": codex_usage}[backend]()
    except Exception as e:  # noqa: BLE001 — informativní údaj, běh nesmí shodit
        logger.warning(f"limit {backend} nejde přečíst: {type(e).__name__}: {e}")
        return None
