"""
Rezervace dílů, když na jednom běhu pracuje víc lidí (viz labeler.shards).

Rezervace leží v gitu ve větvi `shard-claims`, jeden JSON na běh:

    {"shards": {"0046": {"owner": "petr", "at": "2026-12-18"}}}

Zámkem je odmítnutý push: zápis vždy navazuje na právě stažený stav, takže ze
dvou souběžných rezervací projde jen první a druhá se zopakuje nad novým stavem.
Pracuje se přímo s objekty gitu — pracovní kopie, index ani aktuální větev se
nemění, protože z nich může zrovna číst běžící zpracování.

Repozitář může být veřejný: do rezervací nepatří název datasetu ani nic z dat,
jen kód běhu, čísla dílů a přezdívky.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Callable

BRANCH = "shard-claims"
REMOTE_REF = f"refs/remotes/origin/{BRANCH}"
# Takhle git hlásí, že mezitím pushnul někdo jiný.
_LOST_RACE = ("[rejected]", "fetch first", "non-fast-forward", "cannot lock ref")


class ClaimError(Exception):
    """Rezervace se nepovedla; text je určený uživateli."""


class Claims:
    def __init__(self, repo: Path, run_id: str):
        self.repo, self.file = repo, f"{run_id}.json"

    def _git(self, *args: str, stdin: str | None = None, check: bool = True):
        p = subprocess.run(
            ["git", "-C", str(self.repo), *args], input=stdin, text=True,
            capture_output=True, timeout=120,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        if check and p.returncode:
            raise ClaimError(f"git {args[0]}: {p.stderr.strip()[-400:]}")
        return p

    def fetch(self) -> None:
        """Stáhne aktuální stav; větev nemusí existovat (nikdo ještě nerezervoval)."""
        if not self._git("ls-remote", "--heads", "origin", BRANCH).stdout.strip():
            self._git("update-ref", "-d", REMOTE_REF, check=False)
            return
        self._git("fetch", "--quiet", "origin", f"+refs/heads/{BRANCH}:{REMOTE_REF}")

    def load(self) -> dict[str, dict]:
        """Díl → {"owner", "at"} podle naposledy staženého stavu."""
        p = self._git("show", f"{REMOTE_REF}:{self.file}", check=False)
        return json.loads(p.stdout)["shards"] if p.returncode == 0 else {}

    def update(self, change: Callable[[dict], dict], message: str) -> dict[str, dict]:
        """Stáhne stav, aplikuje `change` a pushne; při prohraném závodu znovu."""
        for _ in range(8):
            self.fetch()
            before = self.load()
            after = change(dict(before))
            if after == before:
                return before
            commit = self._commit(after, message)
            p = self._git("push", "origin", f"{commit}:refs/heads/{BRANCH}", check=False)
            if p.returncode == 0:
                self._git("update-ref", REMOTE_REF, commit)
                return after
            if not any(s in p.stderr for s in _LOST_RACE):
                raise ClaimError(
                    "Rezervace je připravená, ale push odsud neprošel "
                    f"({p.stderr.strip().splitlines()[-1]}).\nPushni ji ručně:\n"
                    f"  git push origin {commit}:refs/heads/{BRANCH}\n"
                    "Když push odmítne jako zastaralý, spusť celý příkaz znovu."
                )
        raise ClaimError("Rezervace se ani na osmý pokus nedostala do gitu, zkus to za chvíli.")

    def _commit(self, shards: dict, message: str) -> str:
        body = json.dumps({"shards": dict(sorted(shards.items()))}, ensure_ascii=False, indent=1)
        blob = self._git("hash-object", "-w", "--stdin", stdin=body + "\n").stdout.strip()
        parent = self._git("rev-parse", "--verify", "--quiet", REMOTE_REF, check=False).stdout.strip()
        entries = self._git("ls-tree", parent).stdout.splitlines() if parent else []
        entries = [e for e in entries if e.split("\t", 1)[1] != self.file]
        tree = self._git(
            "mktree", stdin="\n".join([*entries, f"100644 blob {blob}\t{self.file}"]) + "\n"
        ).stdout.strip()
        return self._git(
            "commit-tree", tree, *(["-p", parent] if parent else []), "-m", message
        ).stdout.strip()
