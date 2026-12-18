"""
Zpracování velkého datasetu po dílech (fáze 2 → 2b → 3 nad hotovou extrakcí).

    python -m labeler.shards split    RUN --source extractions.jsonl --dataset DATASET \
                                          --taxonomy entity_taxonomy.json
    python -m labeler.shards run      RUN [--shards 10] -- --output-mode delta …
    python -m labeler.shards finalize RUN
    python -m labeler.shards export   RUN vystup.zip
    python -m labeler.shards status   RUN

Víc lidí na jednom běhu (každý se svým předplatným):

    python -m labeler.shards claim    RUN --owner jana --count 10   rezervace v gitu
    python -m labeler.shards release  RUN                           vrácení nezačatých
    python -m labeler.shards pack     RUN dily.zip                  volné díly pro pomocníka
    python -m labeler.shards results  RUN vysledky.zip              hotové díly od pomocníka
    python -m labeler.shards merge    RUN vysledky.zip              zařazení k hlavnímu běhu

Pomocník dělá jen kritika a revizi. Lemmatizaci a finalizaci dopočítá hlavní běh:
hlasování o kategoriích potřebuje celý korpus, takže hotové exporty spojit nejde.

Proč díly: `labeler.agentic` i `labeler.finalize` drží celý dataset v paměti, což
u stovek tisíc dokumentů nejde. Díl je samostatná checkpoint složka, takže kritik
a revizor běží beze změny; navíc se fáze překrývají (kritik na dílu N, revizor na
N−1, lemmatizace na N−2).

Finalizace dává stejné záznamy jako `labeler.main finalize` nad celým datasetem
(hlídá to tests/test_shards.py), jen ve dvou průchodech:

  1. po dílech: sloučení s kritikou, pozice, lemmata, spojení chunků
     → records.jsonl.gz + tallies.json.gz (hlasy o kategoriích, četnost slov)
  2. po dílech s globálními součty: hlasování o kategoriích a normalizace.

Druhý průchod lze kdykoli zopakovat nad libovolnou množinou hotových dílů. Hlasuje
se přes celý korpus, takže se export po přidání dalších dílů může mírně změnit.

Dokumenty se do dílů rozdělují podle otisku ID: každý díl je náhodný vzorek
datasetu a chunky jednoho dokumentu jsou vždy pohromadě.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gc
import gzip
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Optional

logger = logging.getLogger("labeler.shards")

STAGES = ("critic", "revise", "records")
STAGE_BACKEND = {"critic": "codex", "revise": "claude"}
# Přes tento podíl nepovedených položek v dílu se běh zastaví: u modelu nebo
# limitu se něco změnilo a další díly by se jen zkazily.
MAX_BAD_SHARE = 0.02
GIVE_UP_MARK = "BEZ kritické validace"  # viz agentic.phase_critic.give_up


# ---------------------------------------------------------------------------
# Soubory
# ---------------------------------------------------------------------------


def _read_jsonl_gz(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _write_gz(path: Path, lines: Iterable[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for line in lines:
            f.write(line)
    tmp.replace(path)


def _jsonl(records: Iterable[dict]) -> Iterator[str]:
    for r in records:
        yield json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Run:
    """Složka běhu: manifest, taxonomie a díly."""

    def __init__(self, root: Path):
        self.root = root
        self.manifest_path = root / "manifest.json"
        self.manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists() else {}
        )

    @property
    def id(self) -> str:
        """Kód běhu do veřejných rezervací: stejný na všech kopiích, neprozradí dataset."""
        m = self.manifest
        key = json.dumps([m["dataset"], m["items"], m["shards"]], ensure_ascii=False)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]

    @property
    def stages(self) -> tuple[str, ...]:
        return tuple(self.manifest.get("stages", STAGES))

    @property
    def owner(self) -> Optional[str]:
        """Přezdívka, pod kterou si tahle kopie běhu rezervuje díly."""
        path = self.root / "owner"
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    @property
    def shards(self) -> list[Path]:
        return [self.root / "shards" / s["name"] for s in self.manifest["shards"]]

    def save(self) -> None:
        _write_json(self.manifest_path, self.manifest)

    def done(self, shard: Path, stage: str) -> bool:
        return (shard / f"{stage}.done.json").exists()

    def untouched(self, shard: Path) -> bool:
        return (shard / "extractions.jsonl").exists() and not (shard / "critic_results.jsonl").exists()

    def finished(self) -> list[Path]:
        return [s for s in self.shards if self.done(s, "records")]


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------


def _base_id(item_id: str) -> str:
    return item_id.rsplit("#chunk", 1)[0]


def cmd_split(args: argparse.Namespace) -> int:
    root: Path = args.run
    if (root / "manifest.json").exists():
        raise SystemExit(f"{root} už je rozdělený; pro nové dělení zvol jinou složku.")
    marker = f'"source_dataset":{json.dumps(args.dataset, ensure_ascii=False)}'.encode()

    # 1. průchod: kde v souboru leží který dokument (do paměti jen ID a pozice).
    offsets: dict[str, list[int]] = defaultdict(list)
    with open(args.source, "rb") as f:
        pos = 0
        for line in f:
            if marker in line:
                offsets[_base_id(json.loads(line)["item_id"])].append(pos)
            pos += len(line)
    items = sum(map(len, offsets.values()))
    if not items:
        raise SystemExit(f"V {args.source} není žádný záznam datasetu {args.dataset!r}.")

    # Pořadí podle otisku = náhodný vzorek, ale vždy stejný.
    order = sorted(offsets, key=lambda b: hashlib.sha256(b.encode()).digest())
    target: dict[int, int] = {}  # pozice řádku → díl
    sizes = [0]
    for base in order:
        if sizes[-1] >= args.shard_items:
            sizes.append(0)
        for p in offsets[base]:
            target[p] = len(sizes) - 1
        sizes[-1] += len(offsets[base])

    # 2. průchod: rozepsat řádky beze změny, v pořadí zdroje.
    tmp = root / "shards.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    names = [f"{i:04d}" for i in range(1, len(sizes) + 1)]
    outs = []
    try:
        for name in names:
            (tmp / name).mkdir(parents=True)
            shutil.copyfile(args.taxonomy, tmp / name / "entity_taxonomy.json")
            outs.append(open(tmp / name / "extractions.jsonl", "wb"))
        with open(args.source, "rb") as f:
            for p in sorted(target):
                f.seek(p)
                outs[target[p]].write(f.readline())
    finally:
        for o in outs:
            o.close()
    written = sum(
        sum(1 for _ in open(tmp / n / "extractions.jsonl", "rb")) for n in names
    )
    if written != items:
        raise SystemExit(f"Rozdělení nesedí: {items} záznamů ve zdroji, {written} v dílech.")
    shutil.copyfile(args.taxonomy, root / "entity_taxonomy.json")
    tmp.rename(root / "shards")
    run = Run(root)
    run.manifest = {
        "dataset": args.dataset, "source": str(args.source.resolve()),
        "items": items, "documents": len(offsets), "shard_items": args.shard_items,
        "flags": None,
        "shards": [{"name": n, "items": s} for n, s in zip(names, sizes)],
    }
    run.save()
    print(f"{args.dataset}: {items} záznamů ({len(offsets)} dokumentů) → {len(names)} dílů v {root}")
    return 0


# ---------------------------------------------------------------------------
# 1. průchod finalizace (po dílech, nezávisle na zbytku korpusu)
# ---------------------------------------------------------------------------

# Stejná definice slova jako category_vote._contains_word: souvislý běh znaků,
# pro které platí str.isalnum() (\w bez podtržítka).
_WORD_RE = re.compile(r"[^\W_]+")


def build_records(shard: Path) -> dict:
    """extractions + critic_results → records.jsonl.gz + tallies.json.gz."""
    from .category_vote import CorpusCategoryStats
    from .finalize import _merge_chunk_final_records, build_final_record
    from .io_utils import read_jsonl
    from .lemma import apply_lemmas_to_records, get_lemmatizer
    from .schemas import CriticResult, ExtractorResult

    critics = {
        r["item_id"]: CriticResult(**r) for r in read_jsonl(shard / "critic_results.jsonl")
    }
    records, examples = [], []
    for rec in read_jsonl(shard / "extractions.jsonl"):
        ex = ExtractorResult(**rec)
        cr = critics.get(ex.item_id)
        if cr is None:
            raise RuntimeError(f"{shard.name}: {ex.item_id} nemá kritiku")
        final, example = build_final_record(ex, cr)
        records.append(final)
        if example is not None and len(examples) < 20:
            examples.append(example)

    # Finalize bez lemmatizeru tiše ponechá kopie textu; u velkého běhu by se na
    # to přišlo až na konci, proto je to tady chyba.
    lemmatizer = get_lemmatizer()
    if not lemmatizer.available:
        raise RuntimeError("Stanza není dostupná (viz scripts/setup_agentic.sh)")
    lemma = apply_lemmas_to_records(records, lemmatizer)
    records = _merge_chunk_final_records(records)

    stats = CorpusCategoryStats.build(records)
    words: Counter[str] = Counter()
    for text in stats._texts_cf:
        words.update(set(_WORD_RE.findall(text)))
    _write_gz(shard / "records.jsonl.gz", _jsonl(records))
    _write_gz(shard / "tallies.json.gz", [json.dumps({
        "n_docs": stats.n_docs, "counts": stats.counts, "words": words,
        "lemma": lemma.to_dict(), "examples": examples,
    }, ensure_ascii=False)])
    return {"documents": len(records), "lemmas_changed": lemma.lemmas_changed}


def pack_work(shard: Path) -> None:
    """Zabalí pracovní soubory dílu do work.zip a po ověření je smaže."""
    files = sorted(
        p for p in shard.rglob("*") if p.is_file() and (
            p.name in ("extractions.jsonl", "critic_results.jsonl")
            or p.suffix == ".log" or "agentic" in p.relative_to(shard).parts
        )
    )
    tmp = shard / "work.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(shard))
    with zipfile.ZipFile(tmp) as z:
        sizes = {i.filename: i.file_size for i in z.infolist()}
        if z.testzip() is not None or any(
            sizes.get(str(p.relative_to(shard))) != p.stat().st_size for p in files
        ):
            raise RuntimeError(f"{tmp}: archiv nesedí se soubory, nic nemažu")
    tmp.replace(shard / "work.zip")
    for p in files:
        p.unlink()
    shutil.rmtree(shard / "agentic", ignore_errors=True)


# ---------------------------------------------------------------------------
# run — tři překrývající se fáze
# ---------------------------------------------------------------------------


class Stop(Exception):
    """Běh se má čistě zastavit; hotová práce zůstává a příště se naváže."""


class CapReached(Exception):
    """Fáze došla na strop limitu předplatného a nemá čekat na reset."""


class Runner:
    def __init__(self, run: Run, shards: list[Path], flags: list[str], args):
        self.run, self.shards, self.flags = run, shards, flags
        self.code = _code_hash()
        self.caps = {"codex": args.max_codex_pct, "claude": args.max_claude_pct}
        self.min_disk = args.min_disk_gb * 1e9
        self.min_mem = args.min_mem_gb * 1e9
        self.stop_at_cap = args.stop_at_cap
        self.ended: set[str] = set()  # fáze, které už další díl nedodají
        self.retry_wait_s = 300.0
        self.stop = threading.Event()
        self.reason = ""
        self.changed = threading.Condition()

    # --- pomocné ---------------------------------------------------------

    def note(self, msg: str) -> None:
        stamp = dt.datetime.now(dt.timezone.utc).astimezone(_prague()).strftime("%d.%m. %H:%M:%S %Z")
        with open(self.run.root / "status.log", "a", encoding="utf-8") as f:
            f.write(f"{stamp}  {msg}\n")
        logger.info(msg)

    def halt(self, reason: str) -> None:
        if not self.stop.is_set():
            self.reason = reason
            self.note(f"STOP: {reason}")
            self.stop.set()
        with self.changed:
            self.changed.notify_all()

    def sleep(self, seconds: float) -> None:
        if self.stop.wait(max(0.0, seconds)):
            raise Stop

    def check_resources(self) -> None:
        free = shutil.disk_usage(self.run.root).free
        if free < self.min_disk:
            raise Stop(f"málo místa na disku ({free / 1e9:.1f} GB)")
        for _ in range(10):
            avail = _available_memory()
            if avail is None or avail >= self.min_mem:
                return
            self.sleep(30)
        raise Stop(f"málo volné paměti ({avail / 1e9:.1f} GB)")

    def wait_for_quota(self, backend: str) -> Optional[float]:
        """Nad stropem limitu počká na reset, nebo fázi ukončí (stop_at_cap).
        Vrací vyčerpaná %."""
        from .limits import read_usage

        while True:
            usage = read_usage(backend)
            if usage is None or usage.percent < self.caps[backend]:
                return usage.percent if usage else None
            if self.stop_at_cap:
                raise CapReached(
                    f"{backend} je na {usage.percent:.0f} % týdenního limitu "
                    f"(strop {self.caps[backend]:.0f} %)"
                )
            left = (usage.resets_at - dt.datetime.now(dt.timezone.utc)).total_seconds() + 120
            self.note(
                f"{backend}: {usage.percent:.0f} % týdenního limitu (strop "
                f"{self.caps[backend]:.0f} %), čekám do "
                f"{usage.resets_at.astimezone(_prague()):%d.%m. %H:%M}"
            )
            self.sleep(min(max(left, 60), 1800))  # průběžně: reset může přijít dřív

    def call(self, shard: Path, log: str, cmd: list[str]) -> int:
        with open(shard / log, "ab") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", *cmd], stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while proc.poll() is None:
                if self.stop.is_set():
                    _signal_group(proc, signal.SIGINT)
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        _signal_group(proc, signal.SIGKILL)
                    raise Stop
                time.sleep(0.5)
        return proc.returncode

    # --- fáze ------------------------------------------------------------

    def agent_stage(self, shard: Path, stage: str) -> dict:
        backend = STAGE_BACKEND[stage]
        if _code_hash() != self.code:  # agent se spouští z disku, ne z paměti
            raise Stop("kód zadání se za běhu změnil (přepnutá větev nebo pull?)")
        before = self.wait_for_quota(backend)
        for attempt in range(1, 4):
            code = self.call(shard, f"{stage}.log", [
                "labeler.agentic", stage, "--checkpoint-dir", str(shard), *self.flags,
            ])
            if code == 0:
                missing = _missing_critics(shard) if stage == "critic" else 0
                if not missing:
                    break
                self.note(f"critic {shard.name}: {missing} položek bez kritiky, doplňuji")
                continue
            if code != 2:
                raise Stop(f"{stage} {shard.name}: chyba {code}, viz {shard / (stage + '.log')}")
            # 2 = backend odmítá: buď limit (počká wait_for_quota), nebo výpadek.
            self.note(f"{stage} {shard.name}: {backend} odmítá volání (pokus {attempt}/3)")
            self.sleep(self.retry_wait_s)
            self.wait_for_quota(backend)
        else:
            raise Stop(f"{stage} {shard.name}: nedokončeno ani napotřetí, viz {stage}.log")
        quality = self.check_quality(shard, stage)
        usage = _agent_usage(shard, stage)
        if stage == self.run.stages[-1]:
            pack_work(shard)
        return {
            **quality, **usage, "limit_pct_before": before, "cli": _cli_version(backend),
        }

    def check_quality(self, shard: Path, stage: str) -> dict:
        from .io_utils import read_jsonl

        path = shard / "critic_results.jsonl"
        total = sum(1 for _ in open(shard / "extractions.jsonl", "rb"))
        status: Counter[str] = Counter()
        given_up = pending = 0
        for r in read_jsonl(path):
            status[r["status"]] += 1
            given_up += GIVE_UP_MARK in r["reasoning"]
            pending += r["status"] != "ok" and r.get("extractor_revised") is None
        bad = given_up if stage == "critic" else pending
        if bad > max(1, MAX_BAD_SHARE * total):
            if stage == "critic":  # ať nové spuštění díl zkritizuje znovu
                path.rename(path.with_name(f"critic_results.bad-{int(time.time())}.jsonl"))
            raise Stop(f"{stage} {shard.name}: {bad} z {total} položek se nepovedlo")
        return {"items": total, "failed": bad, "status": dict(status)}

    def records_stage(self, shard: Path) -> dict:
        code = self.call(shard, "records.log", [
            "labeler.shards", "_records", str(self.run.root), shard.name,
        ])
        if code:
            raise Stop(f"lemmatizace {shard.name}: chyba {code}, viz {shard / 'records.log'}")
        pack_work(shard)
        return {}

    def work(self, stage: str) -> None:
        stages = self.run.stages
        previous = stages[stages.index(stage) - 1] if stage != stages[0] else None
        try:
            for shard in self.shards:
                if self.run.done(shard, stage):
                    continue
                with self.changed:
                    while previous and not self.run.done(shard, previous):
                        if self.stop.is_set() or previous in self.ended:
                            return
                        self.changed.wait(5)
                if self.stop.is_set():
                    return
                self.check_resources()
                t0 = time.time()
                info = (
                    self.records_stage(shard) if stage == "records"
                    else self.agent_stage(shard, stage)
                )
                info = {"stage": stage, "shard": shard.name, "seconds": round(time.time() - t0), **info}
                _write_json(shard / f"{stage}.done.json", info)
                with open(self.run.root / "progress.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(info, ensure_ascii=False) + "\n")
                self.note(f"{stage} {shard.name} hotovo za {info['seconds'] / 60:.1f} min")
                with self.changed:
                    self.changed.notify_all()
        except CapReached as e:  # ostatní fáze dodělají, co už mají připravené
            self.note(f"{stage} končí: {e}")
        except Stop as e:
            if str(e):
                self.halt(str(e))
        except Exception as e:  # noqa: BLE001 — vlákno nesmí zmizet potichu
            logger.exception(stage)
            self.halt(f"{stage}: {type(e).__name__}: {e}")
        finally:
            with self.changed:
                self.ended.add(stage)
                self.changed.notify_all()

    def start(self) -> int:
        threads = [
            threading.Thread(target=self.work, args=(s,), name=s) for s in self.run.stages
        ]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(1)  # s timeoutem, ať se doručí signály
        return 1 if self.stop.is_set() else 0


def _prague():
    from zoneinfo import ZoneInfo

    return ZoneInfo("Europe/Prague")


def _available_memory() -> Optional[int]:
    try:
        with open("/proc/meminfo") as f:
            return next(int(l.split()[1]) * 1024 for l in f if l.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _missing_critics(shard: Path) -> int:
    from .io_utils import read_jsonl

    wanted = {r["item_id"] for r in read_jsonl(shard / "extractions.jsonl")}
    return len(wanted - {r["item_id"] for r in read_jsonl(shard / "critic_results.jsonl")})


def _cli_version(backend: str) -> str:
    """Verze CLI do záznamu dílu: jeho vestavěný prompt se může během týdnů změnit."""
    try:
        return subprocess.run(
            [backend, "--version"], capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "?"


def procedure_hash(flags: list[str]) -> str:
    """Otisk všeho, co rozhoduje o výsledku dílu: zadání fází, modely, dávky a
    zápis grafů. Díly s různým otiskem by nebyly srovnatelné."""
    import inspect

    from . import agentic, delta
    from .taxonomy import load_taxonomy_if_exists

    taxonomy = load_taxonomy_if_exists()
    parts = [inspect.getsource(delta)]
    for stage in STAGES[:2]:
        args = agentic.build_parser().parse_args([stage, *flags])
        is_delta, allowed = agentic._modes(args, taxonomy)
        parts += [
            agentic.build_instructions(
                stage, taxonomy, delta=is_delta, normalize=allowed is not None),
            repr(agentic.make_backend(stage, args)),
            repr(agentic._batch_size(stage, args, delta=is_delta)),
        ]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]


def _code_hash() -> str:
    """Otisk souborů, které určují zadání a které si každý díl načítá znovu."""
    here = Path(__file__).parent
    return hashlib.sha256(
        b"".join((here / f"{n}.py").read_bytes() for n in ("agentic", "delta", "prompts"))
    ).hexdigest()


def _agent_usage(shard: Path, stage: str) -> dict:
    from .agentic import USAGE_KEYS
    from .io_utils import read_jsonl

    total: Counter = Counter()
    for r in read_jsonl(shard / "agentic" / "runs.jsonl"):
        if r["phase"] == stage:
            total["calls"] += 1
            for k in ("cost_usd", *USAGE_KEYS):
                total[k] += r.get(k) or 0
    return {"usage": dict(total)}


# ---------------------------------------------------------------------------
# Spolupráce — rezervace dílů a výměna zipů
# ---------------------------------------------------------------------------


def _claims(run: Run):
    from .claims import Claims

    return Claims(Path(__file__).resolve().parent.parent, run.id)


def _my_shards(run: Run) -> list[Path]:
    """Díly, které smí tahle kopie počítat: bez rezervací všechny, jinak jen vlastní
    (a ty, které už má rozpracované nebo dovezené)."""
    from .claims import ClaimError

    claims = _claims(run)
    try:
        claims.fetch()
    except (ClaimError, subprocess.TimeoutExpired, OSError) as e:
        if run.owner:
            raise SystemExit(f"Rezervace nejdou stáhnout, bez nich nejde bezpečně začít.\n{e}")
        return run.shards  # běh jednoho člověka git nepotřebuje
    taken = claims.load()
    if not taken and not run.owner:
        return run.shards
    if not run.owner:
        raise SystemExit("Na běhu pracuje víc lidí. Nejdřív si rezervuj díly: labeler.shards claim")
    return [
        s for s in run.shards
        if taken.get(s.name, {}).get("owner") == run.owner or run.done(s, "critic")
    ]


def cmd_claim(args: argparse.Namespace) -> int:
    run = Run(args.run)
    owner = args.owner or run.owner
    if not owner or not re.fullmatch(r"[a-z0-9-]{2,20}", owner):
        raise SystemExit("Zadej --owner: krátká přezdívka, jen a–z, 0–9 a pomlčka (bude veřejná v gitu).")
    if run.owner not in (None, owner):
        raise SystemExit(f"Tahle kopie běhu už patří přezdívce {run.owner!r}.")
    free_here = [s.name for s in run.shards if run.untouched(s)]
    if args.shards:
        wanted = set(args.shards)
        if unknown := wanted - {s.name for s in run.shards}:
            raise SystemExit(f"Neznámé díly: {sorted(unknown)}")
    today = dt.date.today().isoformat()
    got: list[str] = []

    def change(taken: dict) -> dict:
        if args.shards:
            foreign = sorted(n for n in wanted if taken.get(n, {}).get("owner", owner) != owner)
            if foreign:
                raise SystemExit(f"Už je má někdo jiný: {', '.join(foreign)}")
            pick = sorted(wanted - taken.keys())
        else:
            pick = [n for n in free_here if n not in taken][: args.count]
        got[:] = pick
        return {**taken, **{n: {"owner": owner, "at": today} for n in pick}}

    (run.root / "owner").write_text(owner + "\n", encoding="utf-8")
    _claims(run).update(change, f"{run.id}: {owner} rezervuje díly")
    print(f"{owner}: rezervováno {len(got)} dílů {_ranges(got)}" if got else "Žádný další volný díl.")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    run = Run(args.run)
    untouched = {s.name for s in run.shards if run.untouched(s)}  # rozdělané si vlastník nechává
    freed: list[str] = []

    def change(taken: dict) -> dict:
        freed[:] = [n for n, c in taken.items() if c["owner"] == run.owner and n in untouched]
        return {n: c for n, c in taken.items() if n not in freed}

    _claims(run).update(change, f"{run.id}: {run.owner} vrací nezačaté díly")
    print(f"Vráceno {len(freed)} dílů {_ranges(freed)}")
    return 0


def _ranges(names: Iterable[str]) -> str:
    out: list[list[int]] = []
    for n in sorted(map(int, names)):
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{a:04d}" if a == b else f"{a:04d}–{b:04d}" for a, b in out)


# Co o dílu ví pomocník a vrací: vstup, kritika s revizí a záznamy o volání.
_RESULT_FILES = ("critic.done.json", "revise.done.json", "work.zip")


def cmd_pack(args: argparse.Namespace) -> int:
    run = Run(args.run)
    if not run.manifest.get("procedure"):
        raise SystemExit("Postup ještě není daný; spusť nejdřív aspoň jeden díl (run).")
    claims = _claims(run)
    claims.fetch()
    taken = claims.load()
    free = [s for s in run.shards if run.untouched(s) and s.name not in taken]
    root = args.out.stem
    manifest = {**run.manifest, "source": None, "stages": ["critic", "revise"]}
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{root}/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        z.write(run.root / "entity_taxonomy.json", f"{root}/entity_taxonomy.json")
        for s in free:
            for name in ("extractions.jsonl", "entity_taxonomy.json"):
                z.write(s / name, f"{root}/shards/{s.name}/{name}")
    print(f"{args.out}: {len(free)} volných dílů {_ranges(s.name for s in free)}, "
          f"{args.out.stat().st_size / 1e6:.0f} MB")
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    run = Run(args.run)
    ready = [s for s in run.shards if run.done(s, "revise") and (s / "work.zip").exists()]
    if not ready:
        raise SystemExit("Zatím není hotový žádný díl.")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:  # obsah už je zabalený
        z.write(run.manifest_path, "manifest.json")
        z.writestr("owner", run.owner or "")
        for s in ready:
            for name in _RESULT_FILES:
                z.write(s / name, f"shards/{s.name}/{name}")
    print(f"{args.out}: {len(ready)} hotových dílů {_ranges(s.name for s in ready)}, "
          f"{args.out.stat().st_size / 1e6:.0f} MB")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    """Zařadí díly od pomocníka ve stavu „po revizi“; lemmatizaci dodělá `run`."""
    run = Run(args.run)
    claims = _claims(run)
    claims.fetch()
    taken = claims.load()
    merged, skipped = [], []
    with zipfile.ZipFile(args.zip) as z:
        theirs = Run(run.root)
        theirs.manifest = json.loads(z.read("manifest.json"))
        if theirs.id != run.id:
            raise SystemExit("Zip patří k jinému běhu.")
        if theirs.manifest.get("procedure") != run.manifest.get("procedure"):
            raise SystemExit("Díly vznikly jiným postupem (jiné zadání, modely nebo dávky).")
        owner = z.read("owner").decode("utf-8").strip()
        inside = set(z.namelist())
        for shard in run.shards:
            names = {n: f"shards/{shard.name}/{n}" for n in _RESULT_FILES}
            if not inside.issuperset(names.values()):
                continue
            if taken.get(shard.name, {}).get("owner") != owner:
                skipped.append(f"{shard.name} (nemá ho rezervovaný {owner})")
            elif not run.untouched(shard):
                skipped.append(f"{shard.name} (tady už je hotový nebo rozdělaný)")
            else:
                _install_shard(shard, z, names)
                merged.append(shard.name)
    print(f"Zařazeno {len(merged)} dílů {_ranges(merged)}")
    for s in skipped:
        print(f"  přeskočen {s}")
    if merged:
        print("Lemmatizaci dopočítá nejbližší `run` (bez volání modelů).")
    return 0


def _install_shard(shard: Path, z: zipfile.ZipFile, names: dict[str, str]) -> None:
    tmp = shard / "incoming"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    with zipfile.ZipFile(io.BytesIO(z.read(names["work.zip"]))) as work:
        if work.read("extractions.jsonl") != (shard / "extractions.jsonl").read_bytes():
            raise SystemExit(f"{shard.name}: jiný vstup než tady, nic z něj nepřebírám.")
        for info in work.infolist():
            target = (tmp / info.filename).resolve()
            if info.is_dir() or not target.is_relative_to(tmp.resolve()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(work.read(info))
    if missing := _missing_critics(tmp):
        raise SystemExit(f"{shard.name}: {missing} článků nemá kritiku, díl nepřebírám.")
    for p in sorted(tmp.iterdir()):
        if p.name != "extractions.jsonl":
            p.replace(shard / p.name)
    shutil.rmtree(tmp)
    # Značky až nakonec: bez nich se díl bere jako nedokončený.
    for name in ("critic.done.json", "revise.done.json"):
        (shard / name).write_bytes(z.read(names[name]))


def cmd_run(args: argparse.Namespace) -> int:
    run = Run(args.run)
    flags = args.flags
    shards = _my_shards(run)[: args.shards]
    if run.manifest["flags"] is None:
        run.manifest["flags"] = flags
        run.save()
    elif flags and flags != run.manifest["flags"]:
        raise SystemExit(
            "Všechny díly musí projít stejným postupem. Běh začal s přepínači:\n  "
            + " ".join(run.manifest["flags"])
        )
    procedure = procedure_hash(run.manifest["flags"])
    if run.manifest.setdefault("procedure", procedure) != procedure:
        raise SystemExit(
            "Zadání, modely nebo dávky se od začátku běhu změnily "
            f"({run.manifest['procedure']} → {procedure}). Další díly by nebyly "
            "srovnatelné s hotovými; vrať kód, nebo začni nový běh."
        )
    run.save()
    lock = open(run.root / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Nad {run.root} už jeden běh jede.")
    # Souběh nemění výsledek, proto není součástí postupu: poslední hodnota platí.
    extra = ["--parallel", str(args.parallel)] if args.parallel else []
    runner = Runner(run, shards, run.manifest["flags"] + extra, args)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: runner.halt("přerušeno"))
    runner.note(f"start: {len(shards)} dílů, postup: {' '.join(runner.flags) or 'výchozí'}")
    code = runner.start()
    if code == 0:
        left = sum(not run.done(s, run.stages[-1]) for s in shards)
        runner.note(
            f"konec na stropu limitů, zbývá {left} dílů" if left
            else "všechny zadané díly jsou hotové"
        )
    return code


# ---------------------------------------------------------------------------
# 2. průchod finalizace (globální součty → hlasování, normalizace)
# ---------------------------------------------------------------------------


def _corpus_stats_class():
    from .category_vote import CorpusCategoryStats

    class ShardedStats(CorpusCategoryStats):
        """Korpusové statistiky bez textů korpusu v paměti.

        Četnost výrazu v dokumentech se používá jen k porovnání s prahem. Výraz
        nemůže být ve víc dokumentech než jeho nejvzácnější slovo (hranice výrazu
        jsou hranice slov), takže stačí jedno slovo pod prahem. Přesně se počítají
        jen výrazy složené ze samých běžných slov — viz `exact`.
        """

        frequent: frozenset = frozenset()
        exact: dict = {}
        scan = None  # nouzový přesný výpočet pro výraz, který se nepředpočítal

        def text_doc_ratio(self, surface: str) -> float:
            cf = (surface or "").strip().casefold()
            if not cf or not self.n_docs:
                return 0.0
            if not needs_exact_count(cf, self.frequent):
                return 0.0
            if cf not in self.exact:
                self.exact[cf] = self.scan([cf])[cf]
            return self.exact[cf] / self.n_docs

    return ShardedStats


def needs_exact_count(cf: str, frequent: frozenset) -> bool:
    return all(w in frequent for w in _WORD_RE.findall(cf))


def _surfaces(path: Path, frequent: frozenset) -> set[str]:
    found = set()
    for r in _read_jsonl_gz(path):
        for e in r["graph"]["entities"]:
            cf = e["text"].strip().casefold()
            if cf and needs_exact_count(cf, frequent):
                found.add(cf)
    return found


def _count_surfaces(path: Path, surfaces: list[str]) -> Counter:
    from .category_vote import _contains_word

    counts: Counter = Counter()
    for r in _read_jsonl_gz(path):
        if r.get("critic_status") == "reject":
            continue
        text = r["input_text"].casefold()
        counts.update(s for s in surfaces if _contains_word(text, s))
    return counts


_G: dict = {}  # sdílené s potomky přes fork


def _finalize_shard(shard: Path):
    from .category_vote import apply_corpus_votes
    from .finalize import BranchTotals, normalize_records
    from .normalize import NormalizationResult
    from .schemas import SkoGraph

    records = list(_read_jsonl_gz(shard / "records.jsonl.gz"))
    votes = apply_corpus_votes(records, _G["stats"])
    report = NormalizationResult(graph=SkoGraph())
    normalize_records(records, _G["opts"], _G["stats"], report_accumulator=report)
    totals = BranchTotals()
    totals.add(records)
    accepted, rejected = totals.split(records)
    _write_gz(_G["out"] / f"{shard.name}.jsonl.gz", _jsonl(accepted))
    _write_gz(_G["out"] / f"{shard.name}.rejected.jsonl.gz", _jsonl(rejected))
    return votes, report, totals


def load_corpus_stats(shards: list[Path]):
    """Sečte tallies dílů → (statistiky, součet lemmatizace, ukázky oprav)."""
    from .config import CONFIG

    stats = _corpus_stats_class()(
        dominance=CONFIG.category_vote_dominance,
        min_support=CONFIG.category_vote_min_support,
        max_df_ratio=CONFIG.auto_expand_max_df_ratio,
    )
    # Většina klíčů se v korpusu vyskytne jednou — sdílejí jeden Counter na
    # kategorii, jinak by samotné prázdné slovníky zabraly gigabajty.
    single: dict[str, Counter] = {}
    lemma: dict = {}
    examples: list[dict] = []
    words: list[tuple[float, dict]] = []  # (hranice dílu, slova nad ní)
    for shard in shards:
        with gzip.open(shard / "tallies.json.gz", "rt", encoding="utf-8") as f:
            t = json.load(f)
        stats.n_docs += t["n_docs"]
        for key, c in t["counts"].items():
            known = stats.counts.get(key)
            if known is not None:
                stats.counts[key] = known + Counter(c)  # nový objekt, sdílený se nemění
            elif sum(c.values()) == 1:
                cat = next(iter(c))
                stats.counts[key] = single.setdefault(cat, Counter(c))
            else:
                stats.counts[key] = Counter(c)
        for k, v in t["lemma"].items():
            lemma[k] = lemma[k] + v if k in lemma else v
        examples += t["examples"][: 20 - len(examples)]
        # Vzácná slova se dál nenosí: slovo nad prahem v celém korpusu musí být
        # nad touhle (pětkrát nižší) hranicí aspoň v jednom dílu.
        limit = 0.2 * stats.max_df_ratio * t["n_docs"]
        words.append((limit, {w: n for w, n in t["words"].items() if n > limit}))
    # Horní odhad četnosti: kde slovo chybí, počítá se s hranicí dílu.
    stats.frequent = frozenset(
        w for w in set().union(*(common for _, common in words))
        if sum(common.get(w, limit) for limit, common in words)
        > stats.max_df_ratio * stats.n_docs
    )
    lemma["changed_sample"] = lemma.get("changed_sample", [])[:50]
    return stats, lemma, examples


def cmd_finalize(args: argparse.Namespace) -> int:
    from .config import CONFIG
    from .finalize import BranchTotals, branch_summary
    from .main import _build_normalize_opts, build_parser as main_parser
    from .normalize import NormalizationResult
    from .schemas import SkoGraph

    run = Run(args.run)
    shards = run.finished()
    if not shards:
        raise SystemExit("Žádný díl ještě nemá hotové záznamy (fáze records).")
    if not CONFIG.category_vote_enabled:
        raise SystemExit("Finalizace po dílech počítá se zapnutým CATEGORY_VOTE_ENABLED.")
    stats, lemma, examples = load_corpus_stats(shards)
    paths = [s / "records.jsonl.gz" for s in shards]

    out = run.root / "final"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    ctx = mp.get_context("fork")
    _G.update(stats=stats, out=out, opts=_build_normalize_opts(main_parser().parse_args(["finalize"])))

    def scan(surfaces: list[str], mapper=map) -> Counter:
        total: Counter = Counter()
        for c in mapper(_count_surfaces, paths, [surfaces] * len(paths)):
            total.update(c)
        return total

    stats.scan = scan
    gc.freeze()  # potomci sdílejí statistiky; GC by je jinak zkopíroval
    with ctx.Pool(args.jobs) as pool:
        def parallel(fn, *iterables):
            return pool.starmap(fn, zip(*iterables), chunksize=1)

        found = parallel(_surfaces, paths, [stats.frequent] * len(paths))
        surfaces = sorted(set().union(*found))
        stats.exact = {s: 0 for s in surfaces} | dict(scan(surfaces, parallel))
    logger.info(
        f"{len(shards)} dílů, {stats.n_docs} dokumentů, {len(stats.counts)} klíčů, "
        f"{len(stats.frequent)} běžných slov, {len(surfaces)} výrazů spočítáno přesně"
    )

    totals, report, vote = BranchTotals(), NormalizationResult(graph=SkoGraph()), None
    with ctx.Pool(args.jobs) as pool:  # nový pool: potomci musí vidět stats.exact
        for v, r, t in pool.imap(_finalize_shard, shards):
            report.merge(r)
            _merge_totals(totals, t)
            if vote is None:
                vote = v
            else:  # decisions / ambiguous jsou globální, sčítají se jen výskyty
                vote.entities_seen += v.entities_seen
                vote.relabeled += v.relabeled
                vote.relabel_pairs.update(v.relabel_pairs)
                vote.changed_sample += v.changed_sample

    real = branch_summary(
        totals, label="REAL", is_synth=False, vote_summary=vote.to_dict(),
        lemma_summary=lemma, missing_critic=0, revised_examples=examples,
        out_jsonl=Path("final_labels.jsonl"), extraction_file=Path("extractions.jsonl"),
        critic_file=Path("critic_results.jsonl"),
    )
    synth = branch_summary(
        BranchTotals(), label="SYNTH", is_synth=True, vote_summary=None,
        lemma_summary=None, missing_critic=0, revised_examples=[],
        out_jsonl=Path("final_labels_synthetic.jsonl"),
        extraction_file=Path("extractions_synthetic.jsonl"), critic_file=None,
    )
    _write_json(out / "stats.json", {
        "combined_total_items": totals.n_total, "real": real, "synthetic": synth,
        "intermediate_kept": True,
    })
    _write_json(out / "category_vote_report.json", {"real": real["category_vote"]})
    _write_json(out / "normalization_report.json", report.to_dict())
    _write_json(out / "shards.json", [s.name for s in shards])
    print(f"Finalizováno {totals.n_total} dokumentů z {len(shards)} dílů → {out}")
    return 0


def _merge_totals(into, other) -> None:
    for k, v in vars(other).items():
        if isinstance(v, Counter):
            getattr(into, k).update(v)
        else:
            setattr(into, k, getattr(into, k) + v)


# ---------------------------------------------------------------------------
# export — jeden zip se strukturou běhu `labeler.agentic all`, zapisovaný proudem
# ---------------------------------------------------------------------------


def _json_array(records: Iterable[dict]) -> Iterator[str]:
    """Totéž co json.dump(list, indent=2), ale po záznamech."""
    first = True
    for r in records:
        body = json.dumps(r, ensure_ascii=False, indent=2).replace("\n", "\n  ")
        yield ("[\n  " if first else ",\n  ") + body
        first = False
    yield "[]" if first else "\n]"


def cmd_export(args: argparse.Namespace) -> int:
    run = Run(args.run)
    final = run.root / "final"
    if not (final / "shards.json").exists():
        raise SystemExit("Nejdřív pusť finalize.")
    names = json.loads((final / "shards.json").read_text(encoding="utf-8"))
    prefix = f"{args.out.stem}/checkpoints/"
    tmp = args.out.with_name(args.out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:

        def put(name: str, chunks: Iterable[str]) -> None:
            with z.open(prefix + name, "w", force_zip64=True) as f:
                for c in chunks:
                    f.write(c.encode("utf-8"))

        def final_records(suffix: str) -> Iterator[dict]:
            for n in names:
                yield from _read_jsonl_gz(final / f"{n}{suffix}.jsonl.gz")

        def work_lines(member: str) -> Iterator[str]:
            for n in names:
                with zipfile.ZipFile(run.root / "shards" / n / "work.zip") as w:
                    with w.open(member) as f:
                        for line in f:
                            yield line.decode("utf-8")

        z.write(run.root / "entity_taxonomy.json", prefix + "entity_taxonomy.json")
        for name in ("stats.json", "category_vote_report.json", "normalization_report.json"):
            z.write(final / name, prefix + name)
        for stem, suffix in (("final_labels", ""), ("final_labels_rejected", ".rejected")):
            put(f"{stem}.jsonl", _jsonl(final_records(suffix)))
            if not args.no_json:
                put(f"{stem}.json", _json_array(final_records(suffix)))
        for stem in ("final_labels_synthetic", "final_labels_synthetic_rejected"):
            put(f"{stem}.jsonl", [])
            if not args.no_json:
                put(f"{stem}.json", ["[]"])
        put("extractions_synthetic.jsonl", [])
        if not args.no_intermediate:
            for member in ("extractions.jsonl", "critic_results.jsonl"):
                put(member, work_lines(member))
    tmp.replace(args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, {len(names)} dílů")
    return 0


# ---------------------------------------------------------------------------
# status + CLI
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    run = Run(args.run)
    out = {
        "dataset": run.manifest["dataset"], "items": run.manifest["items"],
        "shards": len(run.shards), "flags": run.manifest["flags"],
        "done": {st: sum(run.done(s, st) for s in run.shards) for st in STAGES},
    }
    try:
        claims = _claims(run)
        claims.fetch()
        owners = defaultdict(list)
        for name, c in claims.load().items():
            owners[c["owner"]].append(name)
        out["claims"] = {o: f"{len(n)} dílů: {_ranges(n)}" for o, n in owners.items()}
    except Exception as e:  # noqa: BLE001 — stav běhu musí jít zobrazit i bez gitu
        out["claims"] = f"nejde zjistit: {e}"
    for stage in STAGES[:2]:
        total: Counter = Counter()
        for s in run.shards:
            if run.done(s, stage):
                info = json.loads((s / f"{stage}.done.json").read_text(encoding="utf-8"))
                total.update({"items": info["items"], "seconds": info["seconds"], "failed": info["failed"]})
                total.update(info["usage"])
        if total:
            out[stage] = {k: round(v, 2) for k, v in total.items()}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_records(args: argparse.Namespace) -> int:
    os.nice(10)  # lemmatizace běží na pozadí, přednost mají volání agentů
    # Jedno vlákno (~4 000 znaků/s) stačí; s víc vlákny na sebe při zatíženém stroji
    # čekají a krok je mnohonásobně pomalejší. Musí být před importem torch.
    os.environ["OMP_NUM_THREADS"] = "1"
    print(build_records(args.run / "shards" / args.shard))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="labeler.shards", description="Velký dataset po dílech.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("run", type=Path, help="Složka běhu")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("split", cmd_split, "Rozdělí extrakce jednoho datasetu na díly")
    sp.add_argument("--source", type=Path, required=True, help="extractions.jsonl (může mít víc datasetů)")
    sp.add_argument("--dataset", required=True, help="Hodnota pole source_dataset")
    sp.add_argument("--taxonomy", type=Path, required=True)
    sp.add_argument("--shard-items", type=int, default=1000)
    sp = add("run", cmd_run, "Kritik, revizor a lemmatizace po dílech (lze přerušit a navázat)")
    sp.add_argument("--shards", type=int, default=None, help="Jen prvních N dílů")
    sp.add_argument("--parallel", type=int, default=None, help="Souběžných volání (nemění postup)")
    sp.add_argument("--max-codex-pct", type=float, default=80, help="Nad tolika %% týdenního limitu čekat na reset")
    sp.add_argument("--max-claude-pct", type=float, default=80)
    sp.add_argument("--stop-at-cap", action="store_true", help="Na stropu limitu skončit místo čekání na reset")
    sp.add_argument("--min-disk-gb", type=float, default=8)
    sp.add_argument("--min-mem-gb", type=float, default=1.5)
    sp.epilog = "Za -- následují přepínače pro labeler.agentic, stejné pro všechny díly."
    sp = add("finalize", cmd_finalize, "Finalizace všech hotových dílů")
    sp.add_argument("--jobs", type=int, default=2)
    sp = add("export", cmd_export, "Zip se strukturou běhu `labeler.agentic all`")
    sp.add_argument("out", type=Path)
    sp.add_argument("--no-json", action="store_true", help="Bez final_labels.json (kopie .jsonl jako pole)")
    sp.add_argument("--no-intermediate", action="store_true", help="Bez extractions / critic_results")
    add("status", cmd_status, "Stav běhu jako JSON")
    sp = add("claim", cmd_claim, "Rezervuje volné díly (zápis do větve shard-claims)")
    sp.add_argument("--owner", help="Přezdívka; stačí poprvé")
    sp.add_argument("--count", type=int, default=10)
    sp.add_argument("--shards", nargs="+", help="Konkrétní díly místo prvních volných, např. 0007 0008")
    add("release", cmd_release, "Vrátí vlastní nezačaté díly")
    sp = add("pack", cmd_pack, "Zip s volnými díly pro pomocníka")
    sp.add_argument("out", type=Path)
    sp = add("results", cmd_results, "Zip s hotovými díly pro hlavní běh")
    sp.add_argument("out", type=Path)
    sp = add("merge", cmd_merge, "Zařadí díly od pomocníka")
    sp.add_argument("zip", type=Path)
    sp = add("_records", cmd_records, "(interní) 1. průchod finalizace jednoho dílu")
    sp.add_argument("shard")
    return p


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Oddělí přepínače za `--` ručně: argparse.REMAINDER by spolkl i volby běhu
    napsané za názvem složky."""
    cut = argv.index("--") if "--" in argv else len(argv)
    args = build_parser().parse_args(argv[:cut])
    args.flags = argv[cut + 1:]
    if args.flags:
        # Překlep musí skončit tady: chyba argparse v podprocesu má stejný kód (2)
        # jako odmítnutí backendu a běh by na ni zbytečně čekal.
        from .agentic import build_parser as agentic_parser

        for stage in STAGES[:2]:
            agentic_parser().parse_args([stage, *args.flags])
    return args


def main() -> None:
    args = parse_args(sys.argv[1:])
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    # Taxonomie se čte z checkpoint složky; musí být nastavená před importem configu.
    os.environ["CHECKPOINT_DIR"] = str(args.run.resolve())
    from .claims import ClaimError

    try:
        sys.exit(args.fn(args))
    except ClaimError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
