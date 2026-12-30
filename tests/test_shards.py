"""Testy zpracování po dílech (labeler.shards, labeler.limits)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import threading
import zipfile
from pathlib import Path

import pytest

from labeler import agentic, lemma, shards
from labeler.config import CONFIG
from labeler.finalize import run_finalize
from labeler.limits import Usage, parse_claude_usage, parse_codex_limits
from labeler.main import _build_normalize_opts, build_parser as main_parser

LABELS = ("OSOBA", "MISTO", "ORGANIZACE")
WORDS = "na v a se Praha praha Brno Nova nova banka Karel Novák ČEZ e-shop 2017 ministr".split()


class FakeLemmatizer:
    available = True

    def tokens_for(self, text):
        return [(m.start(), m.end(), m.group().lower()[:5]) for m in re.finditer(r"\w+", text)]

    def lemma_of_text(self, text):
        return text.lower()


def _ns(**kw) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def _graph(rnd, text: str) -> dict:
    """Náhodný platný graf; text entit i kategorie se napříč dokumenty perou."""
    ents, spans = [], []
    for m in rnd.sample(list(re.finditer(r"\S+( \S+)?", text)), k=min(6, text.count(" ") // 2)):
        if all(m.end() <= s or m.start() >= e for s, e in spans):
            spans.append(m.span())
            ents.append({"id": f"e{len(ents) + 1}", "text": m.group(),
                         "category": rnd.choices(LABELS, (8, 1, 1))[0]})
    rels = [
        {"subjectId": a["id"], "objectId": b["id"], "relation": rnd.choice(("part_of", "related_to"))}
        for a, b in zip(ents, ents[1:])
    ]
    return {"entities": ents, "relations": rels}


def make_corpus(path: Path, n: int = 90) -> None:
    """extractions.jsonl + critic_results.jsonl: chunky, rejecty, všechny zdroje grafu."""
    rnd = random.Random(7)
    ext, crit = [], []
    for i in range(n):
        base = f"DS:Articles:{i:03d}"
        ids = [f"{base}#chunk{c}" for c in range(3)] if i % 9 == 0 else [base]
        for item_id in ids:
            text = " ".join(rnd.choices(WORDS, k=rnd.randint(8, 30)))
            ext.append({
                "item_id": item_id, "source_dataset": "DS", "input_hash": f"h{i}",
                "input_text": text, "is_synthetic": False, "graph": _graph(rnd, text),
                "model": "m", "latency_ms": 1, "retries": 0, "context": None,
            })
            status = rnd.choices(("ok", "revised", "reject"), (3, 6, 1))[0]
            crit.append({
                "item_id": item_id, "status": status, "reasoning": "důvod",
                "corrected": _graph(rnd, text) if status == "revised" else None,
                "extractor_revised": _graph(rnd, text) if status == "revised" and i % 2 else None,
                "extractor_revised_reasoning": None, "model": "c", "latency_ms": 1,
            })
    path.mkdir(parents=True, exist_ok=True)
    for name, rows in (("extractions", ext), ("critic_results", crit)):
        (path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
            encoding="utf-8",
        )
    (path / "entity_taxonomy.json").write_text(json.dumps({"version": 1, "mode": "user", "labels": [
        {"code": c, "description": c, "kind": "keyphrase" if c == "MISTO" else "ner"} for c in LABELS
    ]}), encoding="utf-8")


@pytest.fixture()
def checkpoint_dir():
    """Nastaví CONFIG.checkpoint_dir (frozen dataclass) a po testu ho vrátí."""
    old = CONFIG.checkpoint_dir
    yield lambda p: object.__setattr__(CONFIG, "checkpoint_dir", p)
    object.__setattr__(CONFIG, "checkpoint_dir", old)


def split(tmp_path: Path, src: Path, **kw) -> shards.Run:
    root = tmp_path / "run"
    shards.cmd_split(_ns(**{
        "run": root, "source": src / "extractions.jsonl", "dataset": "DS",
        "taxonomy": src / "entity_taxonomy.json", "shard_items": 25, **kw,
    }))
    return shards.Run(root)


def give_critics(run: shards.Run, src: Path) -> None:
    """Rozdělí hotové kritiky do dílů, jako by je dopočítali agenti."""
    by_id = {json.loads(l)["item_id"]: l for l in open(src / "critic_results.jsonl", encoding="utf-8")}
    for s in run.shards:
        ids = [json.loads(l)["item_id"] for l in open(s / "extractions.jsonl", encoding="utf-8")]
        (s / "critic_results.jsonl").write_text("".join(by_id[i] for i in ids), encoding="utf-8")


# ------------------------------------------------------------------ split


def test_split_keeps_documents_together_and_other_datasets_out(tmp_path):
    src = tmp_path / "src"
    make_corpus(src)
    lines = open(src / "extractions.jsonl", encoding="utf-8").readlines()
    other = lines[0].replace('"source_dataset":"DS"', '"source_dataset":"JINY"')
    (src / "extractions.jsonl").write_text(other + "".join(lines), encoding="utf-8")

    run = split(tmp_path, src)
    parts = [open(s / "extractions.jsonl", encoding="utf-8").readlines() for s in run.shards]
    assert sorted(l for p in parts for l in p) == sorted(lines)  # nic nechybí, řádky beze změny
    assert run.manifest["items"] == len(lines) and run.manifest["documents"] == 90
    owner = {}
    for i, p in enumerate(parts):
        assert len(p) >= 25 or i == len(parts) - 1
        for l in p:
            assert owner.setdefault(json.loads(l)["item_id"].split("#")[0], i) == i
    with pytest.raises(SystemExit):
        split(tmp_path, src)  # existující běh se nepřepíše


# ------------------------------------------------------------------ finalizace


def test_sharded_finalize_equals_original(tmp_path, checkpoint_dir, monkeypatch):
    monkeypatch.setattr(lemma, "_LEMMATIZER", FakeLemmatizer())
    src = tmp_path / "src"
    make_corpus(src)
    run = split(tmp_path, src)
    assert len(run.shards) >= 4
    give_critics(run, src)

    checkpoint_dir(src)
    run_finalize(
        keep_intermediate=True, write_report=True,
        normalize_opts=_build_normalize_opts(main_parser().parse_args(["finalize"])),
    )
    checkpoint_dir(run.root)
    for s in run.shards:
        shards.build_records(s)
        shards.pack_work(s)
        assert not (s / "critic_results.jsonl").exists()
        (s / "records.done.json").write_text("{}")
    assert shards.cmd_finalize(_ns(run=run.root, jobs=2)) == 0
    out = tmp_path / "vystup.zip"
    shards.cmd_export(_ns(run=run.root, out=out, no_json=False, no_intermediate=False))

    z = zipfile.ZipFile(out)
    read = lambda n: z.read(f"vystup/checkpoints/{n}").decode("utf-8")  # noqa: E731
    for name in ("final_labels.jsonl", "final_labels_rejected.jsonl"):
        original = open(src / name, encoding="utf-8").readlines()
        assert sorted(read(name).splitlines(keepends=True)) == sorted(original) and original
        rows = [json.loads(l) for l in read(name).splitlines()]
        assert read(name.replace(".jsonl", ".json")) == json.dumps(rows, ensure_ascii=False, indent=2)
    for name in ("extractions.jsonl", "critic_results.jsonl"):
        assert sorted(read(name).splitlines()) == sorted(open(src / name, encoding="utf-8").read().splitlines())

    def comparable(d):
        """Bez cest a ukázek (závisí na pořadí dokumentů)."""
        if isinstance(d, dict):
            return {k: comparable(v) for k, v in d.items()
                    if not re.search(r"sample|examples|_file|^critic_file", k)}
        return d

    for name in ("stats.json", "normalization_report.json", "category_vote_report.json"):
        a, b = json.loads(read(name)), json.loads((src / name).read_text(encoding="utf-8"))
        a.pop("synthetic", None), b.pop("synthetic", None)
        assert comparable(a) == comparable(b)
    report = json.loads(read("normalization_report.json"))
    votes = json.loads(read("category_vote_report.json"))["real"]
    # data musí opravdu procvičit korpusové kroky, jinak by shoda nic nedokazovala
    assert votes["relabeled"] and votes["ambiguous_keys"] and report["mentions_expanded"]


def test_exact_counts_are_used_only_for_common_surfaces():
    stats = shards._corpus_stats_class()(max_df_ratio=0.5)
    stats.n_docs, stats.frequent = 10, frozenset({"na", "v"})
    stats.exact = {}
    asked = []
    stats.scan = lambda s: asked.extend(s) or {s[0]: 8}
    assert not stats.is_generic_surface("Praha na")  # jedno vzácné slovo stačí
    assert asked == []
    assert stats.is_generic_surface("Na") and stats.is_generic_surface("na")
    assert asked == ["na"]


def test_records_refuse_missing_critic_or_lemmatizer(tmp_path, monkeypatch):
    src = tmp_path / "src"
    make_corpus(src, n=12)
    run = split(tmp_path, src)
    give_critics(run, src)
    broken = FakeLemmatizer()
    broken.available = False
    monkeypatch.setattr(lemma, "_LEMMATIZER", broken)
    with pytest.raises(RuntimeError, match="Stanza"):
        shards.build_records(run.shards[0])
    p = run.shards[0] / "critic_results.jsonl"
    p.write_text("".join(open(p, encoding="utf-8").readlines()[1:]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="nemá kritiku"):
        shards.build_records(run.shards[0])


# ------------------------------------------------------------------ běh


class FakeRunner(shards.Runner):
    """Místo procesů zapisuje výsledky rovnou; `codes` = vynucené návratové kódy."""

    def __init__(self, run, src, codes=(), give_up=0, n=None, skip=0, stop_at_cap=False):
        super().__init__(run, run.shards[:n], ["--x"], _ns(
            max_codex_pct=80, max_claude_pct=80, min_disk_gb=0, min_mem_gb=0,
            stop_at_cap=stop_at_cap))
        self.critics = {json.loads(l)["item_id"]: json.loads(l)
                        for l in open(src / "critic_results.jsonl", encoding="utf-8")}
        self.codes, self.give_up, self.calls, self.skip = list(codes), give_up, [], skip
        self.retry_wait_s = 0
        self.lock = threading.Lock()

    def call(self, shard, log, cmd):
        with self.lock:
            stage = "records" if cmd[1] == "_records" else cmd[1]
            self.calls.append((stage, shard.name))
            if self.codes:
                return self.codes.pop(0)
        if stage == "critic":
            ids = [json.loads(l)["item_id"] for l in open(shard / "extractions.jsonl", encoding="utf-8")]
            rows = [dict(self.critics[i], extractor_revised=None) for i in ids]
            for r in rows[: self.give_up]:
                r.update(status="reject", reasoning=f"x {shards.GIVE_UP_MARK}")
            rows, self.skip = rows[self.skip:], 0  # napoprvé může část chybět
            (shard / "critic_results.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        elif stage == "revise":
            p = shard / "critic_results.jsonl"
            rows = [json.loads(l) for l in open(p, encoding="utf-8")]
            for r in rows:
                if r["status"] != "ok":
                    r["extractor_revised"] = {"entities": [], "relations": []}
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return 0


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    src = tmp_path / "src"
    make_corpus(src)
    monkeypatch.setattr("labeler.limits.read_usage", lambda backend: None)
    return split(tmp_path, src), src


def test_run_orders_stages_and_resumes(prepared):
    run, src = prepared
    r = FakeRunner(run, src, n=2)
    assert r.start() == 0
    names = [s.name for s in run.shards[:2]]
    for n in names:
        assert [st for st, s in r.calls if s == n] == list(shards.STAGES)
    assert run.finished() == run.shards[:2]
    again = FakeRunner(run, src)
    assert again.start() == 0
    assert not {s for _, s in again.calls} & set(names)  # hotové díly se přeskočí
    assert len(run.finished()) == len(run.shards)


def test_run_retries_backend_outage_then_stops(prepared):
    run, src = prepared
    ok = FakeRunner(run, src, codes=[2, 2], n=1)
    assert ok.start() == 0 and [c for c in ok.calls if c[0] == "critic"] == [("critic", "0001")] * 3
    dead = FakeRunner(run, src, codes=[2] * 9, n=2)
    assert dead.start() == 1 and "napotřetí" in dead.reason
    assert not run.done(run.shards[1], "critic")


def test_run_stops_on_failed_items_and_keeps_evidence(prepared):
    run, src = prepared
    r = FakeRunner(run, src, give_up=5, n=2)
    assert r.start() == 1 and "se nepovedlo" in r.reason
    shard = run.shards[0]
    assert not run.done(shard, "critic") and not (shard / "critic_results.jsonl").exists()
    assert list(shard.glob("critic_results.bad-*.jsonl"))
    assert all(st == "critic" for st, _ in r.calls)


def test_run_waits_at_quota_cap(prepared, monkeypatch):
    run, src = prepared
    reset = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5)
    seen = {"codex": [Usage(81, reset), Usage(3, reset)], "claude": []}
    monkeypatch.setattr(
        "labeler.limits.read_usage", lambda b: seen[b].pop(0) if seen[b] else Usage(3, reset))
    r = FakeRunner(run, src, n=1)
    waits = []
    r.sleep = waits.append
    assert r.start() == 0
    assert waits == [1800]
    assert "81 % týdenního limitu" in (run.root / "status.log").read_text(encoding="utf-8")


def test_low_disk_stops_cleanly(prepared):
    run, src = prepared
    r = FakeRunner(run, src)
    r.min_disk = 1e18
    assert r.start() == 1 and "málo místa" in r.reason and r.calls == []


# ------------------------------------------------------------------ drobnosti


def test_json_array_matches_json_dump():
    for rows in ([], [{"a": [1, {"b": "x\ny"}], "c": {}}], [{"a": 1}, {"b": []}]):
        assert "".join(shards._json_array(rows)) == json.dumps(rows, ensure_ascii=False, indent=2)


def test_parse_limits():
    now = dt.datetime(2026, 12, 30, 12, tzinfo=dt.timezone.utc)
    text = "Current week (all models): 28% used · day 2 of 7 · resets Jan 2, 4pm (UTC)\n"
    assert parse_claude_usage(text, now) == Usage(28, dt.datetime(2027, 1, 2, 16, tzinfo=dt.timezone.utc))
    with_year = "Current week (all models): 0% used · resets Jan 6, 2027, 4pm (UTC)\n"
    assert parse_claude_usage(with_year, now) == Usage(0, dt.datetime(2027, 1, 6, 16, tzinfo=dt.timezone.utc))
    today = "Current week (all models): 9% used · resets 11:30am (UTC)"
    assert parse_claude_usage(today, now).resets_at == dt.datetime(2026, 12, 31, 11, 30, tzinfo=dt.timezone.utc)
    assert parse_claude_usage("nic", now) is None
    codex = {"rateLimits": {"primary": {"usedPercent": 15, "resetsAt": 1798104995}, "secondary": None}}
    assert parse_codex_limits(codex).percent == 15
    assert parse_codex_limits({}) is None


def test_cli_separates_run_options_from_agent_flags():
    a = shards.parse_args(["run", "x", "--shards", "2", "--", "--output-mode", "delta", "--parallel", "8"])
    assert (a.shards, a.flags) == (2, ["--output-mode", "delta", "--parallel", "8"])
    assert shards.parse_args(["run", "x", "--shards", "2"]).flags == []
    with pytest.raises(SystemExit):
        shards.parse_args(["run", "x", "--", "--shards", "2"])  # překlep se pozná hned


def test_run_completes_missing_critics_before_next_stage(prepared):
    run, src = prepared
    r = FakeRunner(run, src, n=1, skip=1)
    assert r.start() == 0
    assert [st for st, _ in r.calls] == ["critic", "critic", "revise", "records"]


def test_run_refuses_changed_procedure(prepared, checkpoint_dir, monkeypatch):
    run, _ = prepared
    checkpoint_dir(run.root)
    started = []
    monkeypatch.setattr(shards.Runner, "start", lambda self: started.append(1) or 0)
    monkeypatch.setattr(shards.signal, "signal", lambda *a: None)
    monkeypatch.setattr(shards, "_my_shards", lambda run: run.shards)  # bez sítě
    argv = ["run", str(run.root), "--", "--output-mode", "delta", "--normalize-taxonomy"]
    assert shards.cmd_run(shards.parse_args(argv)) == 0
    assert shards.cmd_run(shards.parse_args(["run", str(run.root)])) == 0  # navázání
    with pytest.raises(SystemExit, match="stejným postupem"):
        shards.cmd_run(shards.parse_args([*argv, "--parallel", "2"]))
    monkeypatch.setitem(agentic.DELTA_BATCH_DEFAULTS, "critic", (2, 1000))
    with pytest.raises(SystemExit, match="změnily"):
        shards.cmd_run(shards.parse_args(["run", str(run.root)]))
    assert len(started) == 2


def test_stop_at_cap_ends_stage_and_lets_others_finish(prepared, monkeypatch):
    run, src = prepared
    reset = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=3)
    # revizor smí udělat jeden díl, kritik dva
    seen = {"codex": [10, 20, 61], "claude": [10, 60]}
    monkeypatch.setattr("labeler.limits.read_usage", lambda b: Usage(seen[b].pop(0), reset))
    r = FakeRunner(run, src, stop_at_cap=True)
    r.caps = {"codex": 60, "claude": 60}
    r.sleep = lambda s: pytest.fail("na stropu se nemá čekat")
    assert r.start() == 0
    done = [[s.name for s in run.shards if run.done(s, st)] for st in shards.STAGES]
    assert done == [["0001", "0002"], ["0001"], ["0001"]]
