"""Testy spolupráce víc lidí na jednom běhu (labeler.claims + labeler.shards)."""

from __future__ import annotations

import shutil
import subprocess
import zipfile

import pytest

from labeler import lemma, shards
from labeler.claims import BRANCH, ClaimError, Claims

from test_shards import (  # noqa: F401 — checkpoint_dir je fixture
    FakeLemmatizer, FakeRunner, _ns, checkpoint_dir, make_corpus, split,
)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def clones(tmp_path):
    """Dva klony jednoho vzdáleného repozitáře."""
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    out = []
    for name in ("a", "b"):
        repo = tmp_path / name
        subprocess.run(["git", "clone", "-q", str(bare), str(repo)], check=True, capture_output=True)
        git(repo, "config", "user.name", name)
        git(repo, "config", "user.email", f"{name}@example.com")
        if name == "a":
            (repo / "kod.txt").write_text("x")
            git(repo, "add", "."), git(repo, "commit", "-qm", "init"), git(repo, "push", "-q", "origin", "HEAD:main")
        out.append(repo)
    return out


def test_race_is_decided_by_push(clones):
    a, b = (Claims(r, "run1") for r in clones)
    a.update(lambda s: {**s, "0001": {"owner": "a", "at": "d"}}, "a")

    raced = []

    def pick_free(taken):
        # mezi stažením a pushem druhého stihne první rezervovat další díl
        if not raced:
            raced.append(1)
            a.update(lambda s: {**s, "0002": {"owner": "a", "at": "d"}}, "a2")
        free = next(n for n in ("0001", "0002", "0003") if n not in taken)
        return {**taken, free: {"owner": "b", "at": "d"}}

    after = b.update(pick_free, "b")
    assert {n: c["owner"] for n, c in after.items()} == {"0001": "a", "0002": "a", "0003": "b"}
    a.fetch()
    assert a.load() == after


def test_claims_do_not_touch_working_copy_and_keep_other_runs(clones):
    a, b = clones
    head = git(a, "rev-parse", "HEAD")
    (a / "rozdelane.txt").write_text("necommitnuto")
    Claims(a, "run1").update(lambda s: {"0001": {"owner": "a", "at": "d"}}, "x")
    Claims(a, "run2").update(lambda s: {"0009": {"owner": "a", "at": "d"}}, "y")
    assert git(a, "rev-parse", "HEAD") == head and git(a, "status", "--porcelain") == "?? rozdelane.txt"
    other = Claims(b, "run1")
    other.fetch()
    assert other.load() == {"0001": {"owner": "a", "at": "d"}}
    assert git(b, "ls-tree", "--name-only", f"origin/{BRANCH}").split() == ["run1.json", "run2.json"]


def test_failed_push_tells_what_to_run(clones):
    repo = clones[0]
    Claims(repo, "run1").update(lambda s: {"0001": {"owner": "a", "at": "d"}}, "x")
    hook = clones[0].parent / "origin.git" / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho zakazano >&2\nexit 1\n")
    hook.chmod(0o755)
    claims = Claims(repo, "run1")
    claims._git = _no_push(claims._git)
    with pytest.raises(ClaimError, match=rf"git push origin [0-9a-f]{{40}}:refs/heads/{BRANCH}"):
        claims.update(lambda s: {}, "x")


def _no_push(original):
    def run(*args, **kw):
        if args[0] == "push":
            return subprocess.CompletedProcess(args, 128, "", "fatal: could not read Username")
        return original(*args, **kw)
    return run


@pytest.fixture()
def team(tmp_path, clones, monkeypatch):
    """Hlavní běh (klon a) a pomocník (klon b, rozbalený `pack`)."""
    monkeypatch.setattr(lemma, "_LEMMATIZER", FakeLemmatizer())
    monkeypatch.setattr("labeler.limits.read_usage", lambda backend: None)
    src = tmp_path / "src"
    make_corpus(src)
    main = split(tmp_path, src)
    main.manifest.update(flags=["--x"], procedure="p1")
    main.save()
    repos = {main.root: clones[0], tmp_path / "pomoc" / "dily": clones[1]}
    monkeypatch.setattr(shards, "_claims", lambda run: Claims(repos[run.root], run.id))
    return main, src, tmp_path / "pomoc"


def claim(run, owner=None, count=10, names=None):
    return shards.cmd_claim(_ns(run=run.root, owner=owner, count=count, shards=names))


def helper_run(team):
    main, src, where = team
    claim(main, "hlavni", 1)
    shards.cmd_pack(_ns(run=main.root, out=where.parent / "dily.zip"))
    zipfile.ZipFile(where.parent / "dily.zip").extractall(where)
    return shards.Run(where / "dily")


def test_whole_round_trip_equals_single_run(team, checkpoint_dir, capsys):  # noqa: F811
    main, src, where = team
    solo_root = shutil.copytree(main.root, where.parent / "solo")
    helper = helper_run(team)
    packed = zipfile.ZipFile(where.parent / "dily.zip").namelist()
    assert not any("shards/0001/" in n for n in packed)  # rezervovaný díl se neposílá
    assert helper.manifest["source"] is None and helper.stages == ("critic", "revise")

    claim(helper, "pomocnik", 2)
    mine = shards._my_shards(helper)
    assert [s.name for s in mine] == ["0002", "0003"]
    r = FakeRunner(helper, src)
    r.shards = mine
    assert r.start() == 0 and {st for st, _ in r.calls} == {"critic", "revise"}
    shards.cmd_results(_ns(run=helper.root, out=where.parent / "vysledky.zip"))
    shards.cmd_merge(_ns(run=main.root, zip=where.parent / "vysledky.zip"))
    assert all(main.done(s, "revise") and not main.done(s, "records") for s in main.shards[1:3])
    assert [s.name for s in shards._my_shards(main)] == ["0001", "0002", "0003"]
    capsys.readouterr()
    shards.cmd_merge(_ns(run=main.root, zip=where.parent / "vysledky.zip"))  # podruhé nic
    assert "Zařazeno 0 dílů" in capsys.readouterr().out

    class LocalRecords(FakeRunner):
        """Místo procesu spočítá 1. průchod finalizace přímo tady."""

        def call(self, shard, log, cmd):
            if cmd[1] == "_records":
                shards.build_records(shard)
            return super().call(shard, log, cmd)

    outputs = []
    for run, todo in ((main, main.shards[:3]), (shards.Run(solo_root), None)):
        checkpoint_dir(run.root)
        runner = LocalRecords(run, src, n=3)
        assert runner.start() == 0
        if run is main:  # za pomocníka se nic nepočítalo podruhé
            assert {s for st, s in runner.calls if st != "records"} == {"0001"}
        shards.cmd_finalize(_ns(run=run.root, jobs=1))
        outputs.append([
            list(shards._read_jsonl_gz(run.root / "final" / f"{n}.jsonl.gz")) for n in ("0001", "0002", "0003")
        ])
    assert outputs[0] == outputs[1] and all(outputs[0])


def test_claim_rules(team, capsys):
    main, src, where = team
    helper = helper_run(team)
    claim(helper, "pomocnik", 1)
    with pytest.raises(SystemExit, match="někdo jiný"):
        claim(main, names=["0002"])
    with pytest.raises(SystemExit, match="patří přezdívce"):
        claim(main, "jiny")
    with pytest.raises(SystemExit, match="přezdívka"):
        claim(shards.Run(where.parent / "run"), "Jan Novák")
    (main.root / "owner").unlink()
    with pytest.raises(SystemExit, match="rezervuj"):
        shards._my_shards(main)  # sdílený běh bez přezdívky se nespustí
    (main.root / "owner").write_text("hlavni")

    # vrátit jde jen nezačatý díl
    claim(main, count=1)
    (main.shards[0] / "critic_results.jsonl").write_text("")
    capsys.readouterr()
    shards.cmd_release(_ns(run=main.root))
    assert "Vráceno 1 dílů 0003" in capsys.readouterr().out
    claims = shards._claims(main)
    assert {n: c["owner"] for n, c in claims.load().items()} == {"0001": "hlavni", "0002": "pomocnik"}


def test_merge_rejects_foreign_or_altered_results(team, capsys):
    main, src, where = team
    helper = helper_run(team)
    claim(helper, "pomocnik", 1)
    r = FakeRunner(helper, src)
    r.shards = shards._my_shards(helper)
    r.start()
    good = where.parent / "v.zip"
    shards.cmd_results(_ns(run=helper.root, out=good))

    def altered(name, edit):
        out = where.parent / name
        with zipfile.ZipFile(good) as a, zipfile.ZipFile(out, "w") as b:
            for i in a.infolist():
                b.writestr(i, edit(i.filename, a.read(i)))
        return _ns(run=main.root, zip=out)

    with pytest.raises(SystemExit, match="jiným postupem"):
        shards.cmd_merge(altered("p.zip", lambda n, d: d.replace(b'"p1"', b'"p2"') if n == "manifest.json" else d))
    capsys.readouterr()
    shards.cmd_merge(altered("o.zip", lambda n, d: b"nekdo" if n == "owner" else d))
    assert "nemá ho rezervovaný nekdo" in capsys.readouterr().out
    source = main.shards[1] / "extractions.jsonl"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="jiný vstup"):
        shards.cmd_merge(_ns(run=main.root, zip=good))
    assert main.untouched(main.shards[1])


def test_public_claims_do_not_leak_dataset(team):
    main, _, _ = team
    claim(main, "hlavni", 2)
    repo = shards._claims(main).repo
    everything = git(repo, "log", "-p", "--format=%B", f"origin/{BRANCH}")
    assert "DS" not in everything.replace("SHARDS", "") and main.id in everything


def test_ranges():
    assert shards._ranges(["0003", "0001", "0002", "0010"]) == "0001–0003, 0010"
    assert shards._ranges([]) == ""
