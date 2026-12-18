"""Testy delta protokolu a normalizace taxonomie (labeler.delta + labeler.agentic)."""

from __future__ import annotations

import asyncio
import json

import pytest

from labeler import agentic
from labeler.agentic import build_instructions, parse_batch_response
from labeler.config import critic_path, extraction_path
from labeler.delta import apply_delta, compact_graph, describe_changes, foreign_categories
from labeler.io_utils import read_jsonl
from labeler.schemas import CriticResult
from labeler.taxonomy import load_taxonomy_if_exists

from test_agentic import (  # noqa: F401 — workspace je fixture
    TEXT_A, FakeBackend, _args, _extract_answer, _use, workspace,
)

BASE = {
    "entities": [
        {"id": "e1", "text": "ALFA Trek", "category": "PRODUKT"},
        {"id": "e2", "text": "GORE-TEX", "category": "TECHNOLOGIE"},
        {"id": "e7", "text": "membránu", "category": "KOMPONENTA"},
    ],
    "relations": [
        {"subjectId": "e1", "objectId": "e2", "relation": "has_technology"},
        {"subjectId": "e1", "objectId": "e7", "relation": "has_component"},
    ],
}


def _args_delta(**kw):
    return _args(output_mode="delta", normalize_taxonomy=True, **kw)


# ------------------------------------------------------------------ apply_delta


def test_empty_delta_keeps_base():
    g, problems = apply_delta(BASE, {})
    assert (g, problems) == (BASE, [])


def test_delta_drop_relabel_retext_add_link_unlink():
    g, problems = apply_delta(BASE, {
        "drop": ["e7"],
        "relabel": {"e2": "ORGANIZACE"},
        "retext": {"e1": "Bunda ALFA Trek"},
        "add": [{"ref": "n1", "text": "450 g", "category": "HODNOTA"}],
        "unlink": ["r1"],
        "link": [{"s": "e1", "rel": "has_value", "o": "n1"}],
    })
    assert problems == []
    # nové ID přiděluje kód a nekoliduje s dírami v číslování (e7 → e8)
    assert g["entities"] == [
        {"id": "e1", "text": "Bunda ALFA Trek", "category": "PRODUKT"},
        {"id": "e2", "text": "GORE-TEX", "category": "ORGANIZACE"},
        {"id": "e8", "text": "450 g", "category": "HODNOTA"},
    ]
    # r1 zrušena výslovně, r2 spadla s entitou e7
    assert g["relations"] == [{"subjectId": "e1", "objectId": "e8", "relation": "has_value"}]
    assert BASE["entities"][1]["category"] == "TECHNOLOGIE"  # vstup se nemění


def test_delta_add_of_existing_text_reuses_entity():
    g, problems = apply_delta(BASE, {
        "add": [{"ref": "n1", "text": "gore-tex", "category": "ORGANIZACE"}],
        "link": [{"s": "n1", "rel": "part_of", "o": "e1"}],
    })
    assert problems == [] and len(g["entities"]) == 3
    assert g["entities"][1]["category"] == "ORGANIZACE"
    assert {"subjectId": "e2", "objectId": "e1", "relation": "part_of"} in g["relations"]


def test_delta_reports_unknown_references_and_bad_shapes():
    g, problems = apply_delta(BASE, {
        "drop": ["e99"], "relabel": {"e98": "MISTO"}, "unlink": ["r9"],
        "add": [{"ref": "e1", "text": "x", "category": "MISTO"}, "nesmysl"],
        "link": [{"s": "e1", "rel": "is_a", "o": "n5"}], "neznamy": 1,
    })
    assert g == BASE and len(problems) == 7
    assert apply_delta(BASE, [])[1] and apply_delta(BASE, {"drop": "e1"})[1]


def test_compact_graph_and_changes():
    assert compact_graph(BASE).splitlines() == [
        "e1|PRODUKT|ALFA Trek", "e2|TECHNOLOGIE|GORE-TEX", "e7|KOMPONENTA|membránu",
        "r1|e1|has_technology|e2", "r2|e1|has_component|e7",
    ]
    new, _ = apply_delta(BASE, {
        "drop": ["e7"], "relabel": {"e2": "ORGANIZACE"},
        "add": [{"ref": "n1", "text": "450 g", "category": "HODNOTA"}],
        "link": [{"s": "e1", "rel": "has_value", "o": "n1"}],
    })
    assert describe_changes(BASE, new).splitlines() == [
        "smazáno e7|KOMPONENTA|membránu", "změněno z e2|TECHNOLOGIE|GORE-TEX", "přidáno e8",
        "smazána relace e1|has_component|e7", "přidány relace r2",
    ]
    assert describe_changes(BASE, BASE) == "(žádné)"


def test_foreign_categories():
    assert foreign_categories(BASE["entities"], {"PRODUKT"}) == {"TECHNOLOGIE": 1, "KOMPONENTA": 1}
    assert foreign_categories(BASE["entities"], None) == {}


# ------------------------------------------------------------------ prompty


@pytest.fixture()
def taxonomy(workspace):  # noqa: F811
    labels = [
        {"code": c, "description": f"popis {c}", "kind": "ner"}
        for c in ("PRODUKT", "ORGANIZACE", "HODNOTA")
    ]
    (workspace / "entity_taxonomy.json").write_text(json.dumps({
        "version": 1, "mode": "user", "labels": labels,
    }), encoding="utf-8")
    tax = load_taxonomy_if_exists()
    assert tax is not None
    return tax


def test_default_instructions_unchanged(taxonomy):
    s = build_instructions("critic", taxonomy)
    assert "oprav na nejbližší" in s and '"delta"' not in s


def test_delta_and_normalize_instructions_replace_conflicting_rules(taxonomy):
    for phase in ("critic", "revise"):
        s = build_instructions(phase, taxonomy, delta=True, normalize=True)
        assert '"delta"' in s and "oprav na nejbližší" not in s
        assert '"corrected": {' not in s
        assert 'Vrať POUZE validní JSON s klíči "entities"' not in s
    s = build_instructions("revise", taxonomy, delta=True)
    assert "<<ZMĚNY KRITIKA>>" in s and "<<AKTUÁLNÍ VERZE>>" in s and "<<PŮVODNÍ VÝSTUP>>" not in s


def test_broken_delta_is_never_salvaged_as_graph():
    line = (
        '{"key":"r1","base":"critic","delta":{"add":[{"ref":"n1","id":"e1","text":"X",'
        '"category":"MISTO"}],"link":[{"s":"n1",""rel":"is_a","o":"e1"}]}}'
    )
    assert parse_batch_response(line) == {}


# ------------------------------------------------------------------ fáze


def _extract(monkeypatch):
    _use(monkeypatch, FakeBackend(_extract_answer))
    asyncio.run(agentic.phase_extract(_args()))


def _crs():
    return [CriticResult(**r) for r in read_jsonl(critic_path())]


def test_critic_and_revise_delta_roundtrip(workspace, taxonomy, monkeypatch):  # noqa: F811
    _extract(monkeypatch)

    def critic(key, block):
        if "ALFA Trek" not in block:
            return {"status": "revised", "reasoning": "nylon není v taxonomii", "delta": {"drop": ["e2"]}}
        assert "r1|e1|has_technology|e2" in block
        return {"status": "revised", "reasoning": "Chybí hmotnost.", "delta": {
            "relabel": {"e2": "ORGANIZACE"},
            "add": [{"ref": "n1", "text": "450 g", "category": "HODNOTA"}],
            "link": [{"s": "e1", "rel": "has_value", "o": "n1"}],
        }}

    _use(monkeypatch, FakeBackend(critic))
    stats = asyncio.run(agentic.phase_critic(_args_delta()))
    assert (stats.ok, stats.failed) == (2, 0)
    a = next(c for c in _crs() if c.corrected and len(c.corrected.entities) == 3)
    assert [(e.text, e.category) for e in a.corrected.entities] == [
        ("ALFA Trek", "PRODUKT"), ("GORE-TEX", "ORGANIZACE"), ("450 g", "HODNOTA")]
    assert a.corrected.entities[2].start_char == TEXT_A.index("450 g")
    assert len(a.corrected.relations) == 2

    def revise(key, block):
        if "ALFA Trek" not in block:
            return {"reasoning": "souhlas"}  # bez delty = převzít
        assert "změněno z e2|TECHNOLOGIE|GORE-TEX" in block and "e2|ORGANIZACE|GORE-TEX" in block
        return {"delta": {"unlink": ["r2"]}, "reasoning": "bez vazby"}

    _use(monkeypatch, FakeBackend(revise))
    stats = asyncio.run(agentic.phase_revise(_args_delta()))
    assert (stats.ok, stats.failed) == (2, 0)
    for c in _crs():
        assert not foreign_categories(
            [e.model_dump() for e in c.extractor_revised.entities], set(taxonomy.codes))
        n = len(c.corrected.relations)
        assert len(c.extractor_revised.relations) == (n - 1 if n else 0)


def test_foreign_category_is_retried_then_dropped_by_code(workspace, taxonomy, monkeypatch):  # noqa: F811
    _extract(monkeypatch)
    # kritik tvrdí "ok", ačkoli v návrhu zůstaly TECHNOLOGIE / MATERIAL
    lazy = FakeBackend(lambda k, b: {"status": "ok", "reasoning": "V pořádku."})
    _use(monkeypatch, lazy)
    stats = asyncio.run(agentic.phase_critic(_args_delta()))
    assert (stats.ok, stats.failed) == (2, 0) and len(lazy.calls) == 2  # 1 retry
    for c in _crs():
        assert c.status == "revised" and "mimo taxonomii" in c.reasoning
        assert [e.category for e in c.corrected.entities] == ["PRODUKT"]
        assert c.corrected.relations == []

    # revizor vrátí smazanou entitu i s cizí kategorií → stejné pravidlo
    _use(monkeypatch, FakeBackend(lambda k, b: {"reasoning": "nesouhlas", "delta": {"add": [
        {"ref": "n1", "text": "GORE-TEX" if "ALFA" in b else "nylonu", "category": "TECHNOLOGIE"},
    ]}}))
    stats = asyncio.run(agentic.phase_revise(_args_delta()))
    assert stats.ok == 2
    for c in _crs():
        assert [e.category for e in c.extractor_revised.entities] == ["PRODUKT"]


def test_without_normalize_flag_foreign_categories_stay(workspace, taxonomy, monkeypatch):  # noqa: F811
    _extract(monkeypatch)
    _use(monkeypatch, FakeBackend(lambda k, b: {"status": "ok", "reasoning": "V pořádku."}))
    asyncio.run(agentic.phase_critic(_args()))
    assert {c.status for c in _crs()} == {"ok"}
    assert sum(1 for _ in read_jsonl(extraction_path())) == 3


def test_claude_env_is_isolated_from_parent_session(monkeypatch):
    monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "max")
    env = agentic.claude_env()
    assert "CLAUDE_EFFORT" not in env and "CLAUDE_CODE_EFFORT_LEVEL" not in env
    assert env["FORCE_PROMPT_CACHING_5M"] == "1"
    assert agentic.PHASE_DEFAULTS["revise"][2] == "medium"


def test_revise_journal_survives_crash_and_is_merged(workspace, taxonomy, monkeypatch):  # noqa: F811
    _extract(monkeypatch)
    _use(monkeypatch, FakeBackend(lambda k, b: {
        "status": "revised", "reasoning": "x", "delta": {"drop": ["e2"]}}))
    asyncio.run(agentic.phase_critic(_args_delta()))
    journal = critic_path().with_suffix(".journal.jsonl")

    _use(monkeypatch, FakeBackend(lambda k, b: {"reasoning": "souhlas"}))
    merge = agentic._merge_revisions
    monkeypatch.setattr(agentic, "_merge_revisions", lambda *a: None)  # pád před zapracováním
    asyncio.run(agentic.phase_revise(_args_delta(limit=1)))
    assert journal.exists() and all(c.extractor_revised is None for c in _crs())
    done = {r["item_id"] for r in read_jsonl(journal)}

    monkeypatch.setattr(agentic, "_merge_revisions", merge)
    backend = FakeBackend(lambda k, b: {"reasoning": "souhlas"})
    _use(monkeypatch, backend)
    stats = asyncio.run(agentic.phase_revise(_args_delta()))
    assert done and stats.total == 1  # revize ze žurnálu se neplatí znovu
    assert not journal.exists()
    assert all(c.extractor_revised is not None for c in _crs()) and len(_crs()) == 3
