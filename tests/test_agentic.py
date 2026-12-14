"""Testy agentního běhu (labeler.agentic) — bez sítě, s falešným backendem."""

from __future__ import annotations

import argparse
import asyncio
import json
import re

import pytest

from labeler import agentic
from labeler.agentic import (
    BackendError,
    Completion,
    Task,
    build_instructions,
    make_batches,
    parse_batch_response,
)
from labeler.config import CONFIG, critic_path, extraction_path
from labeler.io_utils import read_jsonl
from labeler.schemas import CriticResult, ExtractorResult

TEXT_A = "Bunda ALFA Trek má membránu GORE-TEX a váží 450 g."
TEXT_B = "Batoh BETA Pack je vyroben z nylonu a pojme 30 litrů."


class FakeBackend:
    """Odpovídá podle `answer(key, block)`; počítá volání."""

    kind = "fake"
    model = "fake-model"
    effort = None

    def __init__(self, answer, fail_first: int = 0):
        self.answer = answer
        self.calls: list[str] = []
        self.fail_first = fail_first

    async def complete(self, system: str, user: str) -> Completion:
        self.calls.append(user)
        if len(self.calls) <= self.fail_first:
            raise BackendError("simulovaný výpadek")
        lines = []
        for key, block in re.findall(
            r'<polozka key="([^"]+)">(.*?)</polozka>', user, flags=re.S
        ):
            obj = self.answer(key, block)
            if obj is not None:
                lines.append(json.dumps({"key": key, **obj}, ensure_ascii=False))
        return Completion(text="\n".join(lines), seconds=0.01)


def _args(**kw) -> argparse.Namespace:
    base = dict(
        limit=None, domain=None, parallel=2, batch_items=None, batch_chars=None,
        max_attempts=2, timeout=5,
    )
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    data = tmp_path / "data"
    ck = tmp_path / "ck"
    data.mkdir()
    ck.mkdir()
    (data / "texty.json").write_text(
        json.dumps(
            [
                {"id": "a", "text": TEXT_A},
                {"id": "b", "text": TEXT_B},
                {"id": "a2", "text": TEXT_A},  # duplicitní text → dedup
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # CONFIG je frozen dataclass — stejný bypass jako v labeler.main.
    old = (CONFIG.data_dir, CONFIG.checkpoint_dir)
    object.__setattr__(CONFIG, "data_dir", data)
    object.__setattr__(CONFIG, "checkpoint_dir", ck)
    monkeypatch.delenv("CHECKPOINT_DIR", raising=False)
    yield ck
    object.__setattr__(CONFIG, "data_dir", old[0])
    object.__setattr__(CONFIG, "checkpoint_dir", old[1])


def _use(monkeypatch, backend) -> None:
    monkeypatch.setattr(agentic, "make_backend", lambda phase, args: backend)


def _extract_answer(key: str, block: str):
    if "ALFA Trek" in block:
        return {
            "entities": [
                {"id": "e1", "text": "ALFA Trek", "category": "PRODUKT"},
                {"id": "e2", "text": "GORE-TEX", "category": "TECHNOLOGIE"},
                {"id": "e3", "text": "není v textu", "category": "PRODUKT"},
            ],
            "relations": [
                {"subjectId": "e1", "objectId": "e2", "relation": "has_technology"},
                {"subjectId": "e1", "objectId": "e3", "relation": "related_to"},
                {"subjectId": "e1", "objectId": "e9", "relation": "related_to"},
            ],
        }
    return {
        "entities": [
            {"id": "e1", "text": "BETA Pack", "category": "PRODUKT"},
            {"id": "e2", "text": "nylonu", "category": "MATERIAL"},
        ],
        "relations": [{"subjectId": "e1", "objectId": "e2", "relation": "made_of"}],
    }


# --------------------------------------------------------------------------- parse


def test_parse_jsonl_fenced_array_and_wrapper():
    assert set(parse_batch_response('{"key":"a","x":1}\n{"key":"b","x":2}')) == {"a", "b"}
    fenced = '```json\n[{"key": "a", "x": {"y": "}"}},\n {"key": "b"}]\n```'
    assert set(parse_batch_response(fenced)) == {"a", "b"}
    wrapped = 'Hotovo:\n{"results": [{"key": "a"}, {"key": "b"}]}'
    assert set(parse_batch_response(wrapped)) == {"a", "b"}
    assert parse_batch_response("žádný json") == {}


def test_make_batches_respects_limits():
    tasks = [Task(key=f"k{i}", block="x" * 100, ingest=lambda o, m: None) for i in range(7)]
    assert [len(b) for b in make_batches(tasks, 3, 10_000)] == [3, 3, 1]
    assert [len(b) for b in make_batches(tasks, 10, 250)] == [2, 2, 2, 1]


def test_instructions_contain_original_prompts_and_placeholders():
    for phase in ("extract", "critic", "revise"):
        s = build_instructions(phase)
        assert "REŽIM DÁVKY" in s and "<<TEXT>>" in s
        assert '"<<' not in s  # zástupné řetězce nejsou obalené uvozovkami
    assert "has_component" in build_instructions("critic")


# --------------------------------------------------------------------------- fáze


def test_extract_dedup_positions_and_resume(workspace, monkeypatch):
    backend = FakeBackend(_extract_answer)
    _use(monkeypatch, backend)
    stats = asyncio.run(agentic.phase_extract(_args()))
    assert (stats.total, stats.ok, stats.failed) == (2, 2, 0)  # 3 položky, 2 unikátní texty

    recs = [ExtractorResult(**r) for r in read_jsonl(extraction_path())]
    assert len(recs) == 3
    by_text = {}
    for r in recs:
        by_text.setdefault(r.input_text, []).append(r)
    assert len(by_text[TEXT_A]) == 2  # duplicitní text dostal kopii výsledku
    a = by_text[TEXT_A][0]
    assert a.model == "fake-model"
    # entita mimo text i relace na ni / na neexistující ID se zahodily
    assert [e.text for e in a.graph.entities] == ["ALFA Trek", "GORE-TEX"]
    assert [r.relation for r in a.graph.relations] == ["has_technology"]
    for e in a.graph.entities:
        assert TEXT_A[e.start_char:e.end_char] == e.text
    assert a.graph.relations[0].relationCs == "má technologii"

    # resume: druhý běh nic nevolá a nic nepřidá
    calls = len(backend.calls)
    stats2 = asyncio.run(agentic.phase_extract(_args()))
    assert stats2.total == 0 and len(backend.calls) == calls
    assert sum(1 for _ in read_jsonl(extraction_path())) == 3


def test_extract_retries_missing_item_in_smaller_batch(workspace, monkeypatch):
    seen: list[str] = []

    def answer(key, block):
        seen.append(key)
        if "BETA Pack" in block and seen.count(key) == 1:
            return None  # napoprvé položku vynechá
        return _extract_answer(key, block)

    backend = FakeBackend(answer)
    _use(monkeypatch, backend)
    stats = asyncio.run(agentic.phase_extract(_args()))
    assert (stats.ok, stats.failed) == (2, 0)
    assert len(backend.calls) == 2


def test_backend_outage_aborts_without_closing_items(workspace, monkeypatch):
    _use(monkeypatch, FakeBackend(_extract_answer))
    asyncio.run(agentic.phase_extract(_args()))

    down = FakeBackend(lambda k, b: {"status": "ok", "reasoning": "x"}, fail_first=99)
    _use(monkeypatch, down)
    stats = asyncio.run(agentic.phase_critic(_args(batch_items=1, parallel=1, max_attempts=5)))
    assert stats.aborted
    assert len(down.calls) == agentic.MAX_CONSECUTIVE_BACKEND_ERRORS

    # i pár selhání pod prahem (zde 2 pokusy jedné dávky) nesmí položky uzavřít
    few = FakeBackend(lambda k, b: {"status": "ok", "reasoning": "x"}, fail_first=99)
    _use(monkeypatch, few)
    stats = asyncio.run(agentic.phase_critic(_args(max_attempts=2)))
    assert stats.aborted and len(few.calls) == 2
    # nic se neuzavřelo jako "reject" — po obnovení se položky zpracují znovu
    assert not critic_path().exists() or sum(1 for _ in read_jsonl(critic_path())) == 0


def test_critic_and_revise_roundtrip(workspace, monkeypatch):
    _use(monkeypatch, FakeBackend(_extract_answer))
    asyncio.run(agentic.phase_extract(_args()))

    def critic_answer(key, block):
        if "ALFA Trek" in block:
            return {
                "status": "revised",
                "reasoning": "Chybí hmotnost.",
                "corrected": {
                    "entities": [
                        {"id": "e1", "text": "ALFA Trek", "category": "PRODUKT"},
                        {"id": "e2", "text": "450 g", "category": "HODNOTA"},
                    ],
                    "relations": [
                        {"subjectId": "e1", "objectId": "e2", "relation": "has_value"}
                    ],
                },
            }
        return {"status": "ok", "reasoning": "V pořádku."}

    critic = FakeBackend(critic_answer)
    _use(monkeypatch, critic)
    stats = asyncio.run(agentic.phase_critic(_args()))
    assert (stats.total, stats.ok) == (2, 2)  # dedup: 3 extrakce, 2 unikátní vstupy
    crs = [CriticResult(**r) for r in read_jsonl(critic_path())]
    assert sorted(c.status for c in crs) == ["ok", "revised", "revised"]
    rev = next(c for c in crs if c.status == "revised")
    assert rev.model == "fake-model" and rev.extractor_revised is None
    assert [e.text for e in rev.corrected.entities] == ["ALFA Trek", "450 g"]
    assert rev.corrected.entities[1].start_char == TEXT_A.index("450 g")

    def revise_answer(key, block):
        assert "Chybí hmotnost." in block and "450 g" in block
        return {
            "entities": [
                {"id": "e1", "text": "ALFA Trek", "category": "PRODUKT"},
                {"id": "e2", "text": "GORE-TEX", "category": "TECHNOLOGIE"},
                {"id": "e3", "text": "450 g", "category": "HODNOTA"},
            ],
            "relations": [
                {"subjectId": "e1", "objectId": "e2", "relation": "has_technology"}
            ],
            "reasoning": "Hmotnost přidána, technologie ponechána.",
        }

    revisor = FakeBackend(revise_answer)
    _use(monkeypatch, revisor)
    stats = asyncio.run(agentic.phase_revise(_args()))
    assert (stats.total, stats.ok) == (1, 1)
    crs = [CriticResult(**r) for r in read_jsonl(critic_path())]
    assert len(crs) == 3
    for c in crs:
        if c.status == "revised":
            assert len(c.extractor_revised.entities) == 3
            assert "Hmotnost přidána" in c.extractor_revised_reasoning
        else:
            assert c.extractor_revised is None

    # idempotence: nic dalšího k revizi
    calls = len(revisor.calls)
    assert asyncio.run(agentic.phase_revise(_args())).total == 0
    assert len(revisor.calls) == calls


def test_critic_gives_up_as_reject_and_bad_status_degrades(workspace, monkeypatch):
    _use(monkeypatch, FakeBackend(_extract_answer))
    asyncio.run(agentic.phase_extract(_args()))

    def critic_answer(key, block):
        if "ALFA Trek" in block:
            return None  # critic položku nikdy nevrátí
        return {"status": "revised", "reasoning": "bez grafu"}  # revised bez corrected

    _use(monkeypatch, FakeBackend(critic_answer))
    stats = asyncio.run(agentic.phase_critic(_args()))
    assert (stats.ok, stats.failed) == (1, 1)
    crs = {c.item_id: c for c in (CriticResult(**r) for r in read_jsonl(critic_path()))}
    assert len(crs) == 3
    statuses = sorted(c.status for c in crs.values())
    assert statuses == ["ok", "reject", "reject"]
    ok = next(c for c in crs.values() if c.status == "ok")
    assert ok.reasoning.startswith("[auto-fix] revised bez corrected")
    assert all(
        "BEZ kritické validace" in c.reasoning for c in crs.values() if c.status == "reject"
    )


def test_parse_salvages_line_with_broken_relation():
    good = '{"key":"b","entities":[],"relations":[]}'
    broken = (
        '{"key":"a","entities":[{"id":"e1","text":"ALFA","category":"PRODUKT"},'
        '{"id":"e2","text":"GORE-TEX","category":"TECHNOLOGIE"}],"relations":['
        '{"subjectId":"e1","objectId":"e2",""relation":"has_technology"},'
        '{"subjectId":"e2","objectId":"e1","relation":"part_of"}]}'
    )
    out = parse_batch_response(broken + "\n" + good)
    assert set(out) == {"a", "b"}
    assert [e["id"] for e in out["a"]["entities"]] == ["e1", "e2"]
    assert [r["relation"] for r in out["a"]["relations"]] == ["part_of"]
    assert out["a"]["_dropped"] == 1
    # rozbitý verdikt kritika se nezachraňuje (zopakuje se)
    assert parse_batch_response('{"key":"c","status":"ok",""reasoning":"x"}') == {}


def test_strip_vectors_streaming_boundaries():
    import io

    doc = {
        "records": [
            {"id": "a", "fields": [{"code": "content", "value": 'text "vector":[ ] uvnitř'}],
             "embeddings": [{"chunks": [{"text": "x", "vector": [0.1, -2e-3, 3]}]}]},
            {"id": "b", "embeddings": [{"vector": [1, 2]}, {"vector": []}]},
        ]
    }
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for size in (1, 3, 7, 64, 10_000):  # hranice bloků kdekoli, i uvnitř klíče
        out = io.BytesIO()
        agentic.strip_vectors(io.BytesIO(raw), out, chunk_size=size)
        got = json.loads(out.getvalue().decode("utf-8"))
        assert got["records"][0]["fields"] == doc["records"][0]["fields"]
        assert got["records"][0]["embeddings"][0]["chunks"][0] == {"text": "x", "vector": []}
        assert got["records"][1]["embeddings"] == [{"vector": []}, {"vector": []}]
