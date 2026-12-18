#!/usr/bin/env python3
"""
Kontrola hotového běhu proti referenčnímu: stejné soubory, stejné schéma záznamů,
platné invarianty (pozice, relace, triples, taxonomie) a srovnání základních čísel.

    .venv/bin/python scripts/agentic_check_export.py <checkpoints běhu> \
        --reference <checkpoints reference> [--out VALIDACE.md]

Návratový kód: 0 = všechny kontroly prošly, 1 = něco nesedí.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

FINAL = "final_labels.jsonl"
# Bloky závislé na datech: přítomnost určuje taxonomie (kind=keyphrase), resp.
# obsah záznamu — jejich absence není rozdíl formátu.
OPTIONAL = ("keyphrases",)


def read(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def type_paths(value, path: str, out: dict[str, set]) -> None:
    """Cesta v záznamu → množina typů; prvky seznamů se slučují pod `[]`."""
    if isinstance(value, dict):
        out.setdefault(path, set()).add("object")
        for k, v in value.items():
            type_paths(v, f"{path}.{k}", out)
    elif isinstance(value, list):
        out.setdefault(path, set()).add("array")
        for v in value:
            type_paths(v, f"{path}[]", out)
    else:
        out.setdefault(path, set()).add("null" if value is None else type(value).__name__)


def scan(ck: Path) -> dict:
    tax = json.loads((ck / "entity_taxonomy.json").read_text(encoding="utf-8"))
    allowed = {lb.get("remap_to") or lb["code"] for lb in tax["labels"]}
    types: dict[str, set] = {}
    c, cats, status, source, models = Counter(), Counter(), Counter(), Counter(), Counter()
    bad: dict[str, list] = {}

    def fail(kind: str, item: str) -> None:
        bad.setdefault(kind, []).append(item)

    ids = set()
    for rec in read(ck / FINAL):
        iid, text, g = rec["item_id"], rec["input_text"], rec["graph"]
        type_paths(rec, "$", types)
        c["záznamů"] += 1
        c["znaků"] += len(text)
        status[rec["critic_status"]] += 1
        source[rec["final_graph_source"]] += 1
        models[(rec["extractor_model"], rec["critic_model"])] += 1
        if iid in ids:
            fail("duplicitní item_id", iid)
        ids.add(iid)
        ents = {e["id"]: e for e in g["entities"]}
        if len(ents) != len(g["entities"]):
            fail("duplicitní ID entit", iid)
        for e in g["entities"]:
            c["entit"] += 1
            cats[e["category"]] += 1
            if text[e["start_char"]:e["end_char"]] != e["text"]:
                fail("pozice entity nesedí na text", iid)
            if e["category"] not in allowed:
                fail("kategorie mimo taxonomii", f"{iid}: {e['category']}")
        c["relací"] += len(g["relations"])
        if any(r["subjectId"] not in ents or r["objectId"] not in ents for r in g["relations"]):
            fail("relace na neexistující entitu", iid)
        if len(g["triples"]) != len(g["relations"]):
            fail("triples neodpovídají relacím", iid)
        if "chybí nebo tento záznam nebyl" in rec["critic_reasoning"]:
            fail("záznam bez kritiky", iid)
    n_json = len(json.loads((ck / "final_labels.json").read_text(encoding="utf-8")))
    if n_json != c["záznamů"]:
        fail("final_labels.json nemá stejný počet záznamů jako .jsonl", str(n_json))
    stats = json.loads((ck / "stats.json").read_text(encoding="utf-8"))["real"]
    return dict(
        types=types, counts=c, cats=cats, status=status, source=source, models=models,
        bad=bad, stats=stats, labels=len(tax["labels"]),
        files={p.name for p in ck.iterdir() if p.is_file()},
        lemma=(stats.get("stanza_lemma") or {}).get("docs_processed", 0),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    new, ref = scan(a.checkpoints), scan(a.reference)

    def types_of(s: dict) -> dict[str, set]:
        return {
            p: t for p, t in s["types"].items()
            if not any(p.startswith(f"$.{o}") for o in OPTIONAL)
        }

    nt, rt = types_of(new), types_of(ref)
    # null je legitimní hodnota volitelných polí — porovnává se zbytek typů.
    type_diff = sorted(
        p for p in nt.keys() & rt.keys() if (nt[p] - {"null"}) and (rt[p] - {"null"})
        and (nt[p] - {"null"}) != (rt[p] - {"null"})
    )
    checks = [
        ("stejná sada výstupních souborů", sorted(ref["files"] - new["files"])),
        ("stejná pole záznamu", sorted(nt.keys() ^ rt.keys())),
        ("stejné typy polí", type_diff),
        ("lemmatizace proběhla", [] if new["lemma"] else ["stanza_lemma chybí"]),
    ]
    for kind in (
        "duplicitní item_id", "duplicitní ID entit", "pozice entity nesedí na text",
        "kategorie mimo taxonomii", "relace na neexistující entitu",
        "triples neodpovídají relacím", "záznam bez kritiky",
        "final_labels.json nemá stejný počet záznamů jako .jsonl",
    ):
        checks.append((f"žádný případ: {kind}", new["bad"].get(kind, [])))

    L = ["# Kontrola exportu proti referenci", "", "| Kontrola | Výsledek |", "|---|---|"]
    for name, problems in checks:
        L.append(f"| {name} | {'v pořádku' if not problems else f'{len(problems)}×: ' + ', '.join(map(str, problems[:5]))} |")
    L += ["", "| Ukazatel | Tento export | Reference |", "|---|---|---|"]

    def per(s, k):
        return round(s["counts"][k] / max(1, s["counts"]["záznamů"]), 1)

    def share(s, key, k):
        return f"{100 * s[key][k] / max(1, s['counts']['záznamů']):.0f} %"

    for label, fn in (
        ("záznamů", lambda s: s["counts"]["záznamů"]),
        ("znaků na záznam", lambda s: round(per(s, "znaků"))),
        ("entit na záznam", lambda s: per(s, "entit")),
        ("relací na záznam", lambda s: per(s, "relací")),
        ("labelů v taxonomii", lambda s: s["labels"]),
        ("opraveno po kritice", lambda s: share(s, "status", "revised")),
        ("graf z revize", lambda s: share(s, "source", "extractor_revised")),
        ("odmítnuto (rejected)", lambda s: s["stats"]["rejected_items"]),
    ):
        L.append(f"| {label} | {fn(new)} | {fn(ref)} |")
    for s, title in ((new, "tento export"), (ref, "reference")):
        tot = max(1, sum(s["cats"].values()))
        L += ["", f"Modely a kategorie — {title}:", ""]
        L += [f"- extrakce `{e}`, kritik `{k}`: {n}" for (e, k), n in s["models"].most_common()]
        L.append("- " + ", ".join(f"{k} {100 * v / tot:.1f} %" for k, v in s["cats"].most_common()))
    report = "\n".join(L) + "\n"
    if a.out:
        a.out.write_text(report, encoding="utf-8")
    print(report)
    return int(any(p for _, p in checks))


if __name__ == "__main__":
    sys.exit(main())
