"""
Delta protokol agentního běhu: kritik / revizor vrací jen ZMĚNY proti grafu,
který dostal, ne celý graf znovu. Výstupní tokeny jsou většina ceny i času
volání a opsané entity nic nepřidávají. Celý graf složí deterministicky kód,
takže `CriticResult` má stejné schéma jako v plném režimu.

Tvar delty (všechna pole volitelná, chybějící pole = beze změny):

    {"drop":    ["e3"],                                smaž entity (i jejich relace)
     "relabel": {"e5": "ROLE"},                        změň kategorii
     "retext":  {"e7": "přesný text"},                 změň rozsah entity
     "add":     [{"ref": "n1", "text": …, "category": …}],
     "unlink":  ["r2"],                                smaž relace
     "link":    [{"s": "e1", "rel": "is_a", "o": "n1"}]}

Názvy polí se záměrně liší od "entities"/"relations"/"subjectId", aby
tolerantní parsery nemohly rozbitou deltu zaměnit za celý graf.
"""

from __future__ import annotations

from collections import Counter
from typing import Collection, Optional

_FIELDS = {"drop": list, "relabel": dict, "retext": dict, "add": list, "unlink": list, "link": list}


def _line(*parts) -> str:
    return "|".join(str(p) for p in parts).replace("\n", "\\n")


def compact_graph(graph: dict) -> str:
    """Graf do promptu, jeden prvek na řádek: `id|LABEL|text` a
    `id|subjekt|relace|objekt`. Proti JSONu zhruba poloviční počet tokenů.
    ID relací (r1, r2, …) odpovídají číslování v `apply_delta`."""
    return "\n".join(
        [_line(e["id"], e["category"], e["text"]) for e in graph["entities"]]
        + [
            _line(f"r{i}", r["subjectId"], r["relation"], r["objectId"])
            for i, r in enumerate(graph["relations"], 1)
        ]
    ) or "(prázdný)"


def describe_changes(old: dict, new: dict) -> str:
    """Co se mezi dvěma verzemi grafu změnilo (entity se párují podle ID).
    Smazané prvky jsou vypsané celé, aby je šlo vrátit; přidané jen ID z `new`."""
    a = {e["id"]: e for e in old["entities"]}
    b = {e["id"]: e for e in new["entities"]}
    lines = ["smazáno " + _line(i, e["category"], e["text"]) for i, e in a.items() if i not in b]
    for i, e in a.items():
        n = b.get(i)
        if n and (n["category"], n["text"]) != (e["category"], e["text"]):
            lines.append("změněno z " + _line(i, e["category"], e["text"]))
    added = [i for i in b if i not in a]
    if added:
        lines.append("přidáno " + " ".join(added))

    def triple(r: dict) -> tuple:
        return r["subjectId"], r["relation"], r["objectId"]

    before = [triple(r) for r in old["relations"]]
    after = [triple(r) for r in new["relations"]]
    lines += ["smazána relace " + _line(*t) for t in before if t not in after]
    added = [f"r{i}" for i, t in enumerate(after, 1) if t not in before]
    if added:
        lines.append("přidány relace " + " ".join(added))
    return "\n".join(lines) or "(žádné)"


def foreign_categories(entities: list[dict], allowed: Optional[Collection[str]]) -> dict[str, int]:
    """Kategorie mimo povolenou taxonomii → počet entit. `allowed=None` = nekontrolovat."""
    if allowed is None:
        return {}
    return dict(Counter(e["category"] for e in entities if e["category"] not in allowed))


def apply_delta(base: dict, delta) -> tuple[dict, list[str]]:
    """Aplikuje deltu na graf ve tvaru {"entities", "relations"}; `base` nemění.

    Vrací (nový graf, problémy). Vadné části delty (neznámé ID, špatný tvar) se
    přeskočí a popíšou v problémech — volající rozhodne, jestli položku zopakuje.
    ID nových entit přiděluje kód: číslování z extrakce má díry a duplicitní ID
    by `assemble_graph` tiše zahodil.
    """
    if not isinstance(delta, dict):
        return base, [f"delta není objekt: {type(delta).__name__}"]
    problems = [f"neznámé pole delty: {k}" for k in delta if k not in _FIELDS]
    d = {}
    for name, typ in _FIELDS.items():
        value = delta.get(name)
        if value is not None and not isinstance(value, typ):
            problems.append(f"{name}: čekám {typ.__name__}")
            value = None
        d[name] = value or typ()

    ents = {e["id"]: dict(e) for e in base["entities"]}
    rels = {f"r{i}": dict(r) for i, r in enumerate(base["relations"], 1)}
    next_id = 1 + max((int(i[1:]) for i in ents), default=0)

    for eid in d["drop"]:
        if ents.pop(str(eid), None) is None:
            problems.append(f"drop: neznámá entita {eid}")
    for name, key in (("relabel", "category"), ("retext", "text")):
        for eid, value in d[name].items():
            if eid not in ents or not isinstance(value, str) or not value:
                problems.append(f"{name}: {eid}")
            else:
                ents[eid][key] = value

    refs: dict[str, str] = {}
    by_text = {e["text"].casefold(): i for i, e in ents.items()}
    for item in d["add"]:
        ok = isinstance(item, dict) and all(
            isinstance(item.get(k), str) and item[k] for k in ("ref", "text", "category")
        )
        if not ok or item["ref"] in ents or item["ref"] in refs:
            problems.append(f"add: {item}")
            continue
        # Stejný text už v grafu je → jde o tutéž entitu. Dvě entity na stejné
        # pozici by výpočet pozic vyřešil zahozením jedné i s jejími relacemi.
        eid = by_text.get(item["text"].casefold())
        if eid is None:
            eid = f"e{next_id}"
            next_id += 1
            ents[eid] = {"id": eid, "text": item["text"]}
            by_text[item["text"].casefold()] = eid
        ents[eid]["category"] = item["category"]
        refs[item["ref"]] = eid

    for rid in d["unlink"]:
        if rels.pop(str(rid), None) is None:
            problems.append(f"unlink: neznámá relace {rid}")
    relations = [r for r in rels.values() if r["subjectId"] in ents and r["objectId"] in ents]
    for item in d["link"]:
        s, o = (
            (refs.get(item.get(k), item.get(k)) for k in ("s", "o"))
            if isinstance(item, dict) else (None, None)
        )
        if s not in ents or o not in ents or not item.get("rel"):
            problems.append(f"link: {item}")
            continue
        rel = {"subjectId": s, "objectId": o, "relation": item["rel"]}
        if rel not in relations:
            relations.append(rel)
    return {"entities": list(ents.values()), "relations": relations}, problems
