---
name: agentic-label
description: Olabeluje dataset (Stage export `export-*.json[.gz]` nebo jiný JSON) NER/RE pipeline tohoto repozitáře bez vlastních LLM serverů — extrakci dělá Claude Sonnet, kritika OpenAI Codex (gpt-6.2-sol, medium), revizi Claude Opus, po dávkách přes headless `claude -p` / `codex exec`. Výstup (`final_labels.jsonl` atd.) je 1:1 stejný jako z `labeler.main`. Použij, když uživatel chce "olabelovat / anotovat dataset agentně", "pustit labeler přes Claude Code a Codex", "zpracovat export bez SGLangu", nebo pokračovat / zkontrolovat takový běh.
argument-hint: <cesta k exportu .json|.json.gz> [název běhu] [--limit N]
---

# Agentní labelování datasetu

Celou práci dělá `python -m labeler.agentic` (viz `labeler/agentic.py`). Ty jsi
jen operátor: připravíš vstup, pustíš fáze, hlídáš průběh a shrneš výsledek.
**Sám nic neextrahuješ, neposuzuješ ani neopravuješ a výstupní soubory ručně
needituješ** — formát garantuje kód pipeline (pozice, lemmata, normalizace).

| Fáze | Kdo | Výstup |
|---|---|---|
| 0 taxonomy | `claude -p`, `claude-opus-5-5` | `entity_taxonomy.json` |
| 1 extract | `claude -p`, `claude-sonnet-5-5` | `extractions*.jsonl` |
| 2 critic | `codex exec`, `gpt-6.2-sol`, effort `medium` | `critic_results*.jsonl` |
| 2b revise | `claude -p`, `claude-opus-5-5` | `critic_results*.jsonl` + `extractor_revised` |
| 3 finalize | `labeler.main finalize` (bez LLM) | `final_labels*.{jsonl,json}`, `stats.json`, `normalization_report.json` |

Agenti běží bez nástrojů, s prompty z `labeler/prompts.py` obalenými protokolem
dávky (víc položek na volání, odpověď JSONL). Texty datasetu odcházejí do
Anthropic a OpenAI — pokud uživatel zmíní citlivá data, upozorni na to předem.

## 1. Příprava

```bash
[ -x .venv/bin/python ] || ./scripts/setup_agentic.sh     # jednorázově
RUN=runs/<název-běhu>          # default: název datasetu / souboru, bez mezer
.venv/bin/python -m labeler.agentic import <export.json|.json.gz> --data-dir $RUN/data
```

- Jeden běh = jedna složka `runs/<název>/{data,checkpoints}` (je v `.gitignore`).
  Do `data/` lze importovat víc exportů — zpracují se společně s jednou taxonomií.
- `import` cestou zahodí embeddingové vektory (`--keep-vectors` je ponechá) —
  EMBEDDED export se tím zmenší řádově a vejde se do paměti.
- **Doména:** výchozí „produktový / obsahový katalog" je obecná. Když znáš
  povahu datasetu (od uživatele, nebo z `dataset.description` na začátku
  exportu — stačí přečíst prvních pár kB, soubor bývá stovky MB), zapiš ji do
  `$RUN/data/labeler_config.json`:
  `{"<soubor>.json": {"domain": "e-shop s kosmetikou", "locales": ["cs"]}}`.
  Jazyky: default jen `cs`; jiné přes `locales` (`["cs","sk"]`, `["*"]`).
- Reader exportu, filtry (navigace, soubory, krátké texty) a chunking jsou
  shodné s `labeler.main` — viz README „Quick start".

## 2. Zkušební běh (vždy, pokud uživatel neřekne jinak)

```bash
.venv/bin/python -m labeler.agentic all --data-dir $RUN/data --checkpoint-dir $RUN/checkpoints --limit 20
```

Trvá jednotky minut. Zkontroluj `status` (níže) a pár záznamů ve
`final_labels.json` — dávají entity a relace smysl, sedí taxonomie na doménu?
Uživateli stručně ukaž: počet položek celkem (`status --scan`), počty
ok/revised/reject, cenu vzorku (`agent_usage.*.cost_usd` — ekvivalent ceníku
API pro Claude fáze; Codex cenu nehlásí) a odhad na celý dataset. **Plný běh
spotřebuje významnou část limitů předplatného — pusť ho, až když o něj uživatel
stál (zadal ho výslovně, nebo po zkušebním běhu potvrdil).**

Nesedí-li taxonomie, needituj `entity_taxonomy.json` ručně. Použij
`--force-taxonomy` (nový návrh), `--taxonomy-mode user --user-taxonomy FILE`
(formát `examples/entity_taxonomy.example.json`), nebo `--taxonomy-mode off`
(výchozích 16 kategorií). Po změně taxonomie smaž `$RUN/checkpoints` a začni
znovu — položky olabelované starou taxonomií by se jinak smíchaly s novými.

## 3. Plný běh

Stejný příkaz bez `--limit`, **na pozadí** (`run_in_background`), výstup do logu:

```bash
.venv/bin/python -m labeler.agentic all --data-dir $RUN/data --checkpoint-dir $RUN/checkpoints > $RUN/run.log 2>&1
```

Zkušební běh se nezahodí — hotové položky se přeskočí. Řádově: ~1 700 položek
(1,9 M znaků) ≈ 1–2 h při `--parallel 4`. Průběh:

```bash
.venv/bin/python -m labeler.agentic status --checkpoint-dir $RUN/checkpoints
grep 'labeler.agentic' $RUN/run.log | tail -5
```

Dlouhý běh (hodiny, víc 5h oken limitu Claude) pouštěj přes hlídače, odpojeně
od session — po vyčerpání limitu počká na reset a naváže sám; jiné selhání
backendu ho zastaví:

```bash
setsid nohup scripts/agentic_supervise.py --log $RUN/run.log --status $RUN/status.log -- \
  all --data-dir $RUN/data --checkpoint-dir $RUN/checkpoints > /dev/null 2>&1 < /dev/null &
```

Taxonomie: `all` při selhání návrhu taxonomie tiše pokračuje s výchozími 16
kategoriemi. U velkého datasetu proto pusť nejdřív samostatně `taxonomy`, ověř
`$RUN/checkpoints/entity_taxonomy.json` (`"mode": "auto"`) a teprve pak zbytek.

Návratové kódy: `0` hotovo · `2` backend selhal (limit předplatného, odmítnutý požadavek,
odhlášení, síť) — nic se neztratilo, po odstranění příčiny pusť **tentýž
příkaz** znovu · jiný = chyba, přečti konec logu.

Fáze jdou pustit i jednotlivě (`taxonomy`, `extract`, `critic`, `revise`,
`finalize` místo `all`). Užitečné přepínače:

| Přepínač | Význam |
|---|---|
| `--parallel N` | souběžných volání agenta (default 4; při narážení na rate limit sniž) |
| `--batch-items N`, `--batch-chars N` | velikost dávky (default extract 8/16k, critic 8/20k, revise 6/16k) |
| `--{extract,critic,revise,taxonomy}-{backend,model,effort}` | jiný model pro roli, např. `--critic-effort high`, `--revise-model claude-fable-5-2`, `--critic-backend claude --critic-model claude-opus-5-5` |
| `--max-attempts N` | pokusů na položku (default 2; druhý jede v menších dávkách) |
| `--limit N` | jen prvních N položek |
| `--drop-intermediate` | finalize smaže `extractions*`/`critic_results*` (chování `labeler.main`); default je ponechat |

## 3b. Velký dataset po dílech (desítky tisíc položek a víc)

`labeler.agentic` i `finalize` drží celý dataset v paměti. Nad hotovou extrakcí
(`extractions.jsonl`, klidně s více datasety) proto použij `labeler.shards`:

```bash
.venv/bin/python -m labeler.shards split $RUN --source extractions.jsonl --dataset muj-dataset --taxonomy entity_taxonomy.json
setsid nohup .venv/bin/python -m labeler.shards run $RUN --shards 10 -- \
  --output-mode delta --normalize-taxonomy --parallel 8 --revise-effort medium > $RUN/run.log 2>&1 < /dev/null &
.venv/bin/python -m labeler.shards status $RUN        # průběh; události v $RUN/status.log
.venv/bin/python -m labeler.shards finalize $RUN      # kdykoli nad hotovými díly, lze opakovat
.venv/bin/python -m labeler.shards export $RUN vystup.zip
```

- Díly jsou náhodné vzorky, prvních N dílů je tedy reprezentativní část datasetu.
- Stejný příkaz `run` naváže; bez `--shards` pokračuje do konce. Přepínače za `--`
  se zapamatují a pro další díly je nelze změnit.
- Nad `--max-codex-pct` / `--max-claude-pct` (default 80 % týdenního limitu) běh
  čeká na reset; s `--stop-at-cap` na stropu skončí. Při málo místa, výpadku nebo >2 % nepovedených položek se zastaví
  a důvod napíše do `status.log`.
- `--output-mode delta` = modely vracejí jen změny (řádově třetinová cena revize),
  `--normalize-taxonomy` = výsledek smí mít jen kategorie z `entity_taxonomy.json`.

### Víc lidí na jednom běhu

Díly se rezervují ve větvi `shard-claims` (čísla dílů a přezdívky, nic z dat) a
`run` pak počítá jen vlastní. Postup pro hlavní běh:

```bash
.venv/bin/python -m labeler.shards claim $RUN --owner <přezdívka> --count 20
.venv/bin/python -m labeler.shards pack $RUN dily.zip           # volné díly pro pomocníka
.venv/bin/python -m labeler.shards merge $RUN vysledky.zip      # jeho výsledky zpět
.venv/bin/python -m labeler.shards run $RUN …                   # dopočítá lemmatizaci
```

Pomocník si přepne na stejnou větev kódu a řídí se skillem `shard-worker`. Vrací
kritiku a revizi, ne hotový export: finalizace hlasuje přes celý korpus a pouští se
jednou nad vším. Zip s díly obsahuje texty zákazníka, do gitu nepatří. Když `claim`
nemůže pushnout, vypíše přesný příkaz k ručnímu pushi.

## 4. Shrnutí pro uživatele

Z `status` a `$RUN/checkpoints/stats.json` uveď: počet záznamů ve
`final_labels.jsonl` (+ `_rejected`, `_synthetic`), rozdělení ok/revised/reject,
průměr entit a relací, nejčastější kategorie, počet nezpracovaných položek
(extrakce, která selhala i napodruhé, ve výstupu chybí — stejně jako
v `labeler.main`; kritika, která selhala, je `reject` s vysvětlením), čas a
cenu po fázích. Cesty k výstupům piš celé.

## Když něco nejde

- `claude` / `codex` chybí nebo nejsou přihlášené → `claude` (`/login`),
  `codex login`; ověř `echo ok | claude -p --model claude-sonnet-5-5` a
  `echo ok | codex exec -m gpt-6.2-sol -s read-only --skip-git-repo-check -`.
- Hodně selhaných položek v jedné fázi → podívej se do
  `$RUN/checkpoints/agentic/<fáze>/*.response.txt` (surové odpovědi vedle
  `*.prompt.txt`) a zkus menší dávky (`--batch-items 4`).
- Chceš fázi zopakovat od nuly → smaž její výstup (`extractions*.jsonl`, resp.
  `critic_results*.jsonl`) a pusť ji znovu; navazující fáze pak také.
- Testy mostu: `.venv/bin/python -m pytest tests/test_agentic.py -q`.
