---
name: shard-worker
description: Pomoc se společným během labelování po dílech z vlastního předplatného Claude a Codex — z dodaného zipu s díly si rezervuje volné díly, spočítá kritika a revizi a připraví zip s výsledky. Použij, když uživatel chce "pomoct se zpracováním dílů", "zpracovat díly ze zipu", pokračovat v takové pomoci, nebo odevzdat hotové díly.
---

# Pomocník společného běhu

Někdo vede hlavní běh a poslal uživateli zip s volnými díly (`labeler.shards pack`).
Ty spočítáš část z nich na předplatném uživatele a vrátíš zip s výsledky. Sám nic
neanotuješ ani needituješ, všechno dělá `python -m labeler.shards`.

## 1. Příprava

```bash
./scripts/setup_agentic.sh --worker          # malé prostředí, bez torch a Stanza
mkdir -p runs && python3 -m zipfile -e <dily.zip> runs/
RUN=runs/<název složky ze zipu>
.venv/bin/python -m labeler.shards status $RUN
```

`claude` i `codex` musí být přihlášené a uživatel musí mít právo pushovat do
repozitáře. Ověř `git push --dry-run origin HEAD:refs/heads/shard-claims`:
odmítnutí jako `non-fast-forward` je v pořádku, chyba přihlášení ne.

Zeptej se uživatele, pokud to neřekl:

- **přezdívka** pro rezervace (a–z, 0–9, pomlčka; repozitář je veřejný),
- **strop týdenních limitů** v procentech (navrhni 60). Aktuální stav vypíše
  `.venv/bin/python -c "from labeler.limits import read_usage as r; print(r('codex'), r('claude'))"`.

## 2. Rezervace a běh

```bash
.venv/bin/python -m labeler.shards claim $RUN --owner <přezdívka> --count 5
nohup .venv/bin/python -m labeler.shards run $RUN --stop-at-cap \
  --max-codex-pct <strop−2> --max-claude-pct <strop−2> > $RUN/run.log 2>&1 < /dev/null &
```

- Strop se kontroluje před každým dílem a díl vezme 1–2 %, proto o 2 méně.
- Postup (zadání, modely, dávky) je daný v `manifest.json`. Žádné přepínače za `--`.
- Díl má 1 000 článků a trvá asi 30 minut. Na macOS dej před příkaz `caffeinate -is`,
  na notebooku jinak běh usne s počítačem.
- Průběh: `$RUN/status.log`. Po dokončení rezervuj dalších 5 a spusť totéž znovu,
  dokud zbývají volné díly a limit.
- Rezervuj po malých dávkách: rezervovaný díl nemůže počítat nikdo jiný.

| Ve `status.log` | Co to znamená |
|---|---|
| `všechny zadané díly jsou hotové` | rezervuj další, nebo odevzdej |
| `konec na stropu limitů` | vrať nezačaté díly (`release`) a odevzdej hotové |
| `STOP: …` | přečti důvod; stejný příkaz `run` po nápravě naváže |

## 3. Odevzdání

```bash
.venv/bin/python -m labeler.shards release $RUN               # vrátí nezačaté díly
.venv/bin/python -m labeler.shards results $RUN vysledky-<přezdívka>.zip
```

Zip pošle uživatel tomu, kdo vede hlavní běh. Odevzdávat lze průběžně: zip obsahuje
vždy všechny hotové díly a ty dřív předané hlavní běh přeskočí. Rozdělaný díl
zůstává uživateli, dokončí ho příště.

## Co nedělat

- Zipy ani nic z `runs/` necommituj a neposílej přes veřejné služby: jsou v nich
  texty zákazníka a repozitář je veřejný.
- Během běhu nepřepínej větev a nedělej `git pull`: kód zadání se čte z disku
  u každého dílu a běh by se zastavil.
- Neměň `manifest.json`, `labeler/prompts.py`, `labeler/agentic.py` ani
  `labeler/delta.py`: hlavní běh by výsledky odmítl.
