# Master-Screenwriter — Polya AI Screenwriter Trainer & RAG Bridge

Source of truth kepenulisan naskah Polya AI: knowledge base craft
screenwriting lokal (SQLite) yang memberi hukum struktur, contoh beat,
pola dialog/subtext, dan DNA suara karakter ke engine screenwriter
MovieAIProducer (port 8766), terikat pada kontrak
**Master Blueprint Screenwriter v6.1.0** — lihat
[`docs/SOURCE_OF_TRUTH.md`](docs/SOURCE_OF_TRUTH.md) dan snapshot kanonis
di [`config/master_blueprint_v61.json`](config/master_blueprint_v61.json).

## Alur

1. **Kurasi** naskah master modern per `#Style 01–18` (IMSDB, ScriptSlug,
   TVWriting, DailyScript, SimplyScripts, inbox manual, YouTube):
   `ScreenplayCurator`, `MultiSourceScriptVerifier` (`elite_curator.py`),
   roster di `elite_roster_data.py`.
2. **Ekstraksi**: parser slugline + metrik dialog akustik (`parser.py`),
   ekstraktor PDF/HTML/SRT dan pemilihan scene bernilai tinggi
   (`extractor.py`), caption YouTube (`youtube_ingest.py`).
3. **Distilasi**: script-doctor LLM mengubah scene terpilih menjadi
   craft rules, scene beats, pola micro-dialogue, dan voice arcs —
   divalidasi ketat (≤42 kata, tahun ≥2000 untuk jalur elit) lalu
   disimpan (`ingest_agent.py`, `vector_store.py`).
4. **Retrieval**: pencarian hibrida BM25 + embedding lokal deterministik
   (512-dim, tanpa model eksternal) per fase produksi, plus pengetahuan
   custom terisolasi per namespace style (`retriever.py`,
   `knowledge_store.py`).

## Menjalankan

```bash
python -m venv .venv && .venv/bin/pip install -e .[dev]
.venv/bin/uvicorn polia_screenwriter.api:app --host 127.0.0.1 --port 8766

polia-sw-train status     # isi KB, antrean job, kuota & cooldown
polia-sw-train curate     # kurasi seed + inbox ke antrean
polia-sw-train ingest     # distilasi job tertunda via LLM lokal
polia-sw-train add <url|file.pdf> --style-family "#Style 01"
```

## Sinkronisasi blueprint

Snapshot v6.1 diperbarui hanya lewat regeneration dari MovieAIProducer:

```bash
/home/ubuntu/MovieAIProducer/.venv/bin/python scripts/export_master_blueprint_v61.py
```

Jangan edit `config/master_blueprint_v61.json` dengan tangan.
