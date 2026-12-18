# Source of Truth — Penulisan Naskah (Master Blueprint Screenwriter v6.1)

Repository ini (`Master-Screenwriter`, sebelumnya `polia-screenwriter-trainer`)
adalah **satu-satunya rujukan kepenulisan naskah** untuk ekosistem Polya AI:
lapisan craft/RAG yang dipakai engine screenwriter MovieAIProducer saat
menulis treatment, beat sheet, scene, dan dialog. Kontrak strukturalnya
berasal dari **Master Blueprint Screenwriter v6.1.0**
(`master_screenwriter_blueprint`, baris aktif di tabel
`screenwriter_blueprints` MovieAIProducer), yang snapshot resminya
disimpan di [`config/master_blueprint_v61.json`](../config/master_blueprint_v61.json).

## Dua lapisan kepemilikan

| Lapisan | Pemilik | Isi | Contoh |
|---|---|---|---|
| **Kontrak (contract layer)** | Master Blueprint v6.1 — snapshot di repo ini | Struktur act & rasio partisi, cold open, kalibrasi dialog (WPS, kata per durasi), transisi, gerbang QC, retensi, pilar & prompt block kanonis | `resolved_contract_200` + `content` di snapshot |
| **Craft (craft layer)** | Repository ini | Taksonomi 18 style, keahlian per family visual, hukum struktur, pola dialog/subtext, voice DNA, contoh beat/scene terdistilasi dari naskah master | `config/screenwriter_taxonomy.json`, seed KB, `src/polia_screenwriter/` |

Aturan konflik: bila keduanya bertentangan soal **struktur, partisi act,
durasi/kata dialog, atau gerbang kualitas**, kontrak v6.1 menang. Bila
bertentangan soal **eksempli, gaya, dan teknik craft**, lapisan craft
repo ini menang — dan diperbaiki di sini, bukan di kode engine.

## Fakta kanonis v6.1.0 (dari snapshot)

- **Struktur default 4 act** dengan partisi sama rata (rasio 0.25): skala 50 →
  12/13/13/12, 100 → 25/25/25/25, 200 → 50/50/50/50, 450 → 112/113/113/112.
  Rasio kustom dari `contract_raw.act_specs` menang bila di-set; jalur
  drama-derived (total tidak eksplisit) memakai rasio drama — keduanya
  dihitung engine dengan `compute_scaled_act_bounds`.
- **Cold open:** mode `in_media_res_30s`, scene 1–3, 30 detik, dengan aturan
  separation: hanya hook visual/tematik, tanpa membocorkan klimaks atau
  rencana antagonis; narasi linear mulai tepat setelah range cold open.
- **Kalibrasi dialog:** 1.8–2.8 kata/detik (dari `contract_raw` v6.1),
  subtext ratio 0.70, rasio visual:dialog 65:35, plafon kata 14 (5s) dan
  28 (10s). Dialog terucapkan boleh dimatikan total per proyek
  (non-verbal) — plafon menjadi 0.
- **Transisi:** primer J-CUT (offset −1,2s), sekunder L-CUT (+1,5s),
  dialogue carry-over aktif, satu motif berulang wajib di-plant di cold
  open dan dibayar transformed di klimaks.
- **QC:** `STRICT_CRITICAL_REJECTION` — InsightFace ≥0.85, CLIP ≥0.80,
  LAION ≥8.0, jitter ≤0.10, SNR ≥32 dB.
- **Pilar:** `cold_open_escalation`, `theme_subtext_duality_payoff`,
  `layered_structure_fairplay_fastdialogue`,
  `comic_relief_micro_fluctuation`,
  `climax_convergence_echo_resolution`,
  `quality_evaluation_6_aspects` — teks lengkapnya di snapshot.

## Sinkronisasi (wajib prosedural)

Snapshot **tidak diedit tangan**. Setiap perubahan blueprint di
MovieAIProducer (baris DB baru / `contract_raw` berubah / versi naik)
wajib diikuti regenerasi dari repo ini:

```bash
/home/ubuntu/MovieAIProducer/.venv/bin/python \
  scripts/export_master_blueprint_v61.py
# lalu review diff config/master_blueprint_v61.json, jalankan test,
# commit snapshot sebagai commit terpisah dengan pesan versi barunya.
```

Script membaca baris aktif `screenwriter_blueprints`, memanggil
`resolve_blueprint_contract` resmi MovieAIProducer (total 200,
`#Style 01`), dan menulis snapshot deterministik. Bila MovieAIProducer
pindah lokasi, set `MOVIEAI_PRODUCER_DIR` / `MOVIEAI_DB_PATH`.

## Gerbang conformance (permanen)

Keselarasan dijaga mesin, bukan niat baik:

```bash
.venv/bin/python scripts/check_blueprint_conformance.py
```

Checker membandingkan snapshot terhadap taksonomi (rasio `4_act` dan
plafon tier kata dialog harus sama dengan kontrak), terhadap seed
(aturan kanonis `V61-*` harus terbit dari snapshot ini), terhadap KB
live bila ada (aturan `V61-*` harus sudah ter-seed), dan terhadap DB
MovieAIProducer bila ada (versi blueprint aktif harus sama dengan
versi snapshot — beda arti snapshot basi dan wajib diregenerasi).
Exit code != 0 = drift; perbaiki sumbernya, jangan longgarkan checker.

Catatan batas yang disengaja: panduan Freytag 5-act, struktur
3_act/5_act/youtube_viral, direktif per-family, dan bucket `act_stage`
seed (`Act 1`–`Act 5`) adalah lapisan craft untuk struktur
non-default. Kontrak v6.1 hanya berbicara soal struktur default
resolved di snapshot; retriever selalu memprioritaskan kontrak bila
struktur yang diminta cocok, dan jatuh ke panduan taksonomi bila
tidak — keduanya tidak boleh dikacaukan.

## Yang tidak boleh terjadi

- Menyalin manual isi blueprint ke Python/JSON lain (selalu regenerate).
- Mengubah partisi act / plafon kata / gerbang QC hanya di lapisan craft —
  perubahan itu milik kontrak v6.1 dan harus naik versi di engine dulu,
  baru di-snapshot ke sini.
- Mengambil pengetahuan style lintas-namespace: `style_knowledge` per
  `#Style XX` terisolasi; norma global hanya dari snapshot ini.
