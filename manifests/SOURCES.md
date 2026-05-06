# Manifest sources

| Manifest | Source corpus | Licence | Notes |
|---|---|---|---|
| `raw_cv_id.jsonl` | Mozilla CommonVoice 17.0 (id) | CC0 | validated split only |
| `raw_titml.jsonl` | TITML-IDN | research-only | broadcast read speech |
| `raw_jv_news.jsonl` | crawled news read-aloud (jv) | mixed; per-station | manual filtering applied |
| `raw_su_news.jsonl` | crawled news read-aloud (su) | mixed; per-station | manual filtering applied |

Run `python -m pipeline.prepare.build_manifest` once per source, then
concatenate the resulting JSONL files before passing to `segment`.
