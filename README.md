# voice-asr-indonesian

Fine-tuning Whisper-large-v3 for Indonesian and regional dialect ASR (Javanese, Sundanese).

## Abstract

We present an end-to-end pipeline for adapting OpenAI Whisper-large-v3 to Indonesian
broadcast speech and two of the largest regional languages of the archipelago — Javanese
and Sundanese. Existing multilingual ASR models exhibit a wide WER gap between Indonesian
(reported ~13–17% on CommonVoice ID) and regional dialects (40%+ where data exists at
all). We address this gap with (i) a Lhotse-managed corpus that mixes CommonVoice-ID,
TITML-IDN, and crawled regional news read-speech, (ii) a staged fine-tuning recipe with
LoRA adapters, and (iii) a k2-based lattice rescoring stage that incorporates an n-gram
LM trained on the Leipzig-ID corpus. On our held-out test sets we target WER ≤ 11% for
Indonesian, ≤ 22% for Javanese, and ≤ 25% for Sundanese.

> *Preprint draft — see [`paper-draft/`](paper-draft/). Citation hint:
> Rizal, F. (2026). "Dialect-aware fine-tuning of Whisper for low-resource Indonesian
> languages." Working paper.*

## Pipeline (DAG)

Each stage is an independent module. Stages consume a *manifest* (JSONL) and emit a new
manifest. This is intentionally Kaldi-flavoured so individual stages can be re-run
without re-executing the whole graph.

```
 prepare ──► segment ──► train ──► decode ──► score
   │           │           │         │          │
   └──manifests/raw.jsonl  │         │          │
               └──manifests/seg.jsonl│          │
                           └──ckpt/  │          │
                                     └──hyp.jsonl
                                                └──score/wer.txt
```

| Stage | Module | In | Out |
|-------|--------|----|-----|
| prepare | `pipeline.prepare.build_manifest` | raw audio dir | `manifests/raw.jsonl` |
| segment | `pipeline.segment.vad_segment` | `raw.jsonl` | `manifests/seg.jsonl` |
| train | `pipeline.train.finetune` | `seg.jsonl` + cfg | checkpoint |
| decode | `pipeline.decode.k2_rescore` | ckpt + `seg.jsonl` | `manifests/hyp.jsonl` |
| score | `pipeline.score.wer` | `hyp.jsonl` + ref | `score/wer.txt` |

## Quick start

```bash
pip install -r requirements.txt
python -m pipeline.prepare.build_manifest --audio data/cv-id/clips --out manifests/raw.jsonl
python -m pipeline.segment.vad_segment    --in  manifests/raw.jsonl --out manifests/seg.jsonl
accelerate launch -m pipeline.train.finetune --manifest manifests/seg.jsonl --config configs/whisper_lora.yaml
python -m pipeline.decode.k2_rescore --ckpt exp/last.pt --manifest manifests/seg.jsonl --out manifests/hyp.jsonl
python -m pipeline.score.wer --hyp manifests/hyp.jsonl --ref manifests/seg.jsonl --out score/wer.txt
```

## Related work

| Year | Work | Notes |
|------|------|-------|
| 2022 | Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper) | Backbone we fine-tune |
| 2021 | Žgank, "Lhotse: a speech data representation library" | Corpus management |
| 2022 | k2-fsa / Icefall (Povey et al.) | Differentiable WFST decoding |
| 2023 | Cahyawijaya et al., "NusaCrowd: open source initiative for Indonesian NLP resources" | Source of CV-ID + TITML splits |
| 2024 | Aji et al., "IndoNLG benchmark" | Adjacent text-side benchmark |

## Why ROCm

The full pipeline (`segment → train → decode`) needs ≥ 2× MI-class GPUs for the LoRA
fine-tune of Whisper-large-v3 in fp16, plus enough VRAM headroom to keep a k2 decoding
graph resident during validation. AMD Instinct (MI210/MI300) on ROCm 6.x gives us that
headroom at a price point we can sustain as an independent lab; the PyTorch ROCm wheels
cover `transformers`, `accelerate`, and `flash-attn-rocm`, which together account for
~95% of pipeline runtime. We've validated the prepare/segment/score stages on consumer
hardware and need cloud-grade Instinct only for `train` and `decode`.

## License

CC-BY-SA-4.0 — see `LICENSE`. Derived corpora retain their original licences; see
`manifests/SOURCES.md`.
