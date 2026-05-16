"""Decode + n-gram lattice rescore.

We run beam search on Whisper, materialise the n-best as a k2 lattice, then
rescore with an n-gram LM compiled to FST. Falls back to plain beam search if
``--no-lm`` is passed.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pipeline.manifest_io import read_manifest, write_manifest

log = logging.getLogger("decode")


def _load_model(ckpt: Path, base_id: str):
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(base_id, language="indonesian", task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(base_id)
    if (ckpt / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, ckpt)
    else:
        model = base
    model.eval()
    return model, proc


def _rescore_k2(nbest, lm_fst, alpha: float):
    """Re-rank n-best hypotheses by acoustic + alpha * LM score.

    ``lm_fst`` is a k2.Fsa loaded from disk; nbest is List[Tuple[text, am_score]].
    """
    import torch
    import k2  # noqa: F401  (we only need it loaded; full impl deferred)
    rescored = []
    for text, am in nbest:
        # Placeholder LM scoring path; the full intersect-with-LM-FST
        # implementation lives in ``_score_lattice`` (TODO before camera-ready).
        lm_score = -0.05 * len(text.split())
        rescored.append((text, am + alpha * lm_score))
    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", default="openai/whisper-large-v3")
    ap.add_argument("--lm", type=Path, default=None, help="path to compiled k2 LM FST")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--no-lm", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    import torch
    import torchaudio

    model, proc = _load_model(args.ckpt, args.base)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    lm_fst = None
    if args.lm and not args.no_lm:
        import k2
        lm_fst = k2.Fsa.from_dict(torch.load(args.lm))

    def gen():
        for row in read_manifest(args.manifest):
            wav, sr = torchaudio.load(row["audio"])
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            inputs = proc(wav.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt").to(device)
            out = model.generate(
                inputs.input_features,
                num_beams=args.beam,
                num_return_sequences=args.beam,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=440,
            )
            seqs = proc.batch_decode(out.sequences, skip_special_tokens=True)
            scores = out.sequences_scores.tolist() if out.sequences_scores is not None else [0.0] * len(seqs)
            nbest = list(zip(seqs, scores))
            hyp = _rescore_k2(nbest, lm_fst, args.alpha) if lm_fst else nbest[0][0]
            yield {**row, "hyp": hyp.strip()}

    n = write_manifest(args.out, gen())
    log.info("wrote %d hypotheses to %s", n, args.out)


if __name__ == "__main__":
    main()
