"""Build the *raw* manifest from a corpus root.

Supports three layouts out of the box:
  * CommonVoice-ID  (tsv + clips/)
  * TITML-IDN       (wav + per-spk transcript.txt)
  * Generic         (one transcript.tsv with `path\\ttext\\tlang\\tspeaker`)

Output: manifests/raw.jsonl
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import soundfile as sf

from pipeline.manifest_io import write_manifest

log = logging.getLogger("prepare")


def _duration(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / float(info.samplerate)


def _scan_commonvoice(root: Path, lang: str):
    tsv = root / "validated.tsv"
    if not tsv.exists():
        return
    with open(tsv, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            audio = root / "clips" / row["path"]
            if not audio.exists():
                continue
            try:
                dur = _duration(audio)
            except Exception as e:  # noqa: BLE001
                log.warning("skip %s: %s", audio, e)
                continue
            yield {
                "id": f"cv-{lang}-{audio.stem}",
                "audio": str(audio),
                "duration": dur,
                "text": row.get("sentence", "").strip(),
                "lang": lang,
                "speaker": row.get("client_id", "unk")[:16],
            }


def _scan_generic(root: Path):
    tsv = root / "transcript.tsv"
    if not tsv.exists():
        return
    with open(tsv, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            audio = root / row["path"]
            if not audio.exists():
                continue
            yield {
                "id": f"{root.name}-{i:07d}",
                "audio": str(audio),
                "duration": _duration(audio),
                "text": row["text"].strip(),
                "lang": row.get("lang", "id"),
                "speaker": row.get("speaker", "unk"),
            }


def build(audio_root: Path, layout: str, lang: str):
    if layout == "commonvoice":
        yield from _scan_commonvoice(audio_root, lang)
    elif layout == "generic":
        yield from _scan_generic(audio_root)
    else:
        raise ValueError(f"unknown layout: {layout}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layout", default="commonvoice", choices=["commonvoice", "generic"])
    ap.add_argument("--lang", default="id")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    n = write_manifest(args.out, build(args.audio, args.layout, args.lang))
    log.info("wrote %d utterances to %s", n, args.out)


if __name__ == "__main__":
    main()
