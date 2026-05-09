"""Voice-activity-based segmentation using Lhotse + Silero VAD.

Long utterances (> ``max_dur``) are split at silence; short ones pass through.
Output rows preserve all fields and add ``seg_idx`` and ``parent_id``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pipeline.manifest_io import read_manifest, write_manifest

log = logging.getLogger("segment")


def _silero_load():
    """Lazy import so the module is importable without torch hub access."""
    import torch

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    return model, utils


def _segment_one(row: dict, max_dur: float, min_dur: float, vad_state):
    """Yield 1+ seg rows for a single raw row."""
    if row["duration"] <= max_dur:
        yield {**row, "seg_idx": 0, "parent_id": row["id"]}
        return

    import torch
    from lhotse import Recording

    model, utils = vad_state
    (get_speech_timestamps, _, read_audio, *_rest) = utils
    wav = read_audio(row["audio"], sampling_rate=16000)
    speech = get_speech_timestamps(wav, model, sampling_rate=16000)
    rec = Recording.from_file(row["audio"])
    sr = rec.sampling_rate

    for i, sp in enumerate(speech):
        start = sp["start"] / sr
        end = sp["end"] / sr
        dur = end - start
        if dur < min_dur:
            continue
        yield {
            **row,
            "id": f"{row['id']}-s{i:04d}",
            "parent_id": row["id"],
            "seg_idx": i,
            "duration": float(dur),
            "offset": float(start),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-dur", type=float, default=28.0)
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--no-vad", action="store_true",
                    help="skip Silero, just pass rows through (for tests)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    vad_state = None if args.no_vad else _silero_load()

    def gen():
        for row in read_manifest(args.inp):
            if args.no_vad:
                yield {**row, "seg_idx": 0, "parent_id": row["id"]}
            else:
                yield from _segment_one(row, args.max_dur, args.min_dur, vad_state)

    n = write_manifest(args.out, gen())
    log.info("wrote %d segments to %s", n, args.out)


if __name__ == "__main__":
    main()
