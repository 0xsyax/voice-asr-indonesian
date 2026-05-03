"""Shared manifest I/O helpers.

A manifest is a JSONL file where every line is a dict describing one utterance.
Required fields downstream:
    id        : str   unique
    audio     : str   path to wav/flac (16 kHz mono after segment stage)
    duration  : float seconds
    text      : str   reference transcript (may be empty for unlabeled data)
    lang      : str   ISO-ish code: 'id', 'jv', 'su'
    speaker   : str   speaker id (or 'unk')
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def read_manifest(path: str | Path) -> Iterator[dict]:
    """Stream a JSONL manifest."""
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            yield json.loads(ln)


def write_manifest(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows to JSONL. Returns count."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


REQUIRED_FIELDS = ("id", "audio", "duration", "text", "lang")


def validate(row: dict) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in row]
    if missing:
        raise ValueError(f"manifest row missing fields {missing}: {row.get('id', '?')}")
