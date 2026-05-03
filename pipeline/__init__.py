"""Pipeline-DAG ASR fine-tuning for Indonesian + regional dialects.

Each submodule (prepare, segment, train, decode, score) is independently runnable
and consumes/emits a JSONL manifest. See README for the DAG.
"""

__version__ = "0.1.0"
