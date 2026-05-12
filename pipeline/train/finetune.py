"""LoRA fine-tune Whisper-large-v3 from a segment manifest.

Usage:
    accelerate launch -m pipeline.train.finetune \\
        --manifest manifests/seg.jsonl \\
        --config   configs/whisper_lora.yaml
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from pipeline.manifest_io import read_manifest

log = logging.getLogger("train")


@dataclass
class TrainCfg:
    model_id: str = "openai/whisper-large-v3"
    lang_codes: tuple = ("id", "jv", "su")
    sample_rate: int = 16000
    batch_size: int = 8
    grad_accum: int = 4
    lr: float = 1e-4
    epochs: int = 5
    warmup_steps: int = 200
    output_dir: str = "exp/whisper-id-lora"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    fp16: bool = True
    bf16: bool = False

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainCfg":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        # accept tuple/list interchangeably
        if "lang_codes" in data and isinstance(data["lang_codes"], list):
            data["lang_codes"] = tuple(data["lang_codes"])
        return cls(**data)


def _build_dataset(manifest: Path, processor, sample_rate: int):
    """Streaming dataset wrapper around the JSONL manifest."""
    import torch
    import torchaudio
    from torch.utils.data import IterableDataset

    class _DS(IterableDataset):
        def __iter__(self):
            for row in read_manifest(manifest):
                wav, sr = torchaudio.load(row["audio"])
                if sr != sample_rate:
                    wav = torchaudio.functional.resample(wav, sr, sample_rate)
                if "offset" in row:
                    s = int(row["offset"] * sample_rate)
                    e = s + int(row["duration"] * sample_rate)
                    wav = wav[:, s:e]
                feats = processor.feature_extractor(
                    wav.squeeze(0).numpy(), sampling_rate=sample_rate, return_tensors="pt"
                ).input_features[0]
                with processor.as_target_processor():
                    labels = processor(text=row["text"]).input_ids
                yield {
                    "input_features": feats,
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "lang": row["lang"],
                }

    return _DS()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    cfg = TrainCfg.from_yaml(args.config)
    log.info("loaded cfg: %s", cfg)

    # Heavy imports deferred so --help works without torch installed.
    import torch
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )
    from peft import LoraConfig, get_peft_model

    processor = WhisperProcessor.from_pretrained(cfg.model_id, language="indonesian", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_id)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = _build_dataset(args.manifest, processor, cfg.sample_rate)

    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        warmup_steps=cfg.warmup_steps,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=25,
        save_steps=500,
        predict_with_generate=True,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        tokenizer=processor.feature_extractor,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    log.info("done. ckpt at %s", cfg.output_dir)


if __name__ == "__main__":
    main()
