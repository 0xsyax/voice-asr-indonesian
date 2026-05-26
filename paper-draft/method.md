# Method

## 3.1 Data preparation

We use three labelled sources: Mozilla CommonVoice 17.0 (Indonesian validated
split, ~25 h after de-duplication), TITML-IDN (Indonesian broadcast read
speech, ~14 h), and a custom crawl of regional news read-alouds for Javanese
(jv, ~52 h) and Sundanese (su, ~38 h). All audio is resampled to 16 kHz mono.
Transcripts are normalised with NFC, lowercased, with punctuation other than
apostrophes stripped.

## 3.2 Segmentation

Long-form recordings (> 28 s) are segmented at silence with Silero-VAD. Lhotse
cuts ≥ 1.0 s are retained. We do *not* split mid-sentence to avoid creating
label-boundary noise.

## 3.3 Adapter fine-tune

We attach LoRA adapters (r = 32, α = 64, dropout = 0.05) to the `q_proj` and
`v_proj` modules of every Whisper decoder layer. The encoder is frozen
entirely; we found that unfreezing the encoder hurt Javanese WER by ~3
absolute points in pilot runs, consistent with the encoder already encoding
useful cross-lingual phonetic structure. Optimiser: AdamW, peak lr 1e-4,
linear warmup 200 steps, cosine decay, 5 epochs at effective batch 32 (8 × 4
grad-accum). Mixed precision: fp16 on MI210, bf16 on MI300.

## 3.4 Decoding

We run beam search with a beam width of 5 on the adapted model. The top-5
hypotheses are converted to a k2 linear lattice and intersected with a
character-level n-gram LM compiled to FST. Final hypothesis is the highest-
scoring path under the combined acoustic + α · LM score, with α tuned on a
dev split (α ≈ 0.5).

## 3.5 Evaluation

We report word error rate (WER) using `jiwer` with normalised references.
For Javanese and Sundanese we additionally report character error rate (CER)
since orthographic conventions for spacing and clitic boundaries are less
consistent in our reference transcripts.
