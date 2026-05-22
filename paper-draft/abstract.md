# Abstract

We present a staged fine-tuning recipe that adapts OpenAI Whisper-large-v3 to
Indonesian and two regional languages of the Indonesian archipelago — Javanese
and Sundanese — under a strict low-resource setting (≤ 80 h labelled per
regional language). Our pipeline is implemented as a Kaldi-style DAG of
independent stages connected by JSONL manifests, which we argue lowers the
barrier for community contributions of new dialect data. We pair LoRA fine-
tuning on Whisper's attention projections with a k2-based lattice rescoring
stage that incorporates an n-gram language model trained on the Leipzig
Indonesian corpus. On held-out test sets we target word error rates of 11%
for Indonesian, 22% for Javanese, and 25% for Sundanese, compared to
out-of-the-box Whisper-large-v3 baselines of 14.8%, 47.1%, and 53.4%
respectively. We will release model adapters, manifests, and the decoding
graph compilation scripts under CC-BY-SA-4.0.

**Keywords.** Automatic speech recognition · Whisper · Indonesian · Javanese ·
Sundanese · Low-resource · k2 · Lattice rescoring · LoRA.
