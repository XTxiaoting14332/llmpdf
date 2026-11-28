# Model Card: TinyGPT PDF Chinese 27M Q8

## Summary

`dist/tinygpt27_final.tgq` is a 27.26M-parameter decoder-only Chinese chat model trained from scratch for the llmpdf proof-of-concept. It is quantized into the project's TGQ8 format and embedded into `dist/llmpdf.pdf` together with a byte-level BPE tokenizer and a pure-JavaScript inference runtime.

The model is intended as a narrow-domain demonstration artifact, not as a production assistant.

## Architecture

```text
vocab size              6374
tokenizer               byte-level BPE, exported inside TGQ8
d_model                 480
layers                  10
attention heads         8 query / 2 KV (GQA)
hidden dimension        1280 (SwiGLU)
maximum sequence length 256
embeddings              tied input/output embedding
parameters              27.26M total / 24.20M non-embedding
quantization            int8 weights, groups of 32 columns, fp16 scales
```

## Training procedure

Training had two main stages:

1. **Base training**: broad Chinese instruction/conversation mixture.
   - about 302k packed rows;
   - about 59.2M used tokens;
   - 6000 steps at batch 192 and sequence length 256;
   - final base validation loss about 2.2969.

2. **Knowledge fine-tuning**: curated core QA, Wikipedia-derived QA, ShareGPT-style replay, Alpaca-style replay, original chat data, and Firefly replay.
   - about 46.1k packed rows;
   - about 11.8M used tokens;
   - 700 steps;
   - best validation loss about 2.4072 on the fine-tune validation split.

Validation losses across the two stages are not directly comparable because the data distributions differ.

## Evaluation

A greedy-decoding evaluation through the actual JavaScript runtime is included in:

```text
eval/eval_runtime_27m.json
eval/eval_runtime_27m.txt
```

The evaluated model answers correctly for a set of narrow Chinese prompts covering rain formation, seasons, black holes, inflation, photosynthesis, USDT, simple arithmetic, simple logic, translation, and basic Python list reversal.

Observed remaining problems include:

- irrelevant boilerplate after greetings;
- occasional truncation at the generation token limit;
- degraded quality on long or multi-part answers;
- factual hallucination outside the covered distribution;
- unreliable code generation beyond simple examples.

## Intended use

Appropriate:

- PDF JavaScript feasibility demonstrations;
- small-model inference experiments;
- narrow Chinese QA demos;
- education about tokenization, quantization, and transformer inference;
- non-commercial research and benchmarking.

Not appropriate:

- production assistants;
- medical, legal, financial, or safety-critical advice;
- factual question answering without verification;
- commercial use of the released weights/PDF without a licensing review;
- malicious, deceptive, or abusive automation.

## Limitations and risks

The model is only 27M parameters and trained on a small, noisy mixture. It can produce fluent but false statements. It does not reliably know when it does not know. It may reproduce biases or errors in public web and instruction data.

Because parts of the training mixture are non-commercial, research-only, GPL-licensed, unclearly licensed, or CC BY-SA, the conservative use restriction for the released artifacts is non-commercial research/demo use only. See `NOTICE.md`.

## Runtime characteristics

The handwritten JavaScript runtime is designed for restricted environments. In Node.js with `--jitless`, the 27M model runs at roughly one token per second on the development machine. In manual PDF-viewer testing, Firefox's built-in viewer performed best; Chromium PDFium is slower because PDF JavaScript runs in a jitless V8 environment. Performance varies by CPU and viewer version. The first PDF open may require tens of seconds because the large JavaScript stream must be parsed.
