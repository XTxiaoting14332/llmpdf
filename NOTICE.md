# Notices and upstream data/licensing notes

This repository contains original project code, but the released model was trained on a mixture that includes third-party data. This file is a practical notice, not legal advice.

## Code inspiration and references

- The transformer architecture and parts of the training-code lineage are adapted from `hotsteel09/small_llm_O1` / TinyGPT-style educational implementations. The upstream Hugging Face repository metadata declares the MIT license; see `licenses/small_llm_O1-MIT.txt`. The released 27M weights in this repository were trained from scratch for this project rather than copied from that checkpoint.
- The project also took implementation inspiration from `alesha-pro/llm.asm`, especially the idea of a small inference engine plus quantized weights. No x86 assembly code is used.
- `pypdf` is used only as a build-time dependency for constructing PDF files.

## Training-data sources

The exact training mixture was constructed programmatically and is documented in `docs/training.md`. Important upstream sources include:

1. **YeungNLP/firefly-train-1.1M**
   - Used for Chinese instruction/task data.
   - The Firefly project presents the data as openly usable, but the file itself contains a substantial BELLE-derived subset. BELLE restrictions therefore still matter.

2. **BELLE / BelleGroup Chinese instruction data**
   - BELLE datasets have been distributed under varying terms depending on subset, including GPL-3.0 labels on some Hugging Face artifacts and research-only/non-commercial use requirements in project documentation.
   - Because BELLE-derived examples are present in the training mixture, the conservative interpretation is that the released model is restricted to non-commercial research/demo use.

3. **Alpaca-style instruction data**
   - Stanford Alpaca data is CC BY-NC 4.0, and models trained on it are intended for research/non-commercial use.
   - The Chinese Alpaca/GPT-4-style data used here may have additional or unclear provenance. Treat it as non-commercial unless a clean license audit proves otherwise.

4. **ShareGPT-style Chinese conversation replay**
   - ShareGPT-derived datasets often have unclear or restrictive provenance and may contain model-generated content subject to upstream terms.
   - The subset used here was a small replay portion, but it still prevents a clean permissive licensing claim.

5. **Chinese Wikipedia-derived text**
   - Wikipedia text is available under Creative Commons Attribution-ShareAlike and GFDL terms.
   - Whether a trained model is legally a derivative work of its training data is unsettled in many jurisdictions, but CC BY-SA creates additional share-alike/attribution risk.

6. **`training/curated_zh_qa.jsonl`**
   - Written specifically for this project and may be used under the repository's code license.

## Conservative licensing position

The source code is MIT-licensed. The trained model weights (`dist/tinygpt27_final.tgq`) and the generated PDF (`dist/chat_v6.pdf`) are published only as research/demo artifacts. Until the training mixture is replaced or a legal review concludes otherwise, treat those artifacts as:

```text
non-commercial research and demonstration use only
```

If you need a permissively usable or commercially usable artifact, retrain using only data with clearly compatible licenses and document the provenance of every subset.
