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

3. **`shibing624/alpaca-zh` / GPT-4 Alpaca Chinese data**
   - The Hugging Face repack is labeled CC BY 4.0, but the data is model-generated and Alpaca-derived. Its upstream provenance and the interaction with model-provider terms are not clean enough for an unrestricted license claim.
   - Treat this portion as non-commercial unless a legal review concludes otherwise.

4. **`shibing624/sharegpt_gpt4` / ShareGPT-style Chinese conversation replay**
   - The Hugging Face repack is labeled CC BY 4.0, but it is ShareGPT/model-generated data with uncertain upstream provenance and possible upstream terms.
   - The subset used here was a small replay portion, but it still prevents a clean permissive licensing claim.

5. **`yuhuanstudio/wikipedia-zh` Chinese Wikipedia-derived text**
   - The packaged dataset is labeled CC BY-SA 4.0; Wikipedia content may also involve GFDL obligations depending on source and jurisdiction.
   - Whether a trained model is legally a derivative work of its training data is unsettled in many jurisdictions, but CC BY-SA creates additional share-alike/attribution risk.

6. **`hotsteel09/small_llm_O1` original dialogue corpus**
   - `data/train_v5.jsonl` was used as the original small dialogue/style anchor. The upstream repository metadata declares MIT.

7. **`training/curated_zh_qa.jsonl`**
   - Written specifically for this project and may be used under the repository's code license.

## Conservative licensing position

The source code is MIT-licensed. The trained model weights (`dist/tinygpt27_final.tgq`) and the generated PDF (`dist/chat_v6.pdf`) are published only as research/demo artifacts. Until the training mixture is replaced or a legal review concludes otherwise, treat those artifacts as:

```text
non-commercial research and demonstration use only
```

If you need a permissively usable or commercially usable artifact, retrain using only data with clearly compatible licenses and document the provenance of every subset.
