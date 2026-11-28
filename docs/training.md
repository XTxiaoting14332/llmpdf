# Training notes

The released model was trained on a Colab L4 GPU. The scripts are in `training/`, but the exact pipeline is not fully turnkey because raw datasets must be downloaded separately.


## Python dependencies

Install training-only dependencies separately from the minimal PDF build dependency:

```bash
pip install -r requirements-training.txt
```

## Model configuration

```text
d_model    480
layers     10
heads      8 query / 2 KV
hidden     1280
seq len    256
vocab      6374
```

The tokenizer was trained as a byte-level BPE tokenizer with all byte values covered. Special ids are fixed because the JavaScript runtime depends on them:

```text
PAD=0 BOS=1 EOS=2 UNK=3 USER=4 ASSISTANT=5
```

## Data pipeline

The base mixture was built by `training/prepare_data.py`:

- original multi-turn Chinese chat data;
- Firefly-style instruction/task data;
- BELLE-derived examples embedded in Firefly.

The knowledge fine-tune mixture was built by `training/prepare_knowledge_data.py` from:

- project-written core QA in `training/curated_zh_qa.jsonl`;
- Chinese Wikipedia-derived definition/formation/cause/process QA;
- Alpaca-style Chinese instruction replay;
- ShareGPT-style Chinese conversation replay;
- original chat replay;
- Firefly replay.

Final packed fine-tune statistics were approximately:

```text
rows                 46,100
used tokens          11.8M
fill ratio           0.771
curated examples     1,860 encoded occurrences (93 unique examples repeated)
ShareGPT examples    7,016
wiki prompt examples 20,008
Alpaca examples      25,000
original examples    18,852
Firefly examples     19,572
```

The curated examples are repeated intentionally. They counteract noisy instruction data and cover high-frequency question paraphrases such as `什么是黑洞` versus `黑洞是什么`.

## Training commands

Representative base command:

```bash
python3 training/train_gpu.py \
  --data /path/to/packed_base \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --out /path/to/train_base \
  --steps 6000 --batch 192 --seq 256 \
  --lr 2.2e-3 --min-lr 2.2e-4 --warmup 300 \
  --d-model 480 --layers 10 --heads 8 --kv-heads 2 \
  --eval-every 250 --save-every 500 --compile
```

Representative fine-tune command:

```bash
python3 training/train_gpu.py \
  --data /path/to/packed_knowledge \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --out /path/to/train_final \
  --steps 700 --batch 192 --seq 256 \
  --lr 5e-4 --min-lr 5e-5 --warmup 60 \
  --d-model 480 --layers 10 --heads 8 --kv-heads 2 \
  --eval-every 100 --save-every 200 --compile \
  --resume /path/to/train_base/best.pt
```

`--resume` is weight-only continuation: optimizer state and cosine schedule restart for fine-tuning.

## Export

```bash
python3 export/export_tinygpt_q8.py \
  /path/to/train_final/best.pt \
  tokenizer/tokenizer_pdf_v1.json \
  dist/tinygpt27_final.tgq
```

## Decoding lessons

Do not judge the model only by PyTorch greedy output. Quantization and runtime decoding constraints affect generation.

Important project-specific finding: aggressive `noRepeatNgram=3` looked attractive as a repetition suppressor but damaged exact factual and code completions. The final runtime uses a mild repetition penalty (`1.05`) and repeated-tail cutting instead.

## Data licensing warning

The current mixture is not license-clean. In particular, BELLE-derived and Alpaca-style data impose non-commercial/research restrictions or uncertainty, ShareGPT-derived data has unclear provenance, and Wikipedia text is CC BY-SA. Treat released artifacts as research/demo-only unless you replace the data and retrain. See `../NOTICE.md`.
