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

## External raw data

The released run used the following files. They are not vendored because several are large or have restrictive/unclear licensing:

| Local argument | Upstream file | Expected format |
|---|---|---|
| `--firefly` | `YeungNLP/firefly-train-1.1M` / `firefly-train-1.1M.jsonl` | JSONL with `kind`, `input`, `target` |
| `--original` | `hotsteel09/small_llm_O1` / `data/train_v5.jsonl` | JSONL with `messages` |
| `--alpaca` | `shibing624/alpaca-zh` / `alpaca_gpt4_data_zh.json` | JSON array with `instruction`, `input`, `output` |
| `--sharegpt` | `shibing624/sharegpt_gpt4` / `sharegpt_zh_38K_format.jsonl` | JSONL with ShareGPT-style `conversations` |
| `--wiki` | `yuhuanstudio/wikipedia-zh` / `train-00000-of-00007.parquet` | parquet columns `id`, `title`, `url`, `text` |

Example download commands:

```bash
mkdir -p data_raw
curl -L -o data_raw/firefly-train-1.1M.jsonl \
  https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl
curl -L -o data_raw/train_v5.jsonl \
  https://huggingface.co/hotsteel09/small_llm_O1/resolve/main/data/train_v5.jsonl
curl -L -o data_raw/alpaca.json \
  https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json
curl -L -o data_raw/sharegpt_zh.jsonl \
  https://huggingface.co/datasets/shibing624/sharegpt_gpt4/resolve/main/sharegpt_zh_38K_format.jsonl
curl -L -o data_raw/wiki0.parquet \
  https://huggingface.co/datasets/yuhuanstudio/wikipedia-zh/resolve/main/train-00000-of-00007.parquet
```

The Wikipedia dataset is updated over time. The released experiment used the then-current first shard: 86,499 rows and about 261 MiB. Later revisions can change the exact mixture.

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

## Data preparation commands

Train the tokenizer:

```bash
python3 training/train_tokenizer.py \
  --firefly data_raw/firefly-train-1.1M.jsonl \
  --original data_raw/train_v5.jsonl \
  --out tokenizer/tokenizer_pdf_v1.json \
  --vocab-size 6374
```

Build the base packed dataset:

```bash
python3 training/prepare_data.py \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --firefly data_raw/firefly-train-1.1M.jsonl \
  --original data_raw/train_v5.jsonl \
  --out packed_base \
  --original-repeat 6
```

Build the knowledge fine-tune dataset:

```bash
python3 training/prepare_knowledge_data.py \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --wiki data_raw/wiki0.parquet \
  --firefly data_raw/firefly-train-1.1M.jsonl \
  --original data_raw/train_v5.jsonl \
  --alpaca data_raw/alpaca.json \
  --sharegpt data_raw/sharegpt_zh.jsonl \
  --curated training/curated_zh_qa.jsonl \
  --out packed_knowledge
```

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
