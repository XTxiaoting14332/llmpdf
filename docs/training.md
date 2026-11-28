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


## Gemma 4 distillation fine-tune used by the current release

The current release adds a third sequence-level distillation stage. The teacher is `google/gemma-4-E2B-it`; Gemma 4 is distributed under Apache 2.0, but this does not remove restrictions inherited from the earlier base-training mixture.

Teacher generation is implemented in `training/generate_distill_data.py`. The Gemma 4 E2B-it checkpoint stores the text model below multimodal-style `model.language_model.*` keys, so the script instantiates the text-only causal-LM class and copies the matching language-model tensors rather than using the normal multimodal auto-loader path. The generation pass used 273 prompt jobs across science, health, economics, programming, writing, logic, and everyday-life topics. It produced two JSONL files:

- `seed_rows.jsonl`: concise grounded seed questions and paraphrases;
- `topic_rows.jsonl`: broader topic questions and answers.

Because the seed split is deliberately redundant, the final mixture also includes synthetic procedural data from `training/generate_procedural_zh.py`: exact multiplication/addition/subtraction, price and percentage calculations, ordering, syllogisms, conditional rules, translation, and common Python/SQL/Git operations. This file is fully template-generated by the project and is license-clean.

The packing script is `training/prepare_distill_data.py`. It filters malformed JSONL, duplicate questions, mostly unrelated Latin output, refusals, and overlong examples, then packs examples with `RowWriter` in the same format as the earlier stages. The selected v6 mixture used:

```text
Gemma/procedural unique examples   2286
procedural extra repetitions       858 encoded occurrences
curated QA repetitions             2320 encoded occurrences (116 unique x 20)
Alpaca replay                      500 examples
packed rows                        1287
used tokens                        289,237
supervised tokens                  217,334
fill ratio                         0.878
```

Representative preparation command:

```bash
python3 training/prepare_distill_data.py \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --inputs distill_full/seed_rows.jsonl distill_full/topic_rows.jsonl procedural_zh.jsonl \
  --boost-input procedural_zh.jsonl --boost-repeat 2 \
  --curated-replay training/curated_zh_qa.jsonl --curated-repeat 20 \
  --alpaca-replay data_raw/alpaca.json --alpaca-cap 500 \
  --out packed_distill
```

Representative fine-tune command:

```bash
python3 training/train_gpu.py \
  --data /path/to/packed_distill \
  --tokenizer tokenizer/tokenizer_pdf_v1.json \
  --out /path/to/train_distill \
  --steps 100 --batch 32 --seq 256 \
  --lr 2e-4 --min-lr 2e-5 --warmup 10 \
  --d-model 480 --layers 10 --heads 8 --kv-heads 2 \
  --weight-decay 0.05 --eval-every 25 --save-every 25 \
  --resume /path/to/previous_tinygpt27_checkpoint.pt
```

The selected run reached validation loss 1.1021 on this narrow repeated mixture. That value is useful for comparing identical experiments but is not comparable with the broader base/knowledge validation losses.

The original fp32 checkpoint was unavailable during the distillation pilot, so `training/tgq_to_checkpoint.py` reconstructs a lossy fp32 checkpoint by dequantizing the released TGQ8 artifact. This worked in practice, but retaining real fp32 checkpoints is preferable.

### Distillation evaluation result

On a 54-prompt JavaScript-runtime evaluation, the distilled release is substantially more reliable than the first 27M release. In particular, it answers the following correctly in greedy decoding:

- exact arithmetic such as `60的25%是多少` and `苹果3元一个，买4个多少钱`;
- common Python/Git/SQL operations;
- sound in vacuum, earthquake safety, compound interest, stocks versus funds, overfitting;
- polite rewriting, cache, backup, reading habit, and other everyday questions.

A heuristic keyword scorer passed 30/31 of a 31-item core subset. The single reported failure was a false negative in the scorer: the model answers identity as a `小型中文语言模型`, while the scorer looked for the exact contiguous string `小型语言模型`. Manual inspection still shows occasional short-answer truncation or wrong continuations, so this is not a general-assistant quality claim.

## Decoding lessons

Do not judge the model only by PyTorch greedy output. Quantization and runtime decoding constraints affect generation.

Important project-specific finding: aggressive `noRepeatNgram=3` looked attractive as a repetition suppressor but damaged exact factual and code completions. The final runtime uses a mild repetition penalty (`1.05`), repeated-tail cutting, and a small EOS logit bias (`eosBias: 1`). The EOS bias compensates for weak end-of-sequence calibration in the tiny fine-tuned model; without it, greetings and some short answers can continue into unrelated boilerplate.

## Data licensing warning

The current mixture is not license-clean. In particular, BELLE-derived and Alpaca-style data impose non-commercial/research restrictions or uncertainty, ShareGPT-derived data has unclear provenance, and Wikipedia text is CC BY-SA. Treat released artifacts as research/demo-only unless you replace the data and retrain. See `../NOTICE.md`.
