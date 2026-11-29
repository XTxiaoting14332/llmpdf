# llmpdf

[English README](README.md)

这是一个概念验证项目：把一个中文小型对话模型直接嵌入 PDF 文件，并利用 PDF 查看器自带的 JavaScript 引擎运行推理。

当前 v0.3.0 release 使用一个 **2726 万参数**的 decoder-only Transformer，量化到自定义 Q8 格式，并额外内嵌确定性的中文维基百科知识库。模型、tokenizer、知识卡片、推理 runtime 和聊天 UI 全部包含在同一个 PDF 中。大型二进制文件不放进 Git 历史，而是作为 GitHub Release 附件发布：

```text
llmpdf.pdf              29.10 MiB
tinygpt27_final.tgq     27.77 MiB
```

![PDFium smoke test](docs/images/llmpdf_kb_pdfium_smoke.png)

## 这个项目是什么

- 一个纯 JavaScript Transformer 推理 runtime；
- 一个嵌入 byte-level BPE tokenizer 的紧凑 TGQ8 模型格式；
- 一种把二进制模型编码进 PDF `/JS` stream 的 UTF-16BE payload 技术；
- 一个带实时 decode 速度显示、并绕过 PDFium 焦点/事件限制的 AcroForm 聊天界面；
- 一个实验性的中文维基百科内嵌知识库和确定性本地检索器；
- 用于复现模型训练和评测的脚本。

它不是通用 ChatGPT 替代品。它更像一个窄域玩具模型，以及一个展示“PDF JavaScript 到底能做什么”的工程项目。

## 快速开始

### 打开 PDF demo

先下载 Release 附件：

```bash
./scripts/download_artifacts.sh
```

然后用 Firefox 的内置 PDF 查看器打开（当前实测表现最佳）；Chromium 或 Edge 也可以运行：

```text
dist/llmpdf.pdf
```

也可以直接从 [GitHub Releases](https://github.com/XTxiaoting14332/llmpdf/releases) 下载 `llmpdf.pdf`。

注意：

- PDF 内包含约 36.6 MiB 的 UTF-16BE JavaScript 源码。Chromium PDFium 可能需要几十秒解析，之后状态栏才会显示 `JS ready`。
- 实测 Firefox 内置 PDF 查看器生成速度最快；Chromium PDFium 可以运行，但 PDF JavaScript 处于 jitless 执行模式，吐字明显更慢。
- 第一次生成更慢，因为还需要解码 payload 并初始化模型。
- 生成过程按 token 分片执行，以尽量避免查看器完全卡死。

### 在 Node.js 中运行模型

不需要 npm 依赖：

```bash
node eval/test_tinygpt.js dist/tinygpt27_final.tgq '黑洞是什么' 80 0
```

批量评测：

```bash
node eval/eval_tgq.js dist/tinygpt27_final.tgq /tmp/eval.json
```

### 重新构建 PDF

如果还没有下载 TGQ artifact，先运行 `./scripts/download_artifacts.sh`。

建议先创建 Python 虚拟环境：

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

训练/数据处理还需要额外安装 `requirements-training.txt`；仅重建 PDF 不需要这些依赖。

然后执行：

```bash
make build-pdf
```

等价的手动命令：

```bash
python3 pdf/make_payload_js.py dist/tinygpt27_final.tgq dist/tgq_payload_utf16_27m.js --mode utf16be --kb-input kb/kb_zhwiki_vital.jsonl
python3 pdf/build_pdf_bundle.py dist/tgq_payload_utf16_27m.js dist/tinygpt27_pdf_stream.bin
python3 pdf/make_chat_pdf.py dist/tinygpt27_pdf_stream.bin dist/llmpdf_rebuilt.pdf
```

## 部署 demo 页面

仓库根目录已经包含静态 `index.html` 和 `vercel.json`。如果要部署类似 linux.doompdf.dev 的入口页，把这个仓库导入 Vercel，项目类型选择静态/Other。部署时 `scripts/build_vercel.sh` 会从 GitHub Release 下载 PDF，并把静态输出写入 `public/`。入口页会显示在 `/`，PDF 会通过 rewrite 暴露在 `/llmpdf.pdf`，实际文件来自输出目录里的 `dist/llmpdf.pdf`。

## 内嵌知识库 demo

v0.3.0 是一个实验性的检索增强 PDF release。它内嵌 3,943 张紧凑知识卡片，来源是中文维基百科基础条目体系：全球第三级基础条目，以及中文领域基础条目里的人物、历史、地理、文化子列表。卡片保存在 `kb/kb_zhwiki_vital.jsonl`，并和模型一起嵌入同一个压缩后的 PDF JavaScript payload。

检索过程完全本地、确定性执行：

- 实体/别名匹配和面向问题的信息抽取都在 PDF JavaScript 中运行；
- 命中知识库时直接返回嵌入卡片中的事实，而不是让 27M 小模型凭参数记忆事实；
- 未命中时回退到原来的 27M 聊天模型；
- 运行时不访问网络。

这是有意牺牲“生成式润色”，优先保证事实可靠性。在 Node.js 评测中，当前检索器通过了 23/23 个代表性世界知识问题，并正确避开了全部 14 个非知识、操作型、算术、代码、翻译和多步推理问题（`eval/eval_kb.js`）。知识库版 PDF 约 29.10 MiB，只比纯模型版大约 1.2 MiB，因为 `/JS` stream 会经过 Flate 压缩。

这些知识文本是直接复刻在 PDF 里的，不只是被模型学习过。中文维基百科文本使用 CC BY-SA，因此生成的 PDF 页面包含可见署名；再分发时也必须保留相应署名/相同方式共享义务。见 `NOTICE.md`。

如果要从 MediaWiki API 重新构建知识卡片，先安装 `requirements-training.txt`，然后运行：

```bash
python3 kb/build_vital_wiki_kb.py kb/kb_zhwiki_vital.jsonl --refresh
```

脚本会把较大的 API extract 缓存到 `kb/vital_extract_cache.json`；这个缓存有意不纳入 Git。

## 兼容性

| 查看器 | 状态 |
|---|---|
| Firefox 内置 PDF viewer / pdf.js | 已在 Linux 上实测验证；当前表现最佳 |
| Chromium PDF viewer / PDFium | 已在 Linux 上验证；可运行，但 jitless 执行导致生成较慢 |
| Microsoft Edge PDF viewer | 理论上可行，未完整验证 |
| Firefox 之外的 generic/web pdf.js | 未验证 |
| Adobe Acrobat | 未验证 |
| 手机 PDF 查看器 | 通常不支持 |

根据当前实测结果，推荐使用 Firefox 内置 PDF 查看器。Chromium PDFium 仍是表单焦点/事件 workaround 的参考实现，因为这套机制最初是针对 PDFium 行为设计的。

## 模型效果

当前 27M 版本在窄域中文问答上明显强于之前的 15M 实验版，也强于第一个未蒸馏的 27M 发布版。附带的评测中，以下问题可以正确回答：

- `为什么会下雨`
- `黑洞是什么` / `什么是黑洞` / `黑洞是怎么形成的`
- `地球为什么会有四季`
- `什么是通货膨胀`
- `什么是USDT`
- `什么是光合作用`
- `用 Python 怎么反转一个列表`
- `9乘以7等于多少`
- 简单逻辑、翻译、请假消息、健康建议等问题

完整输出见 `eval/eval_runtime_27m.json`。

已知限制：

- 开放域事实仍可能幻觉；
- 长回答可能退化或截断；
- 数学、复杂代码、多步推理不可靠；
- 生成速度强烈依赖查看器；Chromium PDFium 的 jitless JavaScript 环境较慢，Firefox 内置查看器在当前实测中表现最佳。

## 目录结构

```text
runtime/       手写纯 JS TGQ8 runtime、知识库检索器和 PDF 交互 glue
pdf/           payload 编码、JS stream 拼接、PDF 表单构建
export/        PyTorch checkpoint 到 TGQ8 的导出器
training/      模型、tokenizer、数据准备、训练、评测脚本
eval/          Node.js smoke test、benchmark、批量评测、知识库检索评测
kb/            中文维基百科紧凑知识卡片和构建脚本
tokenizer/     发布模型使用的 byte-level BPE tokenizer
docs/          PDFium 笔记、TGQ8 格式、训练说明
dist/          准备发布的 demo PDF 和 TGQ 模型
```

## 训练

模型先从零训练中文指令/对话和维基百科派生知识问答；当前发布版在此基础上继续训练，混入 Gemma 4 E2B-it 生成的 sequence-level 蒸馏数据、许可证干净的程序化算术/逻辑数据、项目人工整理 QA 和少量回放数据。详见 [docs/training.md](docs/training.md)。

发布版 TGQ 配置：

```text
vocab      6374
d_model    480
layers     10
heads      8 个 query head / 2 个 KV head
hidden     1280
seq len    256
参数量     27.26M
```

## 许可证和使用限制

- **源代码：** MIT license，见 [LICENSE](LICENSE)。
- **模型权重和生成的 PDF：** 带有明显上游数据限制的研究/演示 artifact。不要在未做法律审查前把它们当作可自由商用或宽松授权的内容。见 [NOTICE.md](NOTICE.md) 和 [MODEL_CARD.md](MODEL_CARD.md)。

训练数据中包含非商业、仅限研究、GPL、许可证不明或 CC BY-SA 的来源。实验性知识库版 PDF 还会直接复刻中文维基百科文本，因而带有明确的 CC BY-SA 署名/相同方式共享义务。保守解释是：当前发布的模型和 PDF **仅用于非商业研究和演示**。

## SHA256

```text
600c8353a26fb05a5bc3a6742fb8c6ff439be25f1708d3523ebbc9a633ee337a  dist/llmpdf.pdf
77c6e564745645b0e99973ccc91a8c56919e6780a4ed85fa37b45298a819c8b3  dist/tinygpt27_final.tgq
```
