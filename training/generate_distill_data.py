#!/usr/bin/env python3
"""Generate a small Chinese distillation corpus with a Gemma 4 teacher.

The script intentionally asks for JSONL rows rather than free-form prose so the
output can be filtered and packed by prepare_distill_data.py. It writes partial
results after every batch, making long Colab runs safe to resume/inspect.
"""
import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

SYSTEM_PROMPT = (
    "你是严谨的中文训练数据生成器。你只输出用户要求的 JSON Lines 数据，"
    "不输出解释、标题、 Markdown 代码围栏或额外废话。答案必须简洁、准确、自然。"
)

TOPICS = [
    ("科学常识", "黑洞", "定义、形成、事件视界"), ("科学常识", "下雨和云", "蒸发、凝结、降水"),
    ("科学常识", "四季变化", "地轴倾角和公转"), ("科学常识", "雷电", "形成原因和安全常识"),
    ("科学常识", "海水", "为什么是咸的、潮汐"), ("科学常识", "光合作用", "过程和意义"),
    ("科学常识", "进化", "自然选择和适应"), ("科学常识", "引力", "质量、运动和日常现象"),
    ("科学常识", "惯性", "定义和生活例子"), ("科学常识", "疫苗", "原理和作用"),
    ("科学常识", "病毒和细菌", "区别和传播"), ("科学常识", "基因", "遗传和变异"),
    ("科学常识", "睡眠", "睡眠周期和记忆"), ("科学常识", "气候变化", "温室效应和极端天气"),
    ("科学常识", "地震", "成因、震级和避震"), ("科学常识", "火山", "形成和喷发"),
    ("科学常识", "龙卷风", "形成和避险"), ("科学常识", "月亮", "月相和潮汐"),
    ("科学常识", "声音", "传播、回声和分贝"), ("科学常识", "光", "反射、折射和颜色"),
    ("健康生活", "感冒发烧", "居家护理和就医信号"), ("健康生活", "咳嗽", "常见原因和缓解"),
    ("健康生活", "运动", "入门计划和注意事项"), ("健康生活", "饮食", "均衡饮食和控糖控盐"),
    ("健康生活", "睡眠", "入睡困难和作息"), ("健康生活", "压力", "缓解压力和放松"),
    ("健康生活", "护眼", "屏幕使用和眼疲劳"), ("健康生活", "久坐", "危害和改善"),
    ("健康生活", "喝水", "饮水量和口渴"), ("健康生活", "口腔卫生", "刷牙和牙线"),
    ("健康生活", "洗手", "正确方法和疾病预防"), ("健康生活", "过敏", "常见诱因和处理"),
    ("健康生活", "胃痛", "常见原因和就医信号"), ("健康生活", "头痛", "休息、诱因和危险信号"),
    ("健康生活", "儿童饮食", "挑食和营养均衡"), ("健康生活", "体重管理", "热量、运动和习惯"),
    ("经济科技", "通货膨胀", "定义、原因和影响"), ("经济科技", "利息和复利", "计算和区别"),
    ("经济科技", "股票", "基本概念和风险"), ("经济科技", "基金", "类型和费用"),
    ("经济科技", "比特币", "基本概念和风险"), ("经济科技", "USDT", "稳定币概念和风险"),
    ("经济科技", "区块链", "基本原理和用途"), ("经济科技", "人工智能", "概念、能力和局限"),
    ("经济科技", "机器学习", "训练、泛化和过拟合"), ("经济科技", "深度学习", "神经网络和表示学习"),
    ("经济科技", "神经网络", "神经元、层和权重"), ("经济科技", "云计算", "按需资源和部署"),
    ("经济科技", "数据库", "索引、事务和查询"), ("经济科技", "API", "接口、请求和认证"),
    ("经济科技", "缓存", "命中、失效和性能"), ("经济科技", "操作系统", "进程、内存和文件"),
    ("编程技术", "Python 入门", "变量、列表、字典和循环"), ("编程技术", "Python 常用操作", "切片、排序、反转和文件"),
    ("编程技术", "JavaScript 入门", "数组、对象、函数和异步"), ("编程技术", "Git", "提交、分支和冲突"),
    ("编程技术", "Linux", "文件、权限和常用命令"), ("编程技术", "SQL", "查询、筛选和连接"),
    ("编程技术", "调试", "复现、日志和二分定位"), ("编程技术", "正则表达式", "匹配、分组和转义"),
    ("学习写作", "学习方法", "主动回忆和间隔重复"), ("学习写作", "英语口语", "练习方法和纠错"),
    ("学习写作", "背单词", "记忆方法和复习"), ("学习写作", "总结文本", "提炼重点和压缩"),
    ("学习写作", "请假消息", "简短礼貌的表达"), ("学习写作", "邮件写作", "主题、称呼和结尾"),
    ("学习写作", "鼓励表达", "简短真诚的句子"), ("学习写作", "中英翻译", "直意结合和 idiomatic 表达"),
    ("学习写作", "简历", "经历描述和量化结果"), ("学习写作", "面试", "自我介绍和回答结构"),
    ("学习写作", "时间管理", "优先级和番茄钟"), ("学习写作", "阅读", "速读、精读和笔记"),
    ("逻辑数学", "简单算术", "乘除、百分比和单位换算"), ("逻辑数学", "比较推理", "价格、快慢和高矮排序"),
    ("逻辑数学", "条件推理", "如果那么和必要条件"), ("逻辑数学", "平均数", "计算和解释"),
    ("逻辑数学", "概率", "基本概率和独立事件"), ("逻辑数学", "几何", "面积、周长和角度"),
    ("生活实用", "烹饪", "米饭、鸡蛋和简单家常菜"), ("生活实用", "旅行", "打包、订票和安全"),
    ("生活实用", "天气", "看懂天气预报和穿衣"), ("生活实用", "清洁", "厨房、衣物和除味"),
    ("生活实用", "安全", "用电、用气和消防"), ("生活实用", "交通", "地铁、公交和换乘"),
    ("生活实用", "手机", "存储、耗电和隐私设置"), ("生活实用", "电脑", "卡顿、备份和文件管理"),
    ("生活实用", "礼仪", "餐桌、聊天和公共场合"), ("生活实用", "宠物", "猫狗喂养和疫苗"),
    ("生活实用", "植物", "浇水、光照和烂根"), ("生活实用", "购物", "比价、退换货和发票"),
]


def norm_space(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def valid_row(obj):
    if not isinstance(obj, dict):
        return None
    user = norm_space(obj.get("user"))
    ans = norm_space(obj.get("assistant"))
    if not (4 <= len(user) <= 120 and 8 <= len(ans) <= 260):
        return None
    if user == ans or "http" in user or "http" in ans:
        return None
    bad = ["作为人工智能", "作为一个AI", "我无法回答", "不能提供", "抱歉，我无法"]
    if any(x in ans for x in bad):
        return None
    return {"user": user, "assistant": ans}


def parse_jsonl(text):
    text = text.strip()
    text = re.sub(r"^```(?:jsonl?|JSONL?)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    rows = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.startswith("```"):
            continue
        if "{" in line and "}" in line:
            line = line[line.find("{"):line.rfind("}") + 1]
        try:
            row = valid_row(json.loads(line))
        except Exception:
            row = None
        if row:
            rows.append(row)
    if rows:
        return rows
    # Fallback for Q/A plain text output.
    chunks = re.split(r"\n\s*(?:---|\d+[.、])\s*\n?", text)
    for chunk in chunks:
        m = re.search(r"(?:Q|问题|用户)[:：]\s*(.+?)\s*(?:A|回答|助手)[:：]\s*(.+)", chunk, re.S)
        if m:
            row = valid_row({"user": m.group(1), "assistant": m.group(2)})
            if row:
                rows.append(row)
    return rows


def load_teacher(model_path):
    cfg = AutoConfig.from_pretrained(model_path).text_config
    # Prefer SDPA for the text decoder. Manual construction avoids instantiating
    # the audio tower, whose chunked attention requires eager in transformers 5.x.
    # Constructing directly on CUDA also preserves non-persistent rotary/table
    # buffers; meta + to_empty leaves those uninitialized and produces garbage.
    try:
        cfg._attn_implementation = "sdpa"
    except Exception:
        pass
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            model = Gemma4ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(old_dtype)
    model.eval()

    # Stream only the language-model tensors into the already initialized CUDA
    # module. This avoids a second multi-GB CPU copy of the model. Upper layers
    # in this checkpoint carry unused pre-sharing K/V weights, so unexpected
    # keys are counted but intentionally ignored.
    target = dict(model.named_parameters())
    target.update(dict(model.named_buffers()))
    copied = 0
    unexpected = []
    with safe_open(os.path.join(model_path, "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            if not key.startswith("model.language_model."):
                continue
            name = "model." + key[len("model.language_model."):]
            if name not in target:
                unexpected.append(name)
                continue
            tensor = f.get_tensor(key)
            with torch.no_grad():
                target[name].copy_(tensor.to(device="cuda", dtype=target[name].dtype))
            del tensor
            copied += 1
    print(f"teacher load copied={copied} ignored_unexpected={len(unexpected)}", flush=True)
    if unexpected:
        print("unexpected sample", unexpected[:12], flush=True)
    model.tie_weights()
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    template_file = Path(model_path) / "chat_template.jinja"
    if template_file.exists():
        tok.chat_template = template_file.read_text(encoding="utf-8")
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok


def render_chat(tok, user_prompt):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate_batch(model, tok, prompts, max_new_tokens, temperature, top_p, batch_size):
    outs = []
    for off in range(0, len(prompts), batch_size):
        chunk = prompts[off:off + batch_size]
        texts = [render_chat(tok, p) for p in chunk]
        inputs = tok(texts, padding=True, return_tensors="pt").to("cuda")
        width = inputs["input_ids"].shape[1]
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=temperature, top_p=top_p)
        if tok.pad_token_id is not None:
            kwargs["pad_token_id"] = tok.pad_token_id
        t0 = time.time()
        output = model.generate(**inputs, **kwargs)
        dt = time.time() - t0
        total_new = 0
        for row in output:
            gen = row[width:]
            total_new += int((gen != tok.pad_token_id).sum().item()) if tok.pad_token_id is not None else len(gen)
            outs.append(tok.decode(gen, skip_special_tokens=True))
        print(f"batch {off // batch_size + 1}: {len(chunk)} prompts, {dt:.1f}s, about {total_new / max(dt, 1e-6):.1f} tok/s", flush=True)
    return outs


def seed_prompt(obj, variants):
    return f"""基于下面的参考问答，生成 {variants} 个语义相同或高度相关但问法不同的中文用户问题，并分别给出简洁准确的回答。
要求：
1. 问法覆盖“什么是X”“X是什么”“为什么会X”“怎么办”“怎么做”等自然变化，但不要超出参考事实。
2. 回答必须与参考答案事实一致，可以改写得更清楚，控制在 30 到 100 个汉字。
3. 输出 JSON Lines，每行一个对象：{{"user":"问题","assistant":"回答"}}
4. 只输出数据行，不要输出解释。

参考问题：{obj['user']}
参考答案：{obj['assistant']}"""


def topic_prompt(domain, topic, angle, round_idx, count):
    style = "偏事实解释" if round_idx == 0 else "偏实用建议、简单操作和轻微推理"
    return f"""生成 {count} 条高质量中文短问答训练数据，主题是“{domain}/{topic}”，角度是“{angle}”，风格{style}。
要求：
1. 每条 user 是普通用户自然提出的问题或指令，问法要有差异，不要都以“什么是”开头。
2. assistant 直接回答，准确具体，控制在 30 到 100 个汉字；编程题可以给一行简短代码。
3. 不要编造冷门事实，不要涉及时事，不要输出风险免责声明，除非医学上确有必要。
4. 输出 JSON Lines，每行一个对象：{{"user":"问题或指令","assistant":"回答"}}
5. 只输出数据行，不要输出解释、标题或 Markdown。"""


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--curated", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-limit", type=int, default=0)
    ap.add_argument("--seed-variants", type=int, default=6)
    ap.add_argument("--topic-count", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=431)
    ap.add_argument("--skip-seeds", action="store_true")
    ap.add_argument("--skip-topics", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = load_teacher(args.model_path)
    print(f"teacher params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B gpu_mem={torch.cuda.memory_allocated() / 2**30:.2f}GiB", flush=True)

    jobs = []
    if not args.skip_seeds and args.curated:
        curated = [json.loads(x) for x in open(args.curated, encoding="utf-8") if x.strip()]
        if args.seed_limit:
            curated = curated[:args.seed_limit]
        for i, obj in enumerate(curated):
            jobs.append(("seed", i, seed_prompt(obj, args.seed_variants), 760))
    if not args.skip_topics:
        for round_idx in range(args.rounds):
            for i, (domain, topic, angle) in enumerate(TOPICS):
                jobs.append(("topic", round_idx * 1000 + i, topic_prompt(domain, topic, angle, round_idx, args.topic_count), 880))
    if args.smoke:
        jobs = jobs[:args.batch_size]

    meta = {"jobs_total": len(jobs), "started": time.time(), "args": vars(args)}
    (out_dir / "generation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"jobs={len(jobs)}", flush=True)

    counts = {"seed_rows": 0, "topic_rows": 0, "raw_chars": 0}
    batch_jobs = [jobs[i:i + args.batch_size] for i in range(0, len(jobs), args.batch_size)]
    for bi, chunk in enumerate(batch_jobs, 1):
        prompts = [x[2] for x in chunk]
        max_new = max(x[3] for x in chunk)
        outs = generate_batch(model, tok, prompts, max_new, args.temperature, args.top_p, len(chunk))
        for (kind, idx, _prompt, _), text in zip(chunk, outs):
            rows = parse_jsonl(text)
            counts[kind + "_rows"] += len(rows)
            counts["raw_chars"] += len(text)
            append_jsonl(out_dir / f"{kind}_rows.jsonl", rows)
            with open(out_dir / "raw_generations.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": kind, "index": idx, "text": text, "parsed": len(rows)}, ensure_ascii=False) + "\n")
        if bi % 5 == 0 or bi == len(batch_jobs):
            print(f"progress batches={bi}/{len(batch_jobs)} rows={counts['seed_rows'] + counts['topic_rows']}", flush=True)
            (out_dir / "generation_progress.json").write_text(json.dumps({"batch": bi, "batches": len(batch_jobs), **counts}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "generation_done.json").write_text(json.dumps({"done": True, **counts}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps(counts, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
