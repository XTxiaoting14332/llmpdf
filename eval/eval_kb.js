#!/usr/bin/env node
/* Evaluate deterministic embedded-KB retrieval against representative Chinese queries. */
const fs = require("fs");
const vm = require("vm");

function readMaybeUtf16be(path) {
  const b = fs.readFileSync(path);
  if (b[0] !== 0xfe || b[1] !== 0xff) return b.toString("utf8");
  const swapped = Buffer.allocUnsafe(b.length - 2);
  for (let i = 2; i + 1 < b.length; i += 2) {
    swapped[i - 2] = b[i + 1];
    swapped[i - 1] = b[i];
  }
  return swapped.toString("utf16le");
}

const payload = process.argv[2] || "dist/tgq_payload_utf16_27m.js";
const ctx = { console, Uint8Array, JSON, Error, Date, String };
vm.createContext(ctx);
for (const f of [payload, "runtime/tgq_payload_decoder.js", "runtime/tinygpt_runtime.js", "runtime/kb_runtime.js"]) {
  vm.runInContext(readMaybeUtf16be(f), ctx, { filename: f });
}

const positive = [
  ["长江有多长？", "6300公里"],
  ["黄河有多长？", "5464千米"],
  ["亚马逊河有多长？", "6,437公里"],
  ["法国的首都是哪里？", "巴黎"],
  ["日本的首都是哪里？", "東京"],
  ["美国的首都是哪里？", "华盛顿哥伦比亚特区"],
  ["中国的首都是哪里？", "北京市"],
  ["珠穆朗玛峰有多高？", "8848.86米"],
  ["黑洞是什么？", "引力"],
  ["地球是什么？", "行星"],
  ["元素周期表是什么？", "元素"],
  ["北京市是什么？", "首都"],
  ["上海是什么城市？", "直"],
  ["故宫是什么？", "皇"],
  ["李白是谁？", "唐朝诗人"],
  ["岳飞是谁？", "南宋"],
  ["爱因斯坦是谁？", "相对论"],
  ["第二次世界大战是什么时候？", "1939"],
  ["火星是什么？", "行星"],
  ["太阳是什么？", "恆星"],
  ["长城是干什么的？", "抵御"],
  ["恐龙是什么？", "爬行动物"],
  ["什么是人工智能？", "学习"]
];
const negative = [
  "你好",
  "60的25%是多少",
  "帮我写一句新年祝福",
  "为什么会下雨",
  "地球为什么会有四季",
  "黑洞是怎么形成的",
  "怎样开始学习 Python",
  "用 Python 怎么反转一个列表",
  "Git 怎么撤销最后一次提交",
  "SQL 里的 WHERE 有什么用",
  "股票和基金有什么区别",
  "地震时应该怎么办",
  "什么是通货膨胀",
  "神经网络的权重是什么"
];
let pass = 0;
const rows = [];
for (const [query, expected] of positive) {
  const answer = ctx.KnowledgeBase.answer(query);
  const hit = !!answer;
  const ok = hit && answer.indexOf(expected) >= 0;
  if (ok) pass++;
  rows.push({ query, expected, hit, ok, answer });
}
let negativePass = 0;
for (const query of negative) {
  const answer = ctx.KnowledgeBase.answer(query);
  const ok = answer === null;
  if (ok) negativePass++;
  rows.push({ query, expected: "<no KB hit>", hit: !!answer, ok, answer });
}
const total = positive.length + negative.length;
const score = pass + negativePass;
console.log(JSON.stringify({ entries: ctx.KnowledgeBase.count(), positive: pass + "/" + positive.length, negative: negativePass + "/" + negative.length, score: score + "/" + total, rows }, null, 2));
if (score < total - 1) process.exitCode = 1;
