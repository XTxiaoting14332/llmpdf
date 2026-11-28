#!/usr/bin/env node
"use strict";
const fs = require("fs");
const TinyGPT = require("../runtime/tinygpt_runtime");
const file = process.argv[2];
if (!file) {
  console.error("usage: node eval_tgq.js model.tgq [out.json] [--prompts prompts.json]");
  process.exit(2);
}
const prompts = [
  "你好", "你是谁", "我心情不好", "为什么会下雨", "雨是怎么形成的",
  "地球为什么会有四季", "怎么才能睡得好", "什么是人工智能", "什么是通货膨胀",
  "黑洞是什么", "什么是黑洞", "黑洞是怎么形成的", "什么是USDT", "感冒了应该怎么办",
  "怎样开始学习 Python", "怎样提高英语口语", "苹果比橘子贵，橘子比香蕉贵，哪个最便宜",
  "如果加班我就不去，今天加班了，我去吗", "9乘以7等于多少", "写一句鼓励自己的话",
  "帮我写一条简短的请假消息", "把“今天天气很好”翻译成英文", "用 Python 怎么反转一个列表",
  "火车和飞机有什么区别", "为什么海水是咸的", "小孩子不爱吃饭怎么办",
  "给我三个保持健康的建议", "什么是光合作用", "怎样缓解工作压力"
];
let evalPrompts = prompts;
const promptsFlag = process.argv.indexOf("--prompts");
if (promptsFlag !== -1) {
  const promptsFile = process.argv[promptsFlag + 1];
  if (!promptsFile) {
    console.error("--prompts requires a JSON file path");
    process.exit(2);
  }
  evalPrompts = JSON.parse(fs.readFileSync(promptsFile, "utf8"));
}
const model = TinyGPT.load(new Uint8Array(fs.readFileSync(file)));
const results = [];
for (const prompt of evalPrompts) {
  const chat = TinyGPT.createChat(model, {
    maxNew: 90,
    temperature: 0,
    topK: 40,
    topP: 0.9,
    repetitionPenalty: 1.05,
    eosBias: 1,
    seed: 1234
  });
  chat.ask(prompt);
  const t = Date.now();
  while (!chat.done) chat.step();
  results.push({ prompt, answer: chat.answer, ms: Date.now() - t });
  console.log(`你  > ${prompt}\nAI  > ${chat.answer}\n`);
}
if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(results, null, 2));
