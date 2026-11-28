#!/usr/bin/env node
"use strict";
const fs = require("fs");
const TinyGPT = require("../runtime/tinygpt_runtime");
const file = process.argv[2] || "dist/tinygpt27_final.tgq";
const prompt = process.argv[3] || "为什么会下雨";
const maxNew = parseInt(process.argv[4] || "80", 10);
const model = TinyGPT.load(new Uint8Array(fs.readFileSync(file)));
const chat = TinyGPT.createChat(model, { maxNew, temperature: 0 });
chat.ask(prompt);
let prefillTokens = 0, decodeTokens = 0, prefillMs = 0, decodeMs = 0;
while (!chat.done) {
  const t = Date.now();
  const ev = chat.step();
  const dt = Date.now() - t;
  if (ev.phase === "prefill") { prefillTokens++; prefillMs += dt; }
  if (ev.phase === "decode") { decodeTokens++; decodeMs += dt; }
}
console.log(JSON.stringify({
  prompt,
  answer: chat.answer,
  prefillTokens,
  decodeTokens,
  prefillMs,
  decodeMs,
  prefillTokPerSec: prefillMs ? prefillTokens / (prefillMs / 1000) : 0,
  decodeTokPerSec: decodeMs ? decodeTokens / (decodeMs / 1000) : 0,
  answerChars: chat.answer.length,
  decodeCharsPerSec: decodeMs ? chat.answer.length / (decodeMs / 1000) : 0,
}, null, 2));
