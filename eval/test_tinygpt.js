#!/usr/bin/env node
"use strict";

const fs = require("fs");
const TinyGPT = require("../runtime/tinygpt_runtime");

function usage() {
  console.error("usage: node test_tinygpt.js <model.tgq> [prompt] [maxNew] [temperature]");
  process.exit(2);
}

const file = process.argv[2];
if (!file) usage();
const prompt = process.argv[3] || "为什么会下雨";
const maxNew = parseInt(process.argv[4] || "80", 10);
const temperature = parseFloat(process.argv[5] || "0");

const bytes = new Uint8Array(fs.readFileSync(file));
const t0 = Date.now();
const model = TinyGPT.load(bytes);
console.error(`loaded in ${Date.now() - t0} ms: vocab=${model.vocabSize} dim=${model.dim} layers=${model.nLayers} heads=${model.nHeads}/${model.nKVHeads} hidden=${model.hiddenDim} seq=${model.maxSeqLen}`);

const tokenizerTests = [
  "你好",
  "你好世界",
  "为什么 会下雨？",
  "我心情不好",
  "abc123",
  "Python AI machine learning",
];
let tokenizerFailures = 0;
for (const text of tokenizerTests) {
  const got = TinyGPT.encodeText(model, text);
  const roundtrip = TinyGPT.decodeIds(model, got);
  const ok = roundtrip === text;
  if (!ok) tokenizerFailures++;
  console.error(`tokenizer ${JSON.stringify(text)}: ${JSON.stringify(got)} ${ok ? "roundtrip OK" : "ROUNDTRIP " + JSON.stringify(roundtrip)}`);
}
if (tokenizerFailures) console.error(`warning: ${tokenizerFailures} tokenizer roundtrips differ`);

const chat = TinyGPT.createChat(model, {
  maxNew,
  temperature,
  topK: 40,
  topP: 0.9,
  repetitionPenalty: 1.05,
  eosBias: 1,
  repetitionWindow: 48,
  seed: 1234,
});
chat.ask(prompt);

let prefillSteps = 0;
let decodeSteps = 0;
const start = Date.now();
while (!chat.done) {
  const ev = chat.step();
  if (ev.phase === "prefill") prefillSteps++;
  if (ev.phase === "decode") {
    decodeSteps++;
    process.stdout.write(ev.text);
  }
}
const elapsed = (Date.now() - start) / 1000;
console.log();
console.error(`prefill=${prefillSteps} tokens, decode=${decodeSteps} tokens, total=${elapsed.toFixed(2)} s, decode=${elapsed > 0 ? (decodeSteps / elapsed).toFixed(2) : "?"} tok/s-ish (including prefill)`);
