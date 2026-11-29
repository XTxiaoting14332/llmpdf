#!/usr/bin/env node
/* Smoke-test the embedded KB retriever and PDF glue without opening a viewer. */
const fs = require("fs");
const vm = require("vm");

function readUtf16be(path) {
  const b = fs.readFileSync(path);
  if (b[0] !== 0xfe || b[1] !== 0xff) throw new Error(path + " is not UTF-16BE with BOM");
  const swapped = Buffer.allocUnsafe(b.length - 2);
  for (let i = 2; i + 1 < b.length; i += 2) {
    swapped[i - 2] = b[i + 1];
    swapped[i - 1] = b[i];
  }
  return swapped.toString("utf16le");
}

const fields = {
  input: { value: "" },
  output: { value: "" },
  status: { value: "" },
  speed: { value: "" }
};
const ctx = {
  console, Uint8Array, JSON, Error, Date, String,
  this: null,
  app: {
    setTimeOut() {}, setInterval() { return 1; }, clearInterval() {}
  },
  getField(name) { return fields[name]; }
};
ctx.PDF_DOC = ctx;
vm.createContext(ctx);
for (const f of process.argv.slice(2)) {
  const source = f.endsWith(".js") && fs.readFileSync(f).slice(0, 2).equals(Buffer.from([0xfe, 0xff]))
    ? readUtf16be(f)
    : fs.readFileSync(f, "utf8");
  vm.runInContext(source, ctx, { filename: f });
}

if (ctx.KnowledgeBase.count() < 3500) throw new Error("unexpected KB row count");
for (const [query, expected] of [
  ["长江有多长？", "6300公里"],
  ["什么是黑洞", "事件"],
  ["珠穆朗玛峰是什么", "8848.86米"]
]) {
  const answer = ctx.KnowledgeBase.answer(query);
  if (!answer || answer.indexOf(expected) < 0) throw new Error("bad KB answer for " + query);
}
if (ctx.KnowledgeBase.answer("你好") !== null) throw new Error("greeting should not hit KB");

ctx.pdfLlmPendingInput = "长江有多长？";
ctx.pdfStartChatDeferred();
if (fields.output.value.indexOf("6300公里") < 0) throw new Error("PDF glue did not use KB answer");
if (fields.status.value !== "完成") throw new Error("PDF glue did not complete retrieval answer");
console.log("kb runtime smoke test passed");
