/*
 * PDF-side integration glue. Concatenate after:
 *   payload + tgq_payload_decoder.js + tinygpt_runtime_dart.js
 * Expected form fields:
 *   input  : text field for the user message
 *   output : multiline text field for the conversation
 * input has a validate action which calls pdfInputValidated(event.value).
 * The visible Send control is a read-only text widget whose main purpose is
 * to take focus and thereby commit the input edit buffer in PDFium.
 */

var PDF_DOC = this;
var pdfLlmState = null;
var pdfLlmPendingInput = "";

function pdfLlmInit() {
  if (pdfLlmState) return pdfLlmState;
  var model = TinyGPT.load(TGQPayload.decodeAuto());
  pdfLlmState = {
    model: model,
    chat: null,
    timer: null,
    inputText: "",
    outputSoFar: ""
  };
  return pdfLlmState;
}

function pdfSetStatus(text) {
  var f = PDF_DOC.getField("status");
  if (f) f.value = text;
}

function pdfAppendOutput(text) {
  var f = PDF_DOC.getField("output");
  if (f) f.value = (f.value || "") + text;
}

function pdfChatTick() {
  var st = pdfLlmState;
  if (!st || !st.chat) return;
  var ev = st.chat.step();
  if (ev.phase === "prefill") {
    pdfSetStatus("理解中 " + ev.position + "/" + ev.total);
    return;
  }
  if (ev.text) {
    pdfAppendOutput(ev.text);
  }
  if (ev.done || st.chat.done) {
    if (st.timer) {
      app.clearInterval(st.timer);
      st.timer = null;
    }
    pdfAppendOutput("\n");
    pdfSetStatus("完成");
  } else {
    pdfSetStatus("生成中 " + ev.generated);
  }
}

function pdfStartChat() {
  try {
    pdfSetStatus("准备中");
    app.setTimeOut("pdfStartChatDeferred()", 50);
  } catch (err) {
    pdfSetStatus("错误: " + err);
  }
}

function pdfInputValidated(text) {
  // PDFium does not deliver mouse/focus additional-actions to widgets, but it
  // does run validate actions when a text field is committed. The visible Send
  // control is therefore a read-only text widget: clicking it commits input,
  // and this validate hook starts generation with event.value.
  if (!text) return;
  pdfLlmPendingInput = text;
  pdfStartChat();
}

function pdfStartChatDeferred() {
  try {
    var inputField = PDF_DOC.getField("input");
    var outputField = PDF_DOC.getField("output");
    var text = pdfLlmPendingInput || (inputField ? inputField.value : "");
    pdfLlmPendingInput = "";
    if (!text) {
      pdfSetStatus("请输入内容");
      return;
    }

    if (outputField) outputField.value = (outputField.value || "") + "你: " + text + "\nAI: ";
    inputField.value = "";
    pdfSetStatus("加载模型");

    var st = pdfLlmInit();
    if (st.timer) {
      app.clearInterval(st.timer);
      st.timer = null;
    }

    st.chat = TinyGPT.createChat(st.model, {
      maxNew: 110,
      temperature: 0,
      topK: 40,
      topP: 0.9,
      repetitionPenalty: 1.05,
      repetitionWindow: 48,
        seed: 1234
    });
    st.chat.ask(text);
    pdfSetStatus("理解中");
    // One forward pass per tick keeps the viewer UI responsive. In PDFium's
    // jitless interpreter a tick is compute-bound anyway, so 20 ms is enough.
    st.timer = app.setInterval("pdfChatTick()", 20);
  } catch (err) {
    pdfSetStatus("错误: " + err);
  }
}

function pdfResetChat() {
  var st = pdfLlmInit();
  if (st.timer) {
    app.clearInterval(st.timer);
    st.timer = null;
  }
  if (st.chat) st.chat.reset();
  var outputField = PDF_DOC.getField("output");
  if (outputField) outputField.value = "";
  pdfSetStatus("已清空");
}

pdfSetStatus("JS ready");
