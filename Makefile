PYTHON ?= python3
TGQ ?= dist/tinygpt27_final.tgq
KB ?= kb/kb_zhwiki_vital.jsonl
PAYLOAD ?= dist/tgq_payload_utf16_27m.js
STREAM ?= dist/tinygpt27_pdf_stream.bin
OUT ?= dist/llmpdf_rebuilt.pdf

.PHONY: download-artifacts test test-kb eval eval-kb bench build-pdf clean-generated

download-artifacts:
	./scripts/download_artifacts.sh

test:
	node eval/test_tinygpt.js $(TGQ) '黑洞是什么' 80 0

test-kb:
	node eval/test_kb_runtime.js $(PAYLOAD) runtime/tgq_payload_decoder.js runtime/tinygpt_runtime.js runtime/kb_runtime.js runtime/pdf_chat_glue.js

eval:
	node eval/eval_tgq.js $(TGQ) /tmp/llmpdf_eval.json

eval-kb:
	node eval/eval_kb.js $(PAYLOAD)

bench:
	node eval/bench_runtime.js $(TGQ) '为什么会下雨' 30

build-pdf:
	$(PYTHON) pdf/make_payload_js.py $(TGQ) $(PAYLOAD) --mode utf16be --kb-input $(KB)
	$(PYTHON) pdf/build_pdf_bundle.py $(PAYLOAD) $(STREAM)
	$(PYTHON) pdf/make_chat_pdf.py $(STREAM) $(OUT)

clean-generated:
	rm -f $(PAYLOAD) $(STREAM) $(OUT)
