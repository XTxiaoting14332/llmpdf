PYTHON ?= python3
TGQ ?= dist/tinygpt27_final.tgq
PAYLOAD ?= dist/tgq_payload_utf16_27m.js
STREAM ?= dist/tinygpt27_pdf_stream.bin
OUT ?= dist/llmpdf_rebuilt.pdf

.PHONY: download-artifacts test eval bench build-pdf clean-generated

download-artifacts:
	./scripts/download_artifacts.sh

test:
	node eval/test_tinygpt.js $(TGQ) '黑洞是什么' 80 0

eval:
	node eval/eval_tgq.js $(TGQ) /tmp/llmpdf_eval.json

bench:
	node eval/bench_runtime.js $(TGQ) '为什么会下雨' 30

build-pdf:
	$(PYTHON) pdf/make_payload_js.py $(TGQ) $(PAYLOAD) --mode utf16be
	$(PYTHON) pdf/build_pdf_bundle.py $(PAYLOAD) $(STREAM)
	$(PYTHON) pdf/make_chat_pdf.py $(STREAM) $(OUT)

clean-generated:
	rm -f $(PAYLOAD) $(STREAM) $(OUT)
