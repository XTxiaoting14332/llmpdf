# PDFium integration notes

This project was originally implemented against behavior observed in Chromium's built-in PDF viewer. These notes record the important PDFium-specific implementation details. Manual testing later showed that Firefox's built-in PDF viewer currently gives the best runtime performance, because Firefox does not use PDFium and executes PDF scripting through its own sandboxed JavaScript environment. The form/event workaround below is still documented as PDFium behavior because that is where it was reverse-engineered and verified first.

## JavaScript payload embedding

The model is embedded directly in the document-level JavaScript `/JS` stream rather than as a PDF attachment. This avoids attachment APIs that are incomplete or inconsistent across viewers.

The payload encoder maps every two payload bytes into one UTF-16 code unit and then encodes the whole script as UTF-16BE. Code units in the surrogate range `D800-DFFF` are escaped as `\uXXXX`; unescaped surrogates would make the text stream invalid Unicode.

Typical overhead is around 1.2x before PDF compression. The model-only `llmpdf.pdf` was 27.86 MiB for a 27.77 MiB TGQ payload because PDF stream compression recovers part of the encoding overhead. The experimental build additionally embeds about 2.5 MiB of JSONL knowledge cards in the same payload; the resulting PDF is about 29.10 MiB, so the compressed size cost is only about 1.2 MiB.

## Viewer constraints

Chromium PDFium uses a restricted JavaScript environment:

- no WebAssembly;
- no filesystem or network access;
- limited PDF JavaScript APIs;
- jitless or low-optimization execution in the PDF renderer;
- long synchronous work can freeze the viewer.

The runtime therefore uses plain typed arrays and incremental generation through `app.setInterval()`.

## Firefox performance note

Manual testing on Linux shows that Firefox's built-in PDF viewer currently produces tokens fastest. This is plausible because Chromium PDFium deliberately runs PDF JavaScript with V8 in jitless mode, while Firefox's built-in pdf.js scripting path uses the browser's sandboxed SpiderMonkey environment. The exact speedup depends on Firefox version, CPU, and scripting configuration. This observation applies to Firefox's built-in viewer; generic/web pdf.js deployments may use a different scripting sandbox and should be tested separately.

## Form/event workaround

PDFium's form behavior is unusual:

- clicking a pushbutton does not reliably commit the active text-field edit buffer;
- widget mouse/focus additional actions such as `/AA /U` and `/AA /Fo` are unreliable;
- keystroke actions can stall the renderer;
- validating the input field does run when focus leaves the input.

The demo uses this workaround:

1. the visible Send control is a read-only text widget styled like a button;
2. clicking it transfers focus away from the real input field;
3. PDFium commits the input and runs the input field's `/AA /V` validate action;
4. the validate action stores `event.value` and starts generation after a short timeout.

This is viewer-specific and should be treated as a PDFium compatibility hack, not portable PDF behavior.

## Embedded knowledge-base retrieval

The experimental knowledge-enabled build stores a second packed byte payload (`KB_PACKED`) next to the model payload. At the first user query the retriever decodes it as UTF-8 JSONL, builds a small in-memory entity/alias list, and scans it with normalized longest-match rules. For the current 3,943-card corpus this linear scan is fast enough in PDFium and avoids the additional size/complexity of a serialized inverted index.

Knowledge hits are answered directly from the embedded card. The language model is used only when retrieval misses or when the query is classified as how-to, arithmetic, code, translation, or multi-step reasoning. This is intentional: the 27M model is small enough that asking it to memorize or faithfully repeat encyclopedic facts would reintroduce hallucinations.

## Decode-speed readout

The `speed` widget is a borderless read-only text field placed next to the static `Output` label. The PDF glue measures wall-clock decode throughput from the end of prefill and updates the field at most about twice per second. The value is cumulative decode tokens per second rather than an instantaneous single-token measurement, so it stabilizes as generation proceeds.

## Initialization UX

The document-level script can take tens of seconds to parse because it contains the complete model. The initial status field says `Initializing model...`; the script replaces it with `JS ready` after parsing.

The first answer also includes payload decoding/model initialization time.

## Debugging tips

- Test small PDFs first when changing form behavior; iterating on a 28 MiB PDF is slow.
- Use Chromium remote debugging and screenshots to distinguish input-focus problems from model errors.
- Do not judge quality only by Python/PyTorch output. Quantization and runtime decoding choices can change generated text.
- Do not enable aggressive n-gram blocking by default. In this project it broke exact factual and code completions.
