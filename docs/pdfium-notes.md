# PDFium integration notes

This project depends on behavior observed in Chromium's built-in PDF viewer. These notes record the important implementation details.

## JavaScript payload embedding

The model is embedded directly in the document-level JavaScript `/JS` stream rather than as a PDF attachment. This avoids attachment APIs that are incomplete or inconsistent across viewers.

The payload encoder maps every two payload bytes into one UTF-16 code unit and then encodes the whole script as UTF-16BE. Code units in the surrogate range `D800-DFFF` are escaped as `\uXXXX`; unescaped surrogates would make the text stream invalid Unicode.

Typical overhead is around 1.2x before PDF compression. The resulting `chat_v6.pdf` is 27.86 MiB for a 27.77 MiB TGQ payload because PDF stream compression recovers part of the encoding overhead.

## Viewer constraints

Chromium PDFium uses a restricted JavaScript environment:

- no WebAssembly;
- no filesystem or network access;
- limited PDF JavaScript APIs;
- jitless or low-optimization execution in the PDF renderer;
- long synchronous work can freeze the viewer.

The runtime therefore uses plain typed arrays and incremental generation through `app.setInterval()`.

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

## Initialization UX

The document-level script can take tens of seconds to parse because it contains the complete model. The initial status field says `Initializing model...`; the script replaces it with `JS ready` after parsing.

The first answer also includes payload decoding/model initialization time.

## Debugging tips

- Test small PDFs first when changing form behavior; iterating on a 28 MiB PDF is slow.
- Use Chromium remote debugging and screenshots to distinguish input-focus problems from model errors.
- Do not judge quality only by Python/PyTorch output. Quantization and runtime decoding choices can change generated text.
- Do not enable aggressive n-gram blocking by default. In this project it broke exact factual and code completions.
