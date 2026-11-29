#!/usr/bin/env python3
"""Concatenate payload + decoder + runtime + PDF glue into one UTF-16BE JS stream."""
import argparse
from pathlib import Path


def utf16be_text(text: str) -> bytes:
    return text.encode("utf-16-be")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("payload", type=Path, help="UTF-16BE payload produced by make_payload_js.py")
    ap.add_argument("output", type=Path)
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument("--runtime", type=Path, default=repo_root / "runtime" / "tinygpt_runtime.js")
    ap.add_argument("--decoder", type=Path, default=repo_root / "runtime" / "tgq_payload_decoder.js")
    ap.add_argument("--kb-runtime", type=Path, default=repo_root / "runtime" / "kb_runtime.js")
    ap.add_argument("--glue", type=Path, default=repo_root / "runtime" / "pdf_chat_glue.js")
    args = ap.parse_args()

    payload = args.payload.read_bytes()
    if not payload.startswith(b"\xfe\xff"):
        raise SystemExit("payload must be UTF-16BE with BOM (make_payload_js.py --mode utf16be)")

    out = bytearray(b"\xfe\xff")
    out.extend(payload[2:])
    for path in [args.decoder, args.runtime, args.kb_runtime, args.glue]:
        text = path.read_text(encoding="utf-8")
        out.extend(utf16be_text("\n// ---- " + path.name + " ----\n"))
        out.extend(utf16be_text(text))
        out.extend(utf16be_text("\n"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(bytes(out))
    print(f"wrote {args.output}: {len(out) / 1024 / 1024:.2f} MiB UTF-16BE JS stream")


if __name__ == "__main__":
    main()
