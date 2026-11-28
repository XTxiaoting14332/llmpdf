#!/usr/bin/env python3
"""Convert a TGQ binary blob into JavaScript payload source.

Modes:
  utf16be: compact packed-char payload, emitted as UTF-16BE with BOM. This is
           intended for direct use as a PDF /JS text stream.
  base64 : conservative ASCII UTF-8 source, about 4/3 the binary size.
"""
import argparse
import base64
from pathlib import Path


def js_escape_code(code: int) -> str:
    # Escape characters that would terminate or corrupt a JS string literal.
    # Control characters are escaped for maximum viewer compatibility.
    if code < 32 or 0xD800 <= code <= 0xDFFF or code in (0x27, 0x5C, 0x2028, 0x2029):
        return "\\u%04x" % code
    return chr(code)


def utf16be_units(text: str) -> bytes:
    # Python's normal UTF-16 encoders reject lone surrogates; encode code units
    # manually because packed binary data can intentionally contain them.
    out = bytearray()
    for ch in text:
        out.extend(ord(ch).to_bytes(2, "big"))
    return bytes(out)


def make_utf16_payload(data: bytes) -> bytes:
    original_len = len(data)
    packed = bytearray(data)
    if len(packed) & 1:
        packed.append(0)
    chars = []
    for i in range(0, len(packed), 2):
        code = packed[i] | (packed[i + 1] << 8)
        chars.append(js_escape_code(code))
    source = "var TGQ_BYTE_LENGTH=%d;\nvar TGQ_PACKED='%s';\n" % (original_len, "".join(chars))
    return b"\xfe\xff" + utf16be_units(source)


def make_base64_payload(data: bytes) -> bytes:
    encoded = base64.b64encode(data).decode("ascii")
    lines = [encoded[i:i + 100] for i in range(0, len(encoded), 100)]
    source = "var TGQ_BYTE_LENGTH=%d;\nvar TGQ_B64=\n" % len(data)
    source += "\n".join('"%s"%s' % (line, "+" if i + 1 < len(lines) else ";") for i, line in enumerate(lines))
    source += "\n"
    return source.encode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--mode", choices=["utf16be", "base64"], default="utf16be")
    args = ap.parse_args()
    data = args.input.read_bytes()
    if args.mode == "utf16be":
        out = make_utf16_payload(data)
    else:
        out = make_base64_payload(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(out)
    ratio = len(out) / len(data)
    print(f"wrote {args.output}: input={len(data)} bytes output={len(out)} bytes ratio={ratio:.3f}")


if __name__ == "__main__":
    main()
