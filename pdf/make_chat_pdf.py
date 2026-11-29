#!/usr/bin/env python3
"""Build a minimal interactive chat.pdf around the bundled UTF-16BE JS stream."""
import argparse
import zlib
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    DecodedStreamObject,
    DictionaryObject,
    EncodedStreamObject,
    FloatObject,
    NameObject,
    NumberObject,
    TextStringObject,
)


def name(value):
    return NameObject(value)


def text(value):
    return TextStringObject(value)


def rect(values):
    return ArrayObject([FloatObject(x) for x in values])


def js_action(script):
    action = DictionaryObject()
    action[name("/S")] = name("/JavaScript")
    action[name("/JS")] = text(script)
    return action


def make_text_field(page_ref, field_name, rectangle, value="", flags=0):
    d = DictionaryObject()
    d[name("/Type")] = name("/Annot")
    d[name("/Subtype")] = name("/Widget")
    d[name("/FT")] = name("/Tx")
    d[name("/T")] = text(field_name)
    d[name("/Rect")] = rect(rectangle)
    if value:
        d[name("/V")] = text(value)
        d[name("/DV")] = text(value)
    d[name("/F")] = NumberObject(4)  # print annotation
    d[name("/Ff")] = NumberObject(flags)
    d[name("/DA")] = text("/F1 10 Tf 0 g")
    mk = DictionaryObject()
    mk[name("/BC")] = ArrayObject([FloatObject(0.45), FloatObject(0.45), FloatObject(0.45)])
    mk[name("/BG")] = ArrayObject([FloatObject(1), FloatObject(1), FloatObject(1)])
    d[name("/MK")] = mk
    bs = DictionaryObject()
    bs[name("/S")] = name("/S")
    bs[name("/W")] = NumberObject(1)
    d[name("/BS")] = bs
    d[name("/P")] = page_ref
    return d


def make_inline_display_field(page_ref, field_name, rectangle, value=""):
    # Borderless read-only text widget used as live inline text next to static
    # page labels. The border/background are intentionally omitted so it does
    # not look like an input box.
    d = make_text_field(page_ref, field_name, rectangle, value, 1)
    d.pop(name("/MK"), None)
    d.pop(name("/BS"), None)
    d[name("/DA")] = text("/F1 9 Tf 0 g")
    return d


def make_button(page_ref, field_name, rectangle, caption, script):
    d = DictionaryObject()
    d[name("/Type")] = name("/Annot")
    d[name("/Subtype")] = name("/Widget")
    d[name("/FT")] = name("/Btn")
    d[name("/T")] = text(field_name)
    d[name("/Rect")] = rect(rectangle)
    d[name("/F")] = NumberObject(4)
    d[name("/Ff")] = NumberObject(65536)  # pushbutton
    d[name("/DA")] = text("/F1 10 Tf 0 g")
    d[name("/P")] = page_ref
    d[name("/A")] = js_action(script)
    mk = DictionaryObject()
    mk[name("/CA")] = text(caption)
    d[name("/MK")] = mk
    return d


def make_text_button(page_ref, field_name, rectangle, caption, script):
    # In PDFium, pushbuttons do not reliably take focus away from a text field.
    # A read-only text widget does take focus, causing the input edit buffer to
    # commit and its validate action to run. Visually it still acts as a button.
    d = make_text_field(page_ref, field_name, rectangle, caption, 1)
    d[name("/Q")] = NumberObject(1)  # centered
    d[name("/A")] = js_action(script)
    mk = DictionaryObject()
    mk[name("/BC")] = ArrayObject([FloatObject(0.15), FloatObject(0.15), FloatObject(0.15)])
    mk[name("/BG")] = ArrayObject([FloatObject(0.93), FloatObject(0.93), FloatObject(0.93)])
    d[name("/MK")] = mk
    bs = DictionaryObject()
    bs[name("/S")] = name("/S")
    bs[name("/W")] = NumberObject(1)
    d[name("/BS")] = bs
    return d


def build(js_stream_path: Path, output_path: Path):
    bundle = js_stream_path.read_bytes()
    stream_encoded_js = bundle.startswith(b"\xfe\xff")

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    page_ref = page.indirect_reference

    # Basic labels. Field contents themselves can still be Unicode; these labels
    # deliberately stay ASCII because the base 14 PDF fonts do not cover CJK.
    content = b"""BT
/F1 18 Tf
40 756 Td
(TinyGPT PDF Chat) Tj
/F1 9 Tf
0 -18 Td
(Q8 Chinese dialogue model, running in embedded PDF JavaScript) Tj
0 -24 Td
(Output) Tj
0 -550 Td
(Input) Tj
ET
"""
    content_stream = DecodedStreamObject()
    content_stream.set_data(content)
    content_ref = writer._add_object(content_stream)
    page[name("/Contents")] = content_ref

    font = DictionaryObject()
    font[name("/Type")] = name("/Font")
    font[name("/Subtype")] = name("/Type1")
    font[name("/BaseFont")] = name("/Helvetica")
    font_ref = writer._add_object(font)
    fonts = DictionaryObject()
    fonts[name("/F1")] = font_ref
    resources = DictionaryObject()
    resources[name("/Font")] = fonts
    page[name("/Resources")] = resources

    annotations = []
    fields = []

    # Read-only multiline transcript.
    output = make_text_field(page_ref, "output", [40, 180, 572, 700], "", 4096 | 1)
    # Inline decode-speed readout next to the static Output label.
    speed = make_inline_display_field(page_ref, "speed", [72, 704, 240, 724], "| -- tok/s")
    # Multiline user input.
    input_field = make_text_field(page_ref, "input", [40, 112, 572, 158], "", 4096)
    input_aa = DictionaryObject()
    input_aa[name("/V")] = js_action("pdfInputValidated(event.value);")
    input_field[name("/AA")] = input_aa
    # Read-only status line.
    status = make_text_field(page_ref, "status", [40, 78, 572, 102], "Initializing model...", 1)
    send = make_text_button(page_ref, "send", [40, 34, 150, 66], "Send", "")
    send.pop(name("/A"), None)
    reset = make_button(page_ref, "reset", [165, 34, 275, 66], "Clear", "pdfResetChat();")
    attribution = make_inline_display_field(
        page_ref,
        "kb_attribution",
        [292, 42, 572, 64],
        "KB source: Chinese Wikipedia (CC BY-SA 4.0)"
    )

    for obj in [output, speed, input_field, status, send, reset, attribution]:
        ref = writer._add_object(obj)
        annotations.append(ref)
        fields.append(ref)

    page[name("/Annots")] = ArrayObject(annotations)

    acro = DictionaryObject()
    acro[name("/Fields")] = ArrayObject(fields)
    acro[name("/NeedAppearances")] = BooleanObject(True)
    # Give form fields a default font resource. This helps some viewers render
    # ASCII; CJK rendering is viewer/font-fallback dependent either way.
    dr = DictionaryObject()
    dr[name("/Font")] = fonts
    acro[name("/DR")] = dr
    writer._root_object[name("/AcroForm")] = acro

    # Document-level JavaScript name tree. The JS entry is a compressed text
    # stream whose decoded bytes are UTF-16BE with BOM, as required for Unicode
    # JavaScript streams in PDF.
    js_action_obj = DictionaryObject()
    js_action_obj[name("/Type")] = name("/Action")
    js_action_obj[name("/S")] = name("/JavaScript")
    if stream_encoded_js:
        js_stream = EncodedStreamObject()
        js_stream[name("/Filter")] = name("/FlateDecode")
        js_stream.set_data = lambda data: setattr(js_stream, "_data", zlib.compress(data, 9))
        js_stream.set_data(bundle)
        js_action_obj[name("/JS")] = writer._add_object(js_stream)
    else:
        js_action_obj[name("/JS")] = text(bundle.decode("utf-8"))
    js_action_ref = writer._add_object(js_action_obj)

    js_tree = DictionaryObject()
    js_tree[name("/Names")] = ArrayObject([text("tinygpt_runtime"), js_action_ref])
    js_tree_ref = writer._add_object(js_tree)
    names_dict = DictionaryObject()
    names_dict[name("/JavaScript")] = js_tree_ref
    writer._root_object[name("/Names")] = names_dict

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        writer.write(f)
    print(f"wrote {output_path}: {output_path.stat().st_size / 1024 / 1024:.2f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("js_stream", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    build(args.js_stream, args.output)


if __name__ == "__main__":
    main()
