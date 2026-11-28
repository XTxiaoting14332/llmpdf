# TGQ8 format

TGQ8 is the small self-contained model container used by this project. It contains quantized transformer weights plus a compact byte-level BPE tokenizer.

## Header

The file starts with a 64-byte little-endian header:

```text
offset  type      meaning
0       char[4]   ASCII magic "TGQ8"
4       u32       format version, currently 1
8       u32       vocabulary size
12      u32       d_model
16      u32       layer count
20      u32       query head count
24      u32       KV head count
28      u32       maximum sequence length
32      u32       MLP hidden dimension
36      u32       tensor record count
40      u32       tokenizer offset
44      u32       tokenizer byte size
48      u32       tied embedding flag
52..63  padding
```

## Tensor records

Tensor records start at offset 64. Each record is 4-byte aligned:

```text
u32       name byte length
u32       tensor type
u32       rows
u32       columns
u32       data byte length
char[]    ASCII tensor name
padding   to 4-byte alignment
bytes     tensor payload
padding   to 4-byte alignment
```

Tensor types:

```text
1 = Q8MAT
2 = F32VEC
```

## Q8MAT layout

Only matrices whose column count is a multiple of 32 are supported.

For each row:

```text
int8 quantized weights[columns]
fp16 scales[columns / 32]
```

Each group of 32 weights in a row shares one scale:

```text
scale = max(abs(group)) / 127
q[i]  = round(w[i] / scale)
```

At inference time the dot product for a group is multiplied by that group's scale. Scales are stored as half precision and expanded at load time.

## F32VEC layout

`F32VEC` stores contiguous little-endian float32 values. It is used for RMSNorm weights and other small vectors.

## Tokenizer blob

After the tensor records, the tokenizer blob starts at the header's tokenizer offset. It begins with ASCII magic `TOK1`, followed by:

```text
u32 vocab_count
u32 merge_count
for each vocab id:
    u16 token byte length
    utf8 token bytes
for each merge:
    u16 left id
    u16 right id
    u16 merged id
    u16 padding/reserved
```

Tokens are byte-level BPE tokens represented with the GPT-2-style byte-to-unicode alphabet. Special token ids used by the runtime are:

```text
0 PAD
1 BOS
2 EOS
3 UNK
4 USER
5 ASSISTANT
```

## Why a custom format

PDF JavaScript cannot memory-map files or use native inference libraries. A simple linear format keeps the pure-JS loader small and lets quantized tensor data alias directly into typed arrays where possible.
