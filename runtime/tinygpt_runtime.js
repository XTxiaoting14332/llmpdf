/*
 * TinyGPT TGQ8 pure-JS runtime.
 * No DOM, no network, no dependencies; suitable for embedding in restricted JS
 * environments such as PDF viewers. Written mostly in ES5 style on purpose.
 */
var TinyGPT = (function () {
  "use strict";

  var TYPE_Q8MAT = 1;
  var TYPE_F32VEC = 2;
  var PAD_ID = 0;
  var BOS_ID = 1;
  var EOS_ID = 2;
  var UNK_ID = 3;
  var USER_ID = 4;
  var ASSIST_ID = 5;
  var SEP = "\u0001";

  function align4(pos) {
    return (pos + 3) & ~3;
  }

  function ascii(bytes, start, len) {
    var out = "";
    for (var i = 0; i < len; i++) out += String.fromCharCode(bytes[start + i]);
    return out;
  }

  function utf8Encode(str) {
    var bytes = [];
    for (var i = 0; i < str.length; i++) {
      var code = str.charCodeAt(i);
      if (code >= 0xD800 && code <= 0xDBFF && i + 1 < str.length) {
        var next = str.charCodeAt(i + 1);
        if (next >= 0xDC00 && next <= 0xDFFF) {
          code = 0x10000 + ((code - 0xD800) << 10) + (next - 0xDC00);
          i++;
        }
      }
      if (code < 0x80) {
        bytes.push(code);
      } else if (code < 0x800) {
        bytes.push(0xC0 | (code >> 6), 0x80 | (code & 0x3F));
      } else if (code < 0x10000) {
        bytes.push(0xE0 | (code >> 12), 0x80 | ((code >> 6) & 0x3F), 0x80 | (code & 0x3F));
      } else {
        bytes.push(0xF0 | (code >> 18), 0x80 | ((code >> 12) & 0x3F), 0x80 | ((code >> 6) & 0x3F), 0x80 | (code & 0x3F));
      }
    }
    return bytes;
  }

  function utf8DecodeBytes(bytes, start, end) {
    var out = "";
    var i = start;
    while (i < end) {
      var c = bytes[i++];
      var code = 0;
      if (c < 0x80) {
        code = c;
      } else if ((c & 0xE0) === 0xC0 && i < end) {
        code = ((c & 0x1F) << 6) | (bytes[i++] & 0x3F);
      } else if ((c & 0xF0) === 0xE0 && i + 1 < end) {
        code = ((c & 0x0F) << 12) | ((bytes[i++] & 0x3F) << 6) | (bytes[i++] & 0x3F);
      } else if ((c & 0xF8) === 0xF0 && i + 2 < end) {
        code = ((c & 0x07) << 18) | ((bytes[i++] & 0x3F) << 12) | ((bytes[i++] & 0x3F) << 6) | (bytes[i++] & 0x3F);
      } else {
        code = 0xFFFD;
      }
      if (code < 0x10000) {
        out += String.fromCharCode(code);
      } else {
        code -= 0x10000;
        out += String.fromCharCode(0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF));
      }
    }
    return out;
  }

  var byteEncoder = null;
  var byteDecoder = null;

  function buildByteMaps() {
    if (byteEncoder) return;
    var bs = [];
    var i;
    for (i = 33; i <= 126; i++) bs.push(i);
    for (i = 161; i <= 172; i++) bs.push(i);
    for (i = 174; i <= 255; i++) bs.push(i);
    var cs = bs.slice();
    var n = 0;
    for (i = 0; i < 256; i++) {
      if (bs.indexOf(i) === -1) {
        bs.push(i);
        cs.push(256 + n);
        n++;
      }
    }
    byteEncoder = new Array(256);
    byteDecoder = new Array(65536);
    for (i = 0; i < bs.length; i++) {
      byteEncoder[bs[i]] = String.fromCharCode(cs[i]);
      byteDecoder[cs[i]] = bs[i];
    }
  }


  function tokenBytes(model, id) {
    if (!model.tokenByteCache) model.tokenByteCache = new Array(model.vocabSize);
    if (model.tokenByteCache[id]) return model.tokenByteCache[id];
    buildByteMaps();
    var token = model.vocab[id] || "";
    var out = [];
    for (var i = 0; i < token.length; i++) {
      var b = byteDecoder[token.charCodeAt(i)];
      if (b !== undefined) out.push(b);
    }
    model.tokenByteCache[id] = out;
    return out;
  }

  // Validate UTF-8 incrementally. tail contains the prefix of an incomplete
  // multi-byte character (at most 3 bytes). Returns the new tail, or null if
  // appending bytes would create malformed UTF-8.
  function utf8AppendState(tail, bytes) {
    var arr = (tail || []).concat(bytes);
    var i = 0;
    while (i < arr.length) {
      var c = arr[i];
      var need = 0;
      var min2 = 0x80, max2 = 0xBF;
      if (c < 0x80) {
        i++;
        continue;
      } else if (c >= 0xC2 && c <= 0xDF) {
        need = 1;
      } else if (c >= 0xE0 && c <= 0xEF) {
        need = 2;
        if (c === 0xE0) min2 = 0xA0;
        if (c === 0xED) max2 = 0x9F;
      } else if (c >= 0xF0 && c <= 0xF4) {
        need = 3;
        if (c === 0xF0) min2 = 0x90;
        if (c === 0xF4) max2 = 0x8F;
      } else {
        return null;
      }
      if (i + need >= arr.length) return arr.slice(i);
      var c2 = arr[i + 1];
      if (c2 < min2 || c2 > max2) return null;
      for (var j = 2; j <= need; j++) {
        var cb = arr[i + j];
        if (cb < 0x80 || cb > 0xBF) return null;
      }
      i += need + 1;
    }
    return [];
  }

  function utf8TokenAllowed(model, state, id) {
    if (id === EOS_ID) return !state.utf8Tail || state.utf8Tail.length === 0;
    if (id === PAD_ID || id === BOS_ID || id === UNK_ID || id === USER_ID || id === ASSIST_ID) return false;
    return utf8AppendState(state.utf8Tail || [], tokenBytes(model, id)) !== null;
  }

  function halfToFloat(bits) {
    var sign = (bits & 0x8000) ? -1 : 1;
    var exp = (bits >> 10) & 0x1F;
    var frac = bits & 0x03FF;
    if (exp === 0) {
      return sign * frac * Math.pow(2, -24);
    }
    if (exp === 31) {
      return frac ? NaN : sign * Infinity;
    }
    return sign * (1 + frac / 1024) * Math.pow(2, exp - 15);
  }

  function toUint8Array(input) {
    if (input instanceof Uint8Array) return input;
    if (input instanceof ArrayBuffer) return new Uint8Array(input);
    if (input && input.buffer instanceof ArrayBuffer) {
      return new Uint8Array(input.buffer, input.byteOffset || 0, input.byteLength);
    }
    throw new Error("expected ArrayBuffer or Uint8Array");
  }

  function parseTokenizer(bytes, dv, offset, size) {
    if (ascii(bytes, offset, 4) !== "TOK1") throw new Error("bad tokenizer magic");
    var pos = offset + 4;
    var end = offset + size;
    var vocabCount = dv.getUint32(pos, true); pos += 4;
    var mergeCount = dv.getUint32(pos, true); pos += 4;
    var vocab = new Array(vocabCount);
    var vocabMap = Object.create(null);
    for (var i = 0; i < vocabCount; i++) {
      var len = dv.getUint16(pos, true); pos += 2;
      var token = utf8DecodeBytes(bytes, pos, pos + len);
      pos += len;
      vocab[i] = token;
      vocabMap[token] = i;
    }
    var mergeMap = Object.create(null);
    for (var rank = 0; rank < mergeCount; rank++) {
      var left = dv.getUint16(pos, true);
      var right = dv.getUint16(pos + 2, true);
      var merged = dv.getUint16(pos + 4, true);
      pos += 8;
      var key = vocab[left] + SEP + vocab[right];
      mergeMap[key] = { rank: rank, token: vocab[merged], id: merged };
    }
    if (pos > end) throw new Error("tokenizer payload overrun");
    return { vocab: vocab, vocabMap: vocabMap, mergeMap: mergeMap };
  }

  function parseQ8Tensor(bytes, dv, dataPos, dataLen, rows, cols) {
    if (cols % 32 !== 0) throw new Error("Q8 tensor columns not multiple of 32");
    var nb = cols / 32;
    var stride = cols + nb * 2;
    if (dataLen !== rows * stride) throw new Error("Q8 tensor size mismatch");
    var data = new Int8Array(bytes.buffer, bytes.byteOffset + dataPos, dataLen);
    var scales = new Float32Array(rows * nb);
    for (var r = 0; r < rows; r++) {
      var scaleBase = dataPos + r * stride + cols;
      for (var b = 0; b < nb; b++) {
        scales[r * nb + b] = halfToFloat(dv.getUint16(scaleBase + b * 2, true));
      }
    }
    return { type: TYPE_Q8MAT, rows: rows, cols: cols, nb: nb, stride: stride, data: data, scales: scales };
  }

  function parseF32Vector(dv, dataPos, dataLen, count) {
    if (dataLen !== count * 4) throw new Error("fp32 vector size mismatch");
    var out = new Float32Array(count);
    for (var i = 0; i < count; i++) out[i] = dv.getFloat32(dataPos + i * 4, true);
    return { type: TYPE_F32VEC, rows: count, cols: 1, data: out };
  }

  function load(input) {
    buildByteMaps();
    var bytes = toUint8Array(input);
    if (ascii(bytes, 0, 4) !== "TGQ8") throw new Error("bad TGQ8 magic");
    var dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    var version = dv.getUint32(4, true);
    if (version !== 1) throw new Error("unsupported TGQ8 version " + version);
    var model = {
      vocabSize: dv.getUint32(8, true),
      dim: dv.getUint32(12, true),
      nLayers: dv.getUint32(16, true),
      nHeads: dv.getUint32(20, true),
      nKVHeads: dv.getUint32(24, true),
      maxSeqLen: dv.getUint32(28, true),
      hiddenDim: dv.getUint32(32, true),
      tensorCount: dv.getUint32(36, true),
      tokenizerOffset: dv.getUint32(40, true),
      tokenizerSize: dv.getUint32(44, true),
      tiedEmbedding: !!dv.getUint32(48, true),
      tensors: Object.create(null)
    };
    model.headDim = model.dim / model.nHeads;
    model.kvDim = model.nKVHeads * model.headDim;
    model.kvMul = model.nHeads / model.nKVHeads;

    var pos = 64;
    for (var ti = 0; ti < model.tensorCount; ti++) {
      pos = align4(pos);
      var nameLen = dv.getUint32(pos, true);
      var type = dv.getUint32(pos + 4, true);
      var rows = dv.getUint32(pos + 8, true);
      var cols = dv.getUint32(pos + 12, true);
      var dataLen = dv.getUint32(pos + 16, true);
      pos += 20;
      var name = ascii(bytes, pos, nameLen);
      pos += nameLen;
      pos = align4(pos);
      if (type === TYPE_Q8MAT) {
        model.tensors[name] = parseQ8Tensor(bytes, dv, pos, dataLen, rows, cols);
      } else if (type === TYPE_F32VEC) {
        model.tensors[name] = parseF32Vector(dv, pos, dataLen, rows);
      } else {
        throw new Error("unknown tensor type " + type);
      }
      pos += dataLen;
      pos = align4(pos);
    }

    var tok = parseTokenizer(bytes, dv, model.tokenizerOffset, model.tokenizerSize);
    model.vocab = tok.vocab;
    model.vocabMap = tok.vocabMap;
    model.mergeMap = tok.mergeMap;

    model.layers = [];
    for (var l = 0; l < model.nLayers; l++) {
      var p = "blocks." + l + ".";
      model.layers.push({
        norm1: model.tensors[p + "norm1.weight"].data,
        wq: model.tensors[p + "attn.q_proj.weight"],
        wk: model.tensors[p + "attn.k_proj.weight"],
        wv: model.tensors[p + "attn.v_proj.weight"],
        wo: model.tensors[p + "attn.o_proj.weight"],
        norm2: model.tensors[p + "norm2.weight"].data,
        w1: model.tensors[p + "mlp.w1.weight"],
        w3: model.tensors[p + "mlp.w3.weight"],
        w2: model.tensors[p + "mlp.w2.weight"]
      });
    }
    model.embedding = model.tensors["tok_emb.weight"];
    model.lmHead = model.tiedEmbedding ? model.embedding : model.tensors["lm_head.weight"];
    model.normF = model.tensors["norm_f.weight"].data;

    var half = model.headDim / 2;
    model.ropeCos = new Float32Array(model.maxSeqLen * half);
    model.ropeSin = new Float32Array(model.maxSeqLen * half);
    for (var posn = 0; posn < model.maxSeqLen; posn++) {
      for (var ri = 0; ri < half; ri++) {
        var freq = posn / Math.pow(10000, (2 * ri) / model.headDim);
        model.ropeCos[posn * half + ri] = Math.cos(freq);
        model.ropeSin[posn * half + ri] = Math.sin(freq);
      }
    }
    return model;
  }

  function createState(model) {
    return {
      x: new Float32Array(model.dim),
      xb: new Float32Array(model.dim),
      xb2: new Float32Array(model.dim),
      hb: new Float32Array(model.hiddenDim),
      hb2: new Float32Array(model.hiddenDim),
      q: new Float32Array(model.dim),
      k: new Float32Array(model.kvDim),
      v: new Float32Array(model.kvDim),
      att: new Float32Array(model.nHeads * model.maxSeqLen),
      logits: new Float32Array(model.vocabSize),
      sampleArr: new Float32Array(model.vocabSize),
      keyCache: new Float32Array(model.nLayers * model.maxSeqLen * model.kvDim),
      valueCache: new Float32Array(model.nLayers * model.maxSeqLen * model.kvDim),
      pos: 0,
      rngState: 1
    };
  }

  function copySmall(dst, dstOff, src, n) {
    for (var i = 0; i < n; i++) dst[dstOff + i] = src[i];
  }

  function zeroRange(arr, start, n) {
    for (var i = 0; i < n; i++) arr[start + i] = 0;
  }

  function dequantRowInto(out, mat, row) {
    var cols = mat.cols;
    var nb = mat.nb;
    var stride = mat.stride;
    var q = mat.data;
    var rowBase = row * stride;
    var scaleRow = row * nb;
    for (var b = 0; b < nb; b++) {
      var scale = mat.scales[scaleRow + b];
      var qb = rowBase + b * 32;
      var ob = b * 32;
      for (var j = 0; j < 32; j++) out[ob + j] = q[qb + j] * scale;
    }
  }

  function matmulQ8(out, x, mat) {
    var rows = mat.rows;
    var cols = mat.cols;
    var nb = mat.nb;
    var stride = mat.stride;
    var q = mat.data;
    var scales = mat.scales;
    for (var r = 0; r < rows; r++) {
      var acc = 0;
      var rowBase = r * stride;
      var scaleRow = r * nb;
      for (var b = 0; b < nb; b++) {
        var sum = 0;
        var qb = rowBase + b * 32;
        var xb = b * 32;
        sum = q[qb + 0] * x[xb + 0] +
                 q[qb + 1] * x[xb + 1] +
                 q[qb + 2] * x[xb + 2] +
                 q[qb + 3] * x[xb + 3] +
                 q[qb + 4] * x[xb + 4] +
                 q[qb + 5] * x[xb + 5] +
                 q[qb + 6] * x[xb + 6] +
                 q[qb + 7] * x[xb + 7] +
                 q[qb + 8] * x[xb + 8] +
                 q[qb + 9] * x[xb + 9] +
                 q[qb + 10] * x[xb + 10] +
                 q[qb + 11] * x[xb + 11] +
                 q[qb + 12] * x[xb + 12] +
                 q[qb + 13] * x[xb + 13] +
                 q[qb + 14] * x[xb + 14] +
                 q[qb + 15] * x[xb + 15] +
                 q[qb + 16] * x[xb + 16] +
                 q[qb + 17] * x[xb + 17] +
                 q[qb + 18] * x[xb + 18] +
                 q[qb + 19] * x[xb + 19] +
                 q[qb + 20] * x[xb + 20] +
                 q[qb + 21] * x[xb + 21] +
                 q[qb + 22] * x[xb + 22] +
                 q[qb + 23] * x[xb + 23] +
                 q[qb + 24] * x[xb + 24] +
                 q[qb + 25] * x[xb + 25] +
                 q[qb + 26] * x[xb + 26] +
                 q[qb + 27] * x[xb + 27] +
                 q[qb + 28] * x[xb + 28] +
                 q[qb + 29] * x[xb + 29] +
                 q[qb + 30] * x[xb + 30] +
                 q[qb + 31] * x[xb + 31];
              acc += sum * scales[scaleRow + b];
      }
      out[r] = acc;
    }
  }

  function rmsnorm(out, x, weight, n) {
    var ss = 0;
    for (var i = 0; i < n; i++) ss += x[i] * x[i];
    var inv = 1 / Math.sqrt(ss / n + 1e-6);
    for (i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
  }

  function softmaxRange(arr, start, len) {
    var max = arr[start];
    for (var i = 1; i < len; i++) if (arr[start + i] > max) max = arr[start + i];
    var sum = 0;
    for (i = 0; i < len; i++) {
      var v = Math.exp(arr[start + i] - max);
      arr[start + i] = v;
      sum += v;
    }
    for (i = 0; i < len; i++) arr[start + i] /= sum;
  }

  function applyRope(vec, nHeads, headDim, pos, model) {
    var half = headDim / 2;
    var ropeBase = pos * half;
    for (var h = 0; h < nHeads; h++) {
      var base = h * headDim;
      for (var i = 0; i < half; i++) {
        var a = vec[base + i];
        var b = vec[base + i + half];
        var c = model.ropeCos[ropeBase + i];
        var s = model.ropeSin[ropeBase + i];
        vec[base + i] = a * c - b * s;
        vec[base + i + half] = a * s + b * c;
      }
    }
  }

  function forward(model, state, token, pos) {
    if (pos >= model.maxSeqLen) throw new Error("context length exceeded");
    var dim = model.dim;
    var hiddenDim = model.hiddenDim;
    var headDim = model.headDim;
    var half = headDim / 2;
    var kvDim = model.kvDim;
    var kvMul = model.kvMul;
    var invSqrtHead = 1 / Math.sqrt(headDim);

    dequantRowInto(state.x, model.embedding, token);

    for (var l = 0; l < model.nLayers; l++) {
      var layer = model.layers[l];
      rmsnorm(state.xb, state.x, layer.norm1, dim);
      matmulQ8(state.q, state.xb, layer.wq);
      matmulQ8(state.k, state.xb, layer.wk);
      matmulQ8(state.v, state.xb, layer.wv);
      applyRope(state.q, model.nHeads, headDim, pos, model);
      applyRope(state.k, model.nKVHeads, headDim, pos, model);

      var cacheLayer = l * model.maxSeqLen * kvDim + pos * kvDim;
      copySmall(state.keyCache, cacheLayer, state.k, kvDim);
      copySmall(state.valueCache, cacheLayer, state.v, kvDim);

      zeroRange(state.xb, 0, dim);
      for (var h = 0; h < model.nHeads; h++) {
        var qBase = h * headDim;
        var attBase = h * model.maxSeqLen;
        var kvHead = Math.floor(h / kvMul);
        for (var t = 0; t <= pos; t++) {
          var kBase = l * model.maxSeqLen * kvDim + t * kvDim + kvHead * headDim;
          var score = 0;
          for (var i = 0; i < headDim; i++) {
            score += state.q[qBase + i] * state.keyCache[kBase + i];
          }
          state.att[attBase + t] = score * invSqrtHead;
        }
        softmaxRange(state.att, attBase, pos + 1);
        for (t = 0; t <= pos; t++) {
          var a = state.att[attBase + t];
          var vBase = l * model.maxSeqLen * kvDim + t * kvDim + kvHead * headDim;
          for (i = 0; i < headDim; i++) {
            state.xb[qBase + i] += a * state.valueCache[vBase + i];
          }
        }
      }

      matmulQ8(state.xb2, state.xb, layer.wo);
      for (var ri = 0; ri < dim; ri++) state.x[ri] += state.xb2[ri];

      rmsnorm(state.xb, state.x, layer.norm2, dim);
      matmulQ8(state.hb, state.xb, layer.w1);
      matmulQ8(state.hb2, state.xb, layer.w3);
      for (var hi = 0; hi < hiddenDim; hi++) {
        var val = state.hb[hi];
        val = val / (1 + Math.exp(-val));
        state.hb[hi] = val * state.hb2[hi];
      }
      matmulQ8(state.xb, state.hb, layer.w2);
      for (ri = 0; ri < dim; ri++) state.x[ri] += state.xb[ri];
    }

    rmsnorm(state.x, state.x, model.normF, dim);
    matmulQ8(state.logits, state.x, model.lmHead);
    return state.logits;
  }

  function isWhitespaceCode(code) {
    return code === 32 || code === 9 || code === 10 || code === 11 || code === 12 || code === 13;
  }

  function isDigitCode(code) {
    return (code >= 48 && code <= 57) || (code >= 0xFF10 && code <= 0xFF19);
  }

  function isLetterCode(code) {
    if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) return true;
    if (code >= 0x00C0 && code <= 0x02AF) return true;
    if (code >= 0x0370 && code <= 0x052F) return true;
    if (code >= 0x3040 && code <= 0x30FF) return true;
    if (code >= 0x3400 && code <= 0x9FFF) return true;
    if (code >= 0xAC00 && code <= 0xD7AF) return true;
    if (code >= 0xF900 && code <= 0xFAFF) return true;
    return false;
  }

  function charType(code) {
    if (isWhitespaceCode(code)) return 0;
    if (isDigitCode(code)) return 1;
    if (isLetterCode(code)) return 2;
    return 3;
  }

  function splitPretokens(text) {
    var pieces = [];
    var i = 0;
    while (i < text.length) {
      var code = text.charCodeAt(i);
      var typ = charType(code);
      if (typ === 0) {
        var wsStart = i;
        while (i < text.length && charType(text.charCodeAt(i)) === 0) i++;
        if (i < text.length && text.charCodeAt(i - 1) === 32) {
          if (i - wsStart > 1) pieces.push(text.slice(wsStart, i - 1));
          var prefixStart = i - 1;
          var nextType = charType(text.charCodeAt(i));
          i++;
          while (i < text.length && charType(text.charCodeAt(i)) === nextType) i++;
          pieces.push(text.slice(prefixStart, i));
        } else {
          pieces.push(text.slice(wsStart, i));
        }
      } else {
        var start = i;
        i++;
        while (i < text.length && charType(text.charCodeAt(i)) === typ) i++;
        pieces.push(text.slice(start, i));
      }
    }
    return pieces;
  }

  function bpeEncodePiece(model, piece) {
    var bytes = utf8Encode(piece);
    var tokens = [];
    for (var i = 0; i < bytes.length; i++) tokens.push(byteEncoder[bytes[i]]);
    while (tokens.length > 1) {
      var bestRank = Infinity;
      var bestIndex = -1;
      var bestToken = null;
      for (i = 0; i < tokens.length - 1; i++) {
        var rec = model.mergeMap[tokens[i] + SEP + tokens[i + 1]];
        if (rec && rec.rank < bestRank) {
          bestRank = rec.rank;
          bestIndex = i;
          bestToken = rec.token;
        }
      }
      if (bestIndex < 0) break;
      tokens.splice(bestIndex, 2, bestToken);
    }
    var ids = [];
    for (i = 0; i < tokens.length; i++) {
      var id = model.vocabMap[tokens[i]];
      ids.push(id === undefined ? UNK_ID : id);
    }
    return ids;
  }

  function encodeText(model, text) {
    var pieces = splitPretokens(text);
    var ids = [];
    for (var i = 0; i < pieces.length; i++) {
      var part = bpeEncodePiece(model, pieces[i]);
      for (var j = 0; j < part.length; j++) ids.push(part[j]);
    }
    return ids;
  }

  function decodeIds(model, ids) {
    var byteChars = "";
    for (var i = 0; i < ids.length; i++) {
      var id = ids[i];
      if (id === PAD_ID || id === BOS_ID || id === EOS_ID || id === UNK_ID || id === USER_ID || id === ASSIST_ID) continue;
      var token = model.vocab[id];
      if (token !== undefined) byteChars += token;
    }
    var bytes = [];
    for (i = 0; i < byteChars.length; i++) {
      var b = byteDecoder[byteChars.charCodeAt(i)];
      if (b !== undefined) bytes.push(b);
    }
    return utf8DecodeBytes(bytes, 0, bytes.length);
  }

  function buildPrompt(model, history) {
    var ids = [BOS_ID];
    for (var i = 0; i < history.length; i++) {
      ids.push(history[i].role === "user" ? USER_ID : ASSIST_ID);
      var part = encodeText(model, history[i].text);
      for (var j = 0; j < part.length; j++) ids.push(part[j]);
    }
    ids.push(ASSIST_ID);
    return ids;
  }

  function rand01(state) {
    state.rngState = (state.rngState * 1664525 + 1013904223) % 4294967296;
    return state.rngState / 4294967296;
  }


  function createsRepeatedNgram(ids, nextId, n) {
    if (!n || n <= 1 || !ids || ids.length < n - 1) return false;
    var gram = [];
    for (var i = ids.length - (n - 1); i < ids.length; i++) gram.push(ids[i]);
    gram.push(nextId);
    for (var pos = 0; pos + n <= ids.length; pos++) {
      var same = true;
      for (var j = 0; j < n; j++) {
        if (ids[pos + j] !== gram[j]) {
          same = false;
          break;
        }
      }
      if (same) return true;
    }
    return false;
  }

  function sampleLogits(model, state, logits, options, recentIds, generatedIds) {
    var vocab = model.vocabSize;
    var temperature = options.temperature;
    var repetitionPenalty = options.repetitionPenalty || 1.0;
    var i;
    if (!temperature || temperature <= 0.01) {
      var best = 0;
      var bestScore = -Infinity;
      var greedySeen = null;
      if (repetitionPenalty !== 1.0 && recentIds) {
        greedySeen = Object.create(null);
        var greedyStart = Math.max(0, recentIds.length - (options.repetitionWindow || 48));
        for (i = greedyStart; i < recentIds.length; i++) greedySeen[recentIds[i]] = 1;
      }
      for (i = 1; i < vocab; i++) {
        if (options.utf8Safe !== false && !utf8TokenAllowed(model, state, i)) continue;
        if (options.noRepeatNgram && createsRepeatedNgram(generatedIds, i, options.noRepeatNgram)) continue;
        var score = logits[i];
        if (i === EOS_ID && options.eosBias) score += options.eosBias;
        if (greedySeen && greedySeen[i]) {
          score = score > 0 ? score / repetitionPenalty : score * repetitionPenalty;
        }
        if (score > bestScore) {
          bestScore = score;
          best = i;
        }
      }
      return best;
    }

    var arr = state.sampleArr;
    for (i = 0; i < vocab; i++) arr[i] = logits[i] / temperature;
    if (options.eosBias) arr[EOS_ID] += options.eosBias;
    if (options.utf8Safe !== false) {
      for (i = 0; i < vocab; i++) {
        if (!utf8TokenAllowed(model, state, i) ||
            (options.noRepeatNgram && createsRepeatedNgram(generatedIds, i, options.noRepeatNgram))) arr[i] = -Infinity;
      }
    }
    if (repetitionPenalty !== 1.0 && recentIds) {
      var seen = Object.create(null);
      var start = Math.max(0, recentIds.length - (options.repetitionWindow || 48));
      for (i = start; i < recentIds.length; i++) {
        var id = recentIds[i];
        if (!seen[id]) {
          seen[id] = 1;
          arr[id] = arr[id] > 0 ? arr[id] / repetitionPenalty : arr[id] * repetitionPenalty;
        }
      }
    }

    var k = options.topK || 40;
    if (k <= 0 || k > vocab) k = vocab;
    var chosen = [];
    for (i = 0; i < vocab; i++) {
      var val = arr[i];
      if (chosen.length < k) {
        chosen.push({ id: i, value: val });
        if (chosen.length === k) chosen.sort(function (a, b) { return b.value - a.value; });
      } else if (val > chosen[k - 1].value) {
        chosen[k - 1] = { id: i, value: val };
        chosen.sort(function (a, b) { return b.value - a.value; });
      }
    }
    if (chosen.length < k) chosen.sort(function (a, b) { return b.value - a.value; });

    var maxVal = chosen.length ? chosen[0].value : 0;
    var sum = 0;
    for (i = 0; i < chosen.length; i++) {
      chosen[i].weight = Math.exp(chosen[i].value - maxVal);
      sum += chosen[i].weight;
    }
    var topP = options.topP || 0;
    if (topP > 0 && topP < 1) {
      var cumulative = 0;
      var cutoff = chosen.length;
      for (i = 0; i < chosen.length; i++) {
        cumulative += chosen[i].weight / sum;
        if (cumulative >= topP) {
          cutoff = i + 1;
          break;
        }
      }
      chosen.length = cutoff;
      sum = 0;
      for (i = 0; i < chosen.length; i++) sum += chosen[i].weight;
    }

    var r = rand01(state) * sum;
    for (i = 0; i < chosen.length; i++) {
      r -= chosen[i].weight;
      if (r <= 0) return chosen[i].id;
    }
    return chosen.length ? chosen[chosen.length - 1].id : UNK_ID;
  }

  function repeatedTailCut(text) {
    var len = text.length;
    for (var period = 4; period <= 24; period++) {
      if (len < period * 3) continue;
      var a = text.slice(len - period * 3, len - period * 2);
      var b = text.slice(len - period * 2, len - period);
      var c = text.slice(len - period);
      if (a === b && b === c) return len - period * 2;
    }
    return -1;
  }

  function Chat(model, options) {
    this.model = model;
    this.options = {
      maxNew: options && options.maxNew || 120,
      temperature: options && options.temperature !== undefined ? options.temperature : 0,
      topK: options && options.topK || 40,
      topP: options && options.topP || 0.9,
      repetitionPenalty: options && options.repetitionPenalty || 1.05,
      repetitionWindow: options && options.repetitionWindow || 48,
      noRepeatNgram: options && options.noRepeatNgram !== undefined ? options.noRepeatNgram : 0,
      seed: options && options.seed || 1,
      eosBias: options && options.eosBias || 0
    };
    this.history = [];
    this.state = null;
    this.inputIds = null;
    this.outputIds = null;
    this.done = true;
    this.answer = "";
  }

  Chat.prototype.reset = function () {
    this.history = [];
    this.done = true;
    this.answer = "";
  };

  Chat.prototype.ask = function (text) {
    this.history.push({ role: "user", text: text });
    var ids = buildPrompt(this.model, this.history);
    var maxInput = this.model.maxSeqLen - 1;
    if (ids.length > maxInput) {
      ids = [BOS_ID].concat(ids.slice(ids.length - (maxInput - 1)));
    }
    this.inputIds = ids;
    this.outputIds = [];
    this.state = createState(this.model);
    this.state.rngState = this.options.seed || 1;
    this.feedIndex = 0;
    this.pending = -1;
    this.answer = "";
    this._decodedChars = 0;
    this.done = false;
    this._finished = false;
    this._loopStop = false;
    this.state.utf8Tail = [];
  };

  Chat.prototype._finish = function () {
    if (!this._finished) {
      this._finished = true;
      this.done = true;
      if (this.answer) this.history.push({ role: "assistant", text: this.answer });
    }
    return { phase: "done", text: "", answer: this.answer, done: true };
  };

  Chat.prototype.step = function () {
    if (this.done) return { phase: "done", text: "", answer: this.answer, done: true };
    var model = this.model;
    var state = this.state;

    if (this.feedIndex < this.inputIds.length) {
      var promptToken = this.inputIds[this.feedIndex++];
      var promptLogits = forward(model, state, promptToken, state.pos);
      state.pos++;
      if (this.feedIndex === this.inputIds.length) {
        var recentPrompt = this.inputIds.slice(Math.max(0, this.inputIds.length - (this.options.repetitionWindow || 48)));
        this.pending = sampleLogits(model, state, promptLogits, this.options, recentPrompt, this.outputIds);
      }
      return { phase: "prefill", text: "", answer: this.answer, done: false, position: this.feedIndex, total: this.inputIds.length };
    }

    if (this._loopStop || this.pending === EOS_ID || this.outputIds.length >= this.options.maxNew || state.pos >= model.maxSeqLen) {
      return this._finish();
    }

    var token = this.pending;
    if (token !== PAD_ID && token !== BOS_ID && token !== UNK_ID && token !== USER_ID && token !== ASSIST_ID) {
      this.outputIds.push(token);
      state.utf8Tail = utf8AppendState(state.utf8Tail || [], tokenBytes(model, token)) || [];
    }
    var newAnswer = decodeIds(model, this.outputIds);
    var loopCut = repeatedTailCut(newAnswer);
    if (loopCut >= 0) {
      newAnswer = newAnswer.slice(0, loopCut);
      this._loopStop = true;
    }
    var piece = "";
    if (!state.utf8Tail || state.utf8Tail.length === 0) {
      piece = newAnswer.substring(this._decodedChars);
      this._decodedChars = newAnswer.length;
    }
    this.answer = newAnswer;

    if (state.pos >= model.maxSeqLen) return this._finish();
    var logits = forward(model, state, token, state.pos);
    state.pos++;
    var recent = this.inputIds.concat(this.outputIds);
    this.pending = sampleLogits(model, state, logits, this.options, recent, this.outputIds);
    return { phase: "decode", text: piece, token: token, answer: this.answer, done: false, generated: this.outputIds.length };
  };

  function createChat(model, options) {
    return new Chat(model, options);
  }

  function generate(model, prompt, options) {
    var chat = createChat(model, options);
    chat.ask(prompt);
    var guard = 0;
    while (!chat.done && guard++ < 10000) chat.step();
    return chat.answer;
  }

  var api = {
    load: load,
    createState: createState,
    forward: forward,
    createChat: createChat,
    generate: generate,
    encodeText: encodeText,
    decodeIds: decodeIds,
    splitPretokens: splitPretokens,
    utf8Encode: utf8Encode,
    utf8DecodeBytes: utf8DecodeBytes,
    constants: {
      PAD_ID: PAD_ID,
      BOS_ID: BOS_ID,
      EOS_ID: EOS_ID,
      UNK_ID: UNK_ID,
      USER_ID: USER_ID,
      ASSIST_ID: ASSIST_ID
    }
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  return api;
})();
