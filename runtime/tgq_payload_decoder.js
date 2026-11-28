/* Helpers for decoding TGQ payload strings in restricted PDF JS environments. */
var TGQPayload = (function () {
  "use strict";

  function decodePackedString(str, byteLength) {
    var out = new Uint8Array(byteLength);
    for (var i = 0; i < byteLength; i += 2) {
      var code = str.charCodeAt(i / 2);
      out[i] = code & 255;
      if (i + 1 < byteLength) out[i + 1] = (code >> 8) & 255;
    }
    return out;
  }

  function decodeBase64(str) {
    var table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    var bytes = [];
    var buffer = 0;
    var bits = 0;
    for (var i = 0; i < str.length; i++) {
      var ch = str.charAt(i);
      if (ch === "=") break;
      var val = table.indexOf(ch);
      if (val < 0) continue;
      buffer = (buffer << 6) | val;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        bytes.push((buffer >> bits) & 255);
      }
    }
    return new Uint8Array(bytes);
  }

  function decodeAuto() {
    if (typeof TGQ_PACKED !== "undefined" && typeof TGQ_BYTE_LENGTH !== "undefined") {
      return decodePackedString(TGQ_PACKED, TGQ_BYTE_LENGTH);
    }
    if (typeof TGQ_B64 !== "undefined") return decodeBase64(TGQ_B64);
    throw new Error("no TGQ payload variable found");
  }

  var api = {
    decodePackedString: decodePackedString,
    decodeBase64: decodeBase64,
    decodeAuto: decodeAuto
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  return api;
})();
