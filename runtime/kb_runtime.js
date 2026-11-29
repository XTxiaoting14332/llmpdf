/* Compact deterministic knowledge-base retrieval for the PDF and Node tests. */
var KnowledgeBase = (function () {
  "use strict";

  var entries = null;
  var keys = null;

  function normalize(text) {
    text = String(text || "").toLowerCase();
    var out = "";
    for (var i = 0; i < text.length; i++) {
      var code = text.charCodeAt(i);
      if (code === 12288) code = 32;
      else if (code >= 65281 && code <= 65374) code -= 65248;
      var ch = String.fromCharCode(code);
      if (!/[\s,.;:!?'"()\[\]{}<>《》「」『』、，。；：？！【】（）\-—_·]/.test(ch)) out += ch;
    }
    return out;
  }

  function addKey(map, key, index) {
    key = String(key || "").trim();
    if (!key) return;
    var n = normalize(key);
    if (!n) return;
    if (!map[n]) map[n] = true;
    keys.push({ key: key, normalized: n, index: index });
  }

  function load() {
    if (entries) return entries;
    if (typeof KB_PACKED === "undefined" || typeof KB_BYTE_LENGTH === "undefined") {
      throw new Error("no embedded knowledge-base payload found");
    }
    var bytes = TGQPayload.decodePackedString(KB_PACKED, KB_BYTE_LENGTH);
    var text = TinyGPT.utf8DecodeBytes(bytes, 0, bytes.length);
    var lines = text.split("\n");
    entries = [];
    keys = [];
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (!line) continue;
      var row = JSON.parse(line);
      var index = entries.length;
      entries.push({ title: row.t, aliases: row.a || [], summary: row.s, facts: row.f || [], url: row.u || "" });
      var seen = {};
      addKey(seen, row.t, index);
      for (var j = 0; j < (row.a || []).length; j++) addKey(seen, row.a[j], index);
    }
    return entries;
  }

  function lookup(query) {
    load();
    var nq = normalize(query);
    if (!nq) return null;
    var best = null;
    for (var i = 0; i < keys.length; i++) {
      var item = keys[i];
      var pos = nq.indexOf(item.normalized);
      if (pos < 0) continue;
      var keyLen = item.normalized.length;
      if (keyLen < 2 && nq !== item.normalized) {
        var surrounded = nq.indexOf(item.normalized + "是") >= 0 || nq.indexOf("什么是" + item.normalized) >= 0;
        if (!surrounded) continue;
      }
      // Chinese text has no spaces, so a short entity can accidentally match
      // the beginning of a longer unknown concept (for example 通货 inside
      // 通货膨胀, or 神经 inside 神经网络). Require the following character to
      // be a question/function/attribute boundary unless the key ends the query.
      var next = nq.charAt(pos + keyLen);
      if (next) {
        var boundary = "的是有在吗呢吧啊呀了和与及或多少全海人首";
        var ascii = /[a-z0-9]/;
        if (ascii.test(next) || boundary.indexOf(next) < 0) continue;
      }
      var score = keyLen * 10;
      if (nq === item.normalized) score += 100;
      if (entries[item.index].title === item.key) score += 3;
      // Prefer entities mentioned near the start of the question. This keeps
      // administrative aliases such as 上海 from losing to generic words such
      // as 城市 in “上海是什么城市”.
      score += Math.max(0, 8 - pos);
      var betterTie = best && score === best.score &&
        (entries[item.index].title.length > best.entry.title.length ||
          (entries[item.index].title.length === best.entry.title.length && item.index < best.index));
      if (!best || score > best.score || betterTie) {
        best = { entry: entries[item.index], matched: item.key, score: score, index: item.index };
      }
    }
    return best;
  }

  function splitSentences(text) {
    var parts = String(text || "").match(/[^。！？]+[。！？]?/g);
    return parts || [String(text || "")];
  }

  function compactFactAnswer(query, title, summary, facts) {
    var q = String(query || "");
    var evidence = String(summary || "") + (facts || []).join("");
    var m;
    if (q.indexOf("首都") >= 0) {
      var capitalRe = /首都(?:为|是)?([^，。；,\s和与及「」]{2,15})/g;
      while ((m = capitalRe.exec(evidence))) {
        // Avoid phrases such as “世界首都”, which describe a city's cultural
        // importance rather than the containing country's administrative capital.
        var before = evidence.slice(Math.max(0, m.index - 2), m.index);
        if (before.indexOf("世界") >= 0) continue;
        return title + "的首都是" + m[1] + "。";
      }
    }
    if (q.indexOf("多长") >= 0 || q.indexOf("长度") >= 0) {
      m = evidence.match(/(?:全长|长度)(?:为|是)?(?:约)?([0-9][0-9,.]*\s*(?:公里|千米|米))/);
      if (m) return title + "全长" + m[1] + "。";
    }
    if (q.indexOf("多高") >= 0 || q.indexOf("海拔") >= 0 || q.indexOf("高度") >= 0) {
      m = evidence.match(/海拔(?:为|约)?([0-9][0-9,.]*\s*米)/);
      if (m) return title + "海拔" + m[1] + "。";
    }
    if (q.indexOf("人口") >= 0) {
      m = evidence.match(/人口(?:为|约)?([0-9][0-9,.]*\s*(?:亿人|万人|人))/);
      if (m) return title + "人口" + m[1] + "。";
    }
    return null;
  }

  function selectAnswer(query, title, summary, facts) {
    var compact = compactFactAnswer(query, title, summary, facts);
    if (compact) return compact;
    var q = String(query || "");
    var sentences = splitSentences(summary);
    var patterns = [];
    if (q.indexOf("首都") >= 0) patterns.push(/首都|首府/);
    if (q.indexOf("人口") >= 0) patterns.push(/人口|居民/);
    if (q.indexOf("多长") >= 0 || q.indexOf("长度") >= 0) patterns.push(/长|公里|千米/);
    if (q.indexOf("多高") >= 0 || q.indexOf("海拔") >= 0 || q.indexOf("高度") >= 0) patterns.push(/海拔|高|米/);
    if (q.indexOf("哪里") >= 0 || q.indexOf("位于") >= 0) patterns.push(/位于|地处|在/);
    if (q.indexOf("什么时候") >= 0 || q.indexOf("哪年") >= 0) patterns.push(/年|世纪|成立|建立/);
    for (var p = 0; p < patterns.length; p++) {
      for (var i = 0; i < sentences.length; i++) {
        if (patterns[p].test(sentences[i])) return sentences[i];
      }
    }
    return sentences.slice(0, 2).join("");
  }

  function isOperationalQuery(query) {
    // How-to, arithmetic, code, translation, and multi-step reasoning prompts
    // should continue to use the language model. A raw encyclopedia summary is
    // usually the wrong answer even when it contains a matching entity name.
    return /怎么|如何|为什么|为何|怎么办|怎样|应该|建议|哪个最|如果|写一句|帮我|翻译|撤销|合并|反转|安装|报错|命令|代码|实现|计算|等于|多少钱|百分之|%|乘以|除以|区别|什么用|有什么用/.test(String(query || ""));
  }

  function answer(query) {
    if (isOperationalQuery(query)) return null;
    var hit = lookup(query);
    return hit ? selectAnswer(query, hit.matched || hit.entry.title, hit.entry.summary, hit.entry.facts) : null;
  }

  function count() {
    load();
    return entries.length;
  }

  var api = {
    load: load,
    lookup: lookup,
    answer: answer,
    count: count,
    normalize: normalize
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  return api;
})();
