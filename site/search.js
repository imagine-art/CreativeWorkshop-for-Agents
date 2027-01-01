/*
 * CreativeWorkshop search. No dependencies.
 *
 * How a query is ranked:
 *   1. normalise: lower case, strip accents, light stemming ("removing" -> "remov")
 *   2. expand everyday phrases into the toolbox's words ("cut out" -> background, remove)
 *   3. drop filler words ("I want to", "my", "please")
 *   4. match each word to the index: exactly, by prefix, or with a typo (edit distance)
 *   5. score every match with BM25 per field (title counts most), add them up
 *   6. reward results that match more of the query's words
 *   7. keep only results within a margin of the best one
 */
(function () {
  "use strict";

  const FIELDS = { title: 3.0, name: 2.4, group: 1.6, types: 1.2, summary: 1.0 };
  const K1 = 1.2, B = 0.75;
  const KEEP_RATIO = 0.3;                        // results below 30% of the best score are dropped

  const STOP = new Set(("a an the and or of to in on for with from into onto by at as is are be it its this that " +
    "these those my your our their me i we you can could would should will want wanna need please help how do " +
    "does what which some any all just make makes making get gets let using use via so very really also then " +
    "than more most way thing things like something stuff").split(" "));

  // Everyday phrases -> the words utilities are named with. Multi-word keys are matched first.
  const OFFICE_PDF = ["office", "pdf"];
  const SYNONYMS = {
    "cut out": "background remove cutout", "remove bg": "background remove", "transparent background": "background remove",
    "black and white": "grayscale", "speech to text": "transcribe speech", "text to speech": "generate speech",
    "read aloud": "generate speech", "read text": "ocr text extract", "scanned page": "ocr text", "turn into": "convert", "change format": "convert format",
    "word to pdf": OFFICE_PDF, "docx to pdf": OFFICE_PDF, "excel to pdf": OFFICE_PDF, "xlsx to pdf": OFFICE_PDF,
    "powerpoint to pdf": OFFICE_PDF, "pptx to pdf": OFFICE_PDF,
    "file size": "compress optimize", "smaller file": "compress optimize", "make smaller": "resize compress",
    "make bigger": "upscale resize", "higher resolution": "upscale", "3d model": "3d mesh model",
    "chroma key": "green screen", "blue screen": "green screen", "hdr photos": "merge exposures",
    "speed up": "speed", "slow down": "speed", "colour blind": "simulate cvd", "color blind": "simulate cvd",
    bigger: "upscale resize scale", larger: "upscale resize", enlarge: "upscale resize", upscale: "upscale",
    smaller: "resize compress", shrink: "resize compress", downsize: "resize", reduce: "compress resize",
    cutout: "background remove", isolate: "background remove segment", bw: "grayscale", monochrome: "grayscale",
    scan: "ocr text", scanned: "ocr text", scanner: "ocr text", ocr: "ocr text",
    word: "docx", excel: "xlsx", spreadsheet: "xlsx", powerpoint: "pptx", slides: "pptx", captions: "subtitles", caption: "subtitles caption", subs: "subtitles",
    voice: "speech voice", talking: "speech", narration: "speech", dictation: "transcribe speech",
    louder: "loudness volume normalize", quieter: "volume loudness", volume: "volume loudness",
    explode: "shatter", explosion: "shatter", smash: "shatter", fracture: "shatter",
    noise: "denoise noise", hiss: "denoise", noisy: "denoise", clean: "denoise clean restore",
    vocals: "vocals separate stems", karaoke: "separate vocals", acapella: "separate vocals", stems: "stems separate",
    combine: "merge concat", join: "merge concat", glue: "concat merge", shorten: "trim", clip: "trim video",
    spin: "rotate", rotate: "rotate", mirror: "flip", soften: "blur", crisp: "sharpen", sharper: "sharpen",
    colour: "color", colors: "color", colours: "color", exif: "metadata", gps: "metadata strip",
    mesh: "3d mesh", obj: "3d mesh", glb: "3d gltf", stl: "3d mesh", typeface: "font", typography: "font",
    document: "document pdf", pdfs: "pdf", ai: "generate", create: "generate", imagine: "generate",
    draw: "generate image", paint: "generate image", sketch: "generate image", illustrate: "generate image",
    art: "generate image", artwork: "generate image", illustration: "generate image",
    photo: "image", photos: "image", picture: "image", pictures: "image", pic: "image", img: "image",
    jpg: "jpeg", movie: "video", film: "video", footage: "video", mp4: "video", song: "audio music", sound: "audio",
    podcast: "audio speech", mp3: "audio", gif: "gif animation", logo: "logo vector trace", icon: "icon vector",
    unlock: "decrypt password", watermark: "watermark overlay", subtitle: "subtitles", translate: "transcribe", thumbnail: "thumbnail frames",
  };

  function fold(text) {
    return String(text).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  }

  function stem(w) {
    if (w.length <= 3 || /\d/.test(w)) return w;
    if (w.endsWith("ies") && w.length > 4) return w.slice(0, -3) + "y";
    for (const suffix of ["ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "e", "ly"]) {
      if (w.endsWith(suffix) && w.length - suffix.length >= 3) return w.slice(0, -suffix.length);
    }
    if (w.endsWith("s") && !w.endsWith("ss") && w.length > 4) return w.slice(0, -1);
    return w;
  }

  function tokens(text) {
    return fold(text).split(/[^a-z0-9]+/).filter(Boolean);
  }

  function terms(text) {
    return tokens(text).map(stem);
  }

  /* ---------------------------------------------------------------- index */

  function build(items) {
    const docs = items.map(function (item) {
      const fields = {
        title: terms(item.title),
        name: terms(item.id.replace(/\./g, " ")),
        group: terms(item.domainLabel + " " + item.group),
        types: terms(item.input + " " + item.output),
        summary: terms(item.summary),
      };
      const tf = {};
      for (const f in fields) {
        tf[f] = new Map();
        for (const t of fields[f]) tf[f].set(t, (tf[f].get(t) || 0) + 1);
      }
      return { item: item, tf: tf, len: Object.fromEntries(Object.entries(fields).map(([f, ts]) => [f, ts.length || 1])) };
    });
    const avg = {}, df = new Map();
    for (const f in FIELDS) avg[f] = docs.reduce((s, d) => s + d.len[f], 0) / Math.max(docs.length, 1);
    for (const d of docs) {
      const seen = new Set();
      for (const f in FIELDS) for (const t of d.tf[f].keys()) seen.add(t);
      for (const t of seen) df.set(t, (df.get(t) || 0) + 1);
    }
    return { docs: docs, avg: avg, df: df, vocab: Array.from(df.keys()), n: docs.length };
  }

  /* ---------------------------------------------------------------- matching */

  function editDistance(a, b, max) {           // Damerau-Levenshtein, stops early past `max`
    if (Math.abs(a.length - b.length) > max) return max + 1;
    let prev2 = null, prev = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      let rowMin = cur[0];
      for (let j = 1; j <= b.length; j++) {
        let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
        if (prev2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, prev2[j - 2] + 1);
        cur.push(v);
        rowMin = Math.min(rowMin, v);
      }
      if (rowMin > max) return max + 1;
      prev2 = prev; prev = cur;
    }
    return prev[b.length];
  }

  // index terms a query word can stand for, each with a weight: exact 1, prefix 0.75, typo 0.55
  function expand(index, word, isLast) {
    const out = new Map([[word, 1]]);
    const typo = word.length >= 8 ? 2 : word.length >= 4 ? 1 : 0;
    for (const t of index.vocab) {
      if (t === word) continue;
      if ((isLast || word.length >= 4) && word.length >= 2 && t.startsWith(word)) out.set(t, Math.max(out.get(t) || 0, 0.75));
      else if (typo && editDistance(word, t, typo) <= typo) out.set(t, Math.max(out.get(t) || 0, 0.55));
    }
    return out;
  }

  function queryWords(query) {
    let text = " " + fold(query).replace(/[^a-z0-9]+/g, " ") + " ";
    // Scanning a code reads its contents. Scanning a document still uses OCR.
    if (/\b(qr|barcodes?)\b/.test(text)) text = text.replace(/\b(scan|decode)\b/g, "read");
    const groups = [];                                         // each group: [original, synonyms...]
    const phrases = Object.keys(SYNONYMS).filter((k) => k.includes(" ")).sort((a, b) => b.length - a.length);
    for (const p of phrases) {
      if (text.includes(" " + p + " ")) {
        // An array marks separate concepts to match, such as office input and PDF output.
        for (const term of [].concat(SYNONYMS[p])) groups.push({ words: terms(term) });
        text = text.replace(" " + p + " ", " ");
      }
    }
    const raw = text.trim().split(/\s+/).filter(Boolean);
    raw.forEach(function (w, i) {
      if (STOP.has(w)) return;
      const key = Object.hasOwn(SYNONYMS, w) ? w : Object.keys(SYNONYMS).find((k) => !k.includes(" ") && stem(k) === stem(w));
      const syn = key ? terms(SYNONYMS[key]) : [];
      groups.push({ words: [stem(w)].concat(syn.filter((s) => s !== stem(w))), last: i === raw.length - 1 });
    });
    return groups;
  }

  /* ---------------------------------------------------------------- scoring */

  function search(index, query, filter) {
    const exact = index.docs.find(d => d.item.id === query.trim().toLowerCase());
    if (exact) return !filter || filter(exact.item) ? [{ item: exact.item, score: 1 }] : [];
    const groups = queryWords(query);
    if (!groups.length) return [];
    const scores = new Map(), hits = new Map();
    groups.forEach(function (g, gi) {
      const candidates = new Map();                            // index term -> best weight for this query word
      g.words.forEach(function (w, wi) {
        const base = wi === 0 ? 1 : 0.7;                       // synonyms count a little less than the word typed
        for (const [t, weight] of expand(index, w, g.last && wi === 0)) {
          candidates.set(t, Math.max(candidates.get(t) || 0, base * weight));
        }
      });
      for (const d of index.docs) {
        let best = 0, total = 0;
        for (const [t, weight] of candidates) {
          const df = index.df.get(t);
          if (!df) continue;
          const idf = Math.log(1 + (index.n - df + 0.5) / (df + 0.5));
          let s = 0;
          for (const f in FIELDS) {
            const tf = d.tf[f].get(t);
            if (!tf) continue;
            s += FIELDS[f] * idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * d.len[f] / index.avg[f]));
          }
          best = Math.max(best, s * weight);
          total += s * weight;
        }
        if (best > 0) {
          // the best match counts fully; other synonyms of the same word add a share
          scores.set(d, (scores.get(d) || 0) + best + 0.8 * (total - best));
          hits.set(d, (hits.get(d) || new Set()).add(gi));
        }
      }
    });
    const phrase = fold(query.trim());
    const results = [];
    for (const [d, s] of scores) {
      if (filter && !filter(d.item)) continue;
      const coverage = hits.get(d).size / groups.length;      // matching more of the query matters
      const status = d.item.status === "working" ? 1.08 : 1;  // ties go to what works today
      const titleMatch = fold(d.item.title).includes(phrase) ? 1.3 : 1;
      results.push({ item: d.item, score: s * titleMatch * (0.4 + 0.6 * coverage) * status });
    }
    results.sort((a, b) => b.score - a.score);
    const top = results.length ? results[0].score : 0;
    return results.filter((r) => r.score >= top * KEEP_RATIO);
  }

  function matchesQuery(query) {
    const wanted = queryWords(query).flatMap(group => group.words);
    return word => {
      const term = stem(fold(word));
      return wanted.some(w => w === term || (w.length >= 3 && term.startsWith(w)));
    };
  }

  window.CWSearch = { build, search, matchesQuery };
})();
