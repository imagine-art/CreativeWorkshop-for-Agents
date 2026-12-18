(function () {
  "use strict";

  const REPO = "https://github.com/imagine-art/CreativeWorkshop-for-Agents";
  const UV_DOCS = "https://docs.astral.sh/uv/getting-started/installation/";
  const MCP_DOCS = REPO + "/blob/main/interfaces/interface-mcp/README.md";
  const EXAMPLES = [
    "remove the background from a photo", "make my podcast louder", "turn a video into a gif",
    "convert pdf to word", "3d model from a picture", "read text from a scanned page",
  ];
  const TASKS = [
    { id: "edit",     label: "Edit",            hint: "crop, resize, blur, flip" },
    { id: "convert",  label: "Convert",         hint: "formats, PDF, SVG, GIF" },
    { id: "enhance",  label: "Enhance",         hint: "upscale, sharpen, compress" },
    { id: "clean",    label: "Clean up",        hint: "background, denoise, repair" },
    { id: "combine",  label: "Combine & split", hint: "merge, extract, mix" },
    { id: "generate", label: "Generate",        hint: "create from text or image" },
    { id: "analyze",  label: "Analyze",         hint: "inspect, OCR, transcribe" },
  ];
  const TASK_LABEL = Object.fromEntries(TASKS.map((t) => [t.id, t.label]));
  const SAMPLE_FILE = { Image: "photo.png", Video: "clip.mp4", Audio: "voice.wav", Vector: "logo.svg",
    Document: "file.pdf", Font: "font.ttf", Mesh: "model.glb", Scene: "scene.glb" };
  const STATUS_LABEL = { working: "Works now", mapped: "Coming", gap: "No tool yet" };
  const RUN_MODES = [
    { id: "first",   label: "Mac / Linux" },
    { id: "windows", label: "Windows" },
    { id: "ai",      label: "Give to AI" },
    { id: "local",   label: "Have the repo" },
  ];

  const $ = (id) => document.getElementById(id);
  const input = $("q"), resultsEl = $("results"), wrap = $("results-wrap");
  const isWindows = (function () {
    try {
      const plat = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || navigator.userAgent || "";
      return /win/i.test(plat);
    } catch (e) {
      return false;
    }
  })();
  const defaultMode = isWindows ? "windows" : "first";
  const savedMode = (function () {
    try {
      const m = localStorage.getItem("cw-run-mode");
      return RUN_MODES.some((r) => r.id === m) ? m : defaultMode;
    } catch (e) {
      return defaultMode;
    }
  })();
  const state = { task: "all", domain: "all", status: "all", runMode: savedMode, all: [], byId: new Map(), index: null, timer: 0 };

  function esc(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  // wrap words whose stem matches the query in <mark>
  function highlight(text, wanted) {
    if (!wanted.size) return esc(text);
    return String(text).split(/(\s+|[.,;:()/])/).map(function (part) {
      const t = window.CWSearch.terms(part)[0];
      const hit = t && Array.from(wanted).some((w) => t === w || (w.length >= 3 && t.startsWith(w)));
      return hit ? "<mark>" + esc(part) + "</mark>" : esc(part);
    }).join("");
  }

  const CLONE_DIRS = "bin assembly spec modules runtimes interfaces providers recipes";

  function runSpec(item, mode) {
    const file = SAMPLE_FILE[item.input] || "input.file";
    const id = item.id;
    const sparseClone = "git clone --depth 1 --filter=blob:none --sparse " + REPO + " ~/.creativeworkshop && git -C ~/.creativeworkshop sparse-checkout set " + CLONE_DIRS;
    const winClone = "git clone --depth 1 --filter=blob:none --sparse " + REPO + " \"$HOME\\.creativeworkshop\"; git -C \"$HOME\\.creativeworkshop\" sparse-checkout set " + CLONE_DIRS;
    if (mode === "windows") {
      return {
        lead: "On Windows (PowerShell)? This downloads only what's needed into <code>%USERPROFILE%\\.creativeworkshop</code> (no git history, and only this tool's files on first run), then runs from your current folder:",
        code: "if (!(Test-Path \"$HOME\\.creativeworkshop\")) { " + winClone + " }\n& \"$HOME\\.creativeworkshop\\bin\\cw.cmd\" run " + id + " " + file,
        copyLabel: "Copy",
        note: "Replace <code>" + esc(file) + "</code> with your file · Needs <code>git</code> and <a href=\"" + UV_DOCS + "\" target=\"_blank\" rel=\"noopener\">uv</a> · See settings: <code>&amp; \"$HOME\\.creativeworkshop\\bin\\cw.cmd\" describe " + esc(id) + "</code>",
      };
    }
    if (mode === "ai") {
      return {
        lead: "Paste this to Claude, Cursor, Codex or any coding agent. It downloads only the engine (no git history) if you don't have it yet:",
        code: "Use CreativeWorkshop (" + REPO + "). If ~/.creativeworkshop is missing, fetch only the engine with `" + sparseClone + "` (needs git and uv). Use `~/.creativeworkshop/bin/cw` on Mac/Linux or `%USERPROFILE%\\.creativeworkshop\\bin\\cw.cmd` on Windows: check settings with `describe " + id + "`, then run `" + id + "` on my file.",
        copyLabel: "Copy prompt",
        note: "Already using MCP? Connect <code>bin/cw-mcp</code> (<code>bin\\cw-mcp.cmd</code> on Windows) and ask your agent to run <code>" + esc(id) + "</code>. · <a href=\"" + MCP_DOCS + "\" target=\"_blank\" rel=\"noopener\">MCP setup</a>",
      };
    }
    if (mode === "local") {
      const cmd = isWindows ? "bin\\cw.cmd" : "bin/cw";
      return {
        lead: "Already inside your CreativeWorkshop folder? Run it directly:",
        code: cmd + " run " + id + " " + file,
        copyLabel: "Copy",
        note: "<code>" + esc(cmd) + " describe " + esc(id) + "</code> shows every setting · <a href=\"" + REPO + "#quickstart\" target=\"_blank\" rel=\"noopener\">Quickstart</a>",
      };
    }
    return {
      lead: "On Mac or Linux? This downloads only what's needed into <code>~/.creativeworkshop</code> (no git history, and only this tool's files on first run), then runs from your current folder:",
      code: "[ -d ~/.creativeworkshop ] || (" + sparseClone + ")\n~/.creativeworkshop/bin/cw run " + id + " " + file,
      copyLabel: "Copy",
      note: "Replace <code>" + esc(file) + "</code> with your file · Needs <code>git</code> and <a href=\"" + UV_DOCS + "\" target=\"_blank\" rel=\"noopener\">uv</a> · See settings: <code>~/.creativeworkshop/bin/cw describe " + esc(id) + "</code>",
    };
  }

  function workingDetail(item) {
    const spec = runSpec(item, state.runMode);
    const tabs = RUN_MODES.map((m) =>
      "<button type=\"button\" class=\"run-tab" + (state.runMode === m.id ? " on" : "") + "\" data-run-mode=\"" + m.id + "\">" + esc(m.label) + "</button>"
    ).join("");
    return "<div class=\"detail-head\"><span class=\"detail-tag\">Works today</span><div class=\"run-tabs\" role=\"tablist\" aria-label=\"How to run\">" + tabs + "</div></div>" +
      "<p class=\"detail-lead\">" + spec.lead + "</p>" +
      "<div class=\"code-box\"><pre><code>" + esc(spec.code) + "</code></pre>" +
      "<button type=\"button\" class=\"copy-btn\" data-copy=\"" + esc(spec.code) + "\">" + esc(spec.copyLabel) + "</button></div>" +
      "<p class=\"detail-note\">" + spec.note + "</p>";
  }

  function detail(item) {
    if (item.status === "working") return workingDetail(item);
    if (item.status === "mapped") {
      return "<p>Coming soon. The open-source project behind it is already picked out; it just needs a contributor to wire it in.</p>" +
        "<p><a href=\"" + REPO + "/blob/main/CONTRIBUTING.md\" target=\"_blank\" rel=\"noopener\">Help build it</a> · " +
        "<a href=\"" + REPO + "/blob/main/docs/research/coverage.md\" target=\"_blank\" rel=\"noopener\">See the research</a></p>";
    }
    return "<p>No good open-source option exists yet. Know one?</p>" +
      "<p><a href=\"" + REPO + "/issues/new?template=tool-suggestion.yml\" target=\"_blank\" rel=\"noopener\">Suggest a tool</a></p>";
  }

  function card(item, wanted, openIds) {
    const io = item.input || item.output ? (esc(item.input || "Any") + " → " + esc(item.output || "Any")) : "";
    const isOpen = openIds && openIds.has(item.id);
    return "<li class=\"result" + (isOpen ? " open" : "") + "\" data-id=\"" + esc(item.id) + "\" tabindex=\"0\">" +
      "<div class=\"row\"><span class=\"title\">" + highlight(item.title, wanted) + "</span>" +
      "<span class=\"badge " + item.status + "\">" + STATUS_LABEL[item.status] + "</span></div>" +
      "<p class=\"summary\">" + highlight(item.summary, wanted) + "</p>" +
      "<div class=\"meta\"><code>" + esc(item.id) + "</code>" + (io ? "<span class=\"io\">" + io + "</span>" : "") +
      (item.recipe ? "<span class=\"pill-tag\">recipe</span>" : "") + "</div>" +
      "<div class=\"detail\">" + detail(item) + "</div></li>";
  }

  function matchesStatus(item) {
    if (state.status === "working") return item.status === "working";
    if (state.status === "coming") return item.status !== "working";
    return true;
  }

  function renderTaskBrowse() {
    const counts = new Map();
    for (const u of state.all) counts.set(u.task, (counts.get(u.task) || 0) + 1);
    $("task-grid").innerHTML = TASKS.filter((t) => counts.get(t.id)).map((t) =>
      "<button type=\"button\" class=\"task-card\" data-task=\"" + esc(t.id) + "\">" +
      "<span class=\"task-top\"><span class=\"task-name\">" + esc(t.label) + "</span><span class=\"task-n\">" + counts.get(t.id) + "</span></span>" +
      "<span class=\"task-hint\">" + esc(t.hint) + "</span></button>"
    ).join("");
  }

  function renderTasks(base) {
    const counts = new Map();
    for (const r of base) counts.set(r.item.task, (counts.get(r.item.task) || 0) + 1);
    if (state.task !== "all" && !counts.has(state.task)) state.task = "all";
    const chips = [["all", "All", base.length]].concat(
      TASKS.filter((t) => counts.has(t.id)).map((t) => [t.id, t.label, counts.get(t.id)])
    );
    $("tasks").innerHTML = chips.map(([id, label, n]) =>
      "<button type=\"button\" data-task=\"" + esc(id) + "\" class=\"" + (state.task === id ? "on" : "") + "\">" +
      esc(label) + " <span class=\"chip-n\">" + n + "</span></button>"
    ).join("");
  }

  function renderDomains(afterTask) {
    const counts = new Map();
    for (const r of afterTask) counts.set(r.item.domain, (counts.get(r.item.domain) || 0) + 1);
    const labels = new Map(state.all.map((u) => [u.domain, u.domainLabel]));
    if (state.domain !== "all" && !counts.has(state.domain)) state.domain = "all";
    const row = $("domain-row");
    if (counts.size <= 1) {
      row.hidden = true;
      return;
    }
    row.hidden = false;
    const chips = [["all", "All", afterTask.length]].concat(
      Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).map(([d, n]) => [d, labels.get(d), n])
    );
    $("domains").innerHTML = chips.map(([d, label, n]) =>
      "<button type=\"button\" data-domain=\"" + esc(d) + "\" class=\"" + (state.domain === d ? "on" : "") + "\">" +
      esc(label) + " <span class=\"chip-n\">" + n + "</span></button>"
    ).join("");
  }

  function syncStatusButtons() {
    for (const b of $("status").children) {
      b.classList.toggle("on", b.getAttribute("data-status") === state.status);
    }
  }

  function syncUrl(query) {
    const params = new URLSearchParams();
    if (query) params.set("q", query);
    if (state.task !== "all") params.set("task", state.task);
    if (state.domain !== "all") params.set("domain", state.domain);
    if (state.status !== "all") params.set("status", state.status);
    history.replaceState(null, "", location.pathname + (params.toString() ? "?" + params : ""));
  }

  function openSet() {
    const set = new Set();
    for (const li of resultsEl.querySelectorAll(".result.open[data-id]")) set.add(li.getAttribute("data-id"));
    return set;
  }

  function run() {
    const query = input.value.trim();
    syncStatusButtons();
    syncUrl(query);

    const activeFilter = state.task !== "all" || state.domain !== "all" || state.status !== "all";
    const browsing = document.body.classList.contains("browsing") || activeFilter;
    if (!query && !browsing) {
      document.body.classList.remove("searching");
      wrap.hidden = true;
      return;
    }
    document.body.classList.add("searching");
    wrap.hidden = false;

    const prevOpen = openSet();
    const base = query
      ? window.CWSearch.search(state.index, query, matchesStatus)
      : state.all.filter(matchesStatus).map((item) => ({ item: item }));

    renderTasks(base);
    const afterTask = state.task === "all" ? base : base.filter((r) => r.item.task === state.task);
    renderDomains(afterTask);
    const shown = state.domain === "all" ? afterTask : afterTask.filter((r) => r.item.domain === state.domain);

    const wanted = query ? window.CWSearch.highlightTerms(query) : new Set();
    const parts = [];
    if (state.task !== "all") parts.push(TASK_LABEL[state.task] || state.task);
    if (state.domain !== "all") {
      const domObj = state.all.find((u) => u.domain === state.domain);
      if (domObj) parts.push(domObj.domainLabel);
    }
    if (state.status === "working") parts.push("Works now");
    if (state.status === "coming") parts.push("Coming");

    const scope = parts.length ? " in " + parts.join(" · ") : "";
    $("count").textContent = shown.length
      ? shown.length + (shown.length === 1 ? " utility" : " utilities") +
        (query ? " for \u201C" + query + "\u201D" : "") + scope
      : "";
    $("clear-filters").hidden = !(query || activeFilter);

    resultsEl.innerHTML = shown.length
      ? shown.slice(0, 80).map((r) => card(r.item, wanted, prevOpen)).join("")
      : "<li class=\"empty\">Nothing yet for that. <a href=\"" + REPO + "/issues/new?template=utility-request.yml\" target=\"_blank\" rel=\"noopener\">Request it</a>, and it can be built.</li>";
  }

  function resetAll() {
    input.value = "";
    state.task = "all";
    state.domain = "all";
    state.status = "all";
    document.body.classList.remove("browsing");
    run();
  }

  function refreshOpenDetails() {
    for (const li of resultsEl.querySelectorAll(".result[data-id]")) {
      const item = state.byId.get(li.getAttribute("data-id"));
      if (item && item.status === "working") {
        const d = li.querySelector(".detail");
        if (d) d.innerHTML = workingDetail(item);
      }
    }
  }

  function copyText(text, btn) {
    const done = function () {
      const prev = btn.textContent;
      btn.textContent = "Copied ✓";
      btn.classList.add("copied");
      setTimeout(function () { btn.textContent = prev; btn.classList.remove("copied"); }, 1800);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(function () { fallbackCopy(text, done); });
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try { if (document.execCommand("copy")) cb(); } catch (e) {}
    document.body.removeChild(ta);
  }

  function schedule() {
    clearTimeout(state.timer);
    state.timer = setTimeout(run, 60);
  }

  function setup(data) {
    state.all = data.utilities;
    state.byId = new Map(state.all.map((u) => [u.id, u]));
    state.index = window.CWSearch.build(state.all);
    const workingCount = state.all.filter((u) => u.status === "working").length;
    const domains = new Set(state.all.map((u) => u.domain)).size;
    $("stats").innerHTML = "<b>" + state.all.length + "</b> utilities · " +
      "<a href=\"#\" id=\"browse-working\"><b>" + workingCount + "</b> work today</a> · " +
      "<b>" + domains + "</b> domains · <a href=\"#\" id=\"browse\">browse all</a>";
    $("examples").innerHTML = EXAMPLES.map((e) => "<button type=\"button\">" + esc(e) + "</button>").join("");
    renderTaskBrowse();

    $("home-link").addEventListener("click", function (e) {
      e.preventDefault();
      resetAll();
    });
    $("examples").addEventListener("click", function (e) {
      if (e.target.tagName !== "BUTTON") return;
      input.value = e.target.textContent;
      state.task = "all";
      state.domain = "all";
      run();
      input.focus();
    });
    $("task-grid").addEventListener("click", function (e) {
      const btn = e.target.closest("button[data-task]");
      if (!btn) return;
      state.task = btn.getAttribute("data-task");
      state.domain = "all";
      document.body.classList.add("browsing");
      run();
    });
    $("browse").addEventListener("click", function (e) {
      e.preventDefault();
      document.body.classList.add("browsing");
      state.task = "all";
      state.domain = "all";
      state.status = "all";
      input.value = "";
      run();
    });
    $("browse-working").addEventListener("click", function (e) {
      e.preventDefault();
      document.body.classList.add("browsing");
      state.task = "all";
      state.domain = "all";
      state.status = "working";
      input.value = "";
      run();
    });
    $("tasks").addEventListener("click", function (e) {
      const btn = e.target.closest("button[data-task]");
      if (!btn) return;
      state.task = btn.getAttribute("data-task");
      run();
    });
    $("domains").addEventListener("click", function (e) {
      const btn = e.target.closest("button[data-domain]");
      if (!btn) return;
      state.domain = btn.getAttribute("data-domain");
      run();
    });
    $("status").addEventListener("click", function (e) {
      const btn = e.target.closest("button[data-status]");
      if (!btn) return;
      state.status = btn.getAttribute("data-status");
      run();
    });
    $("clear-filters").addEventListener("click", function () {
      resetAll();
      input.focus();
    });
    resultsEl.addEventListener("click", function (e) {
      const copyBtn = e.target.closest("button.copy-btn");
      if (copyBtn) {
        copyText(copyBtn.getAttribute("data-copy") || "", copyBtn);
        return;
      }
      const modeBtn = e.target.closest("button[data-run-mode]");
      if (modeBtn) {
        state.runMode = modeBtn.getAttribute("data-run-mode");
        try { localStorage.setItem("cw-run-mode", state.runMode); } catch (err) {}
        refreshOpenDetails();
        return;
      }
      if (e.target.closest("a, pre, code, button")) return;
      const li = e.target.closest(".result");
      if (li) li.classList.toggle("open");
    });
    resultsEl.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && e.target.classList.contains("result")) e.target.classList.toggle("open");
    });
    input.addEventListener("input", function () {
      if (input.value.trim()) document.body.classList.remove("browsing");
      schedule();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
      if (e.key === "Escape") resetAll();
    });

    let i = 0;                                                  // rotating example in the empty search bar
    setInterval(function () {
      if (document.activeElement === input || input.value) return;
      i = (i + 1) % EXAMPLES.length;
      input.placeholder = EXAMPLES[i];
    }, 3200);

    const params = new URLSearchParams(location.search);
    const q = params.get("q");
    const t = params.get("task");
    const d = params.get("domain");
    const s = params.get("status");
    if (t && TASK_LABEL[t]) state.task = t;
    if (d) state.domain = d;
    if (s === "working" || s === "coming") state.status = s;
    if (q) input.value = q;
    if (q || state.task !== "all" || state.domain !== "all" || state.status !== "all") {
      if (!q) document.body.classList.add("browsing");
      run();
    }
  }

  fetch("data/utilities.json")
    .then((r) => r.json())
    .then(setup)
    .catch(function () {
      $("stats").textContent = "Could not load the utilities. Refresh to try again.";
    });
})();
