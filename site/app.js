(function () {
  "use strict";

  const REPO = "https://github.com/imagine-art/CreativeWorkshop-for-Agents";
  const MEDIA = {
    all: ["All tools", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
    image: ["Images", "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM3 17l5-5 4 4 4-5 5 6M14 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0"],
    video: ["Video", "M5 5h8q2 0 2 2v10q0 2-2 2H5q-2 0-2-2V7q0-2 2-2ZM15 10l6-4v12l-6-4"],
    audio: ["Audio", "M2 10v4M6 6v12M10 3v18M14 8v8M18 5v14M22 10v4"],
    document: ["Documents", "M14 2H6q-2 0-2 2v16q0 2 2 2h12q2 0 2-2V8ZM14 2v6h6M8 12h8m-8 4h6"],
    vector: ["Vector", "m3 21 4-14 8-4 6 6-4 8Zm0 0 8-8M8 7l9 10M15 3l2-2 6 6-2 2"],
    "3d": ["3D", "m12 2 9 5v10l-9 5-9-5V7Zm0 20V12l9-5m-9 5L3 7"],
  };
  const MORE_ICONS = {
    animation: "M4 9v11h11M4 16H2M8 20v2M4 12H2M12 20v2M8 3h13v13H8zM13 7l4 2.5-4 2.5Z",
    color: "M13 22a10 10 0 1 1 9-11c0 6-8 1-8 5 0 2 3 6-1 6ZM7 12h.2M9 7h.2M14 6h.2M18 10h.2",
    design: "M3 3h7v7H3zM21 6.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0M6.5 14l4 7h-8ZM14 14h7v7h-7z",
    font: "M4 8V4h16v4M12 4v16M8 20h8",
    material: "m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5",
    media: "M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2z",
  };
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
  const FILES = {
    Image: "photo.png", Video: "clip.mp4", Audio: "voice.wav", Vector: "logo.svg",
    Document: "file.pdf", Font: "font.ttf", Mesh: "model.glb", Subtitle: "captions.srt",
    Text: "text.txt", Data: "data.json", Palette: "colors.palette", LUT: "look.cube",
    ColorProfile: "profile.icc", Archive: "files.zip", Any: "file.png",
    LayeredImage: "character.psd", RawImage: "photo.nef", Rig: "character.rig", Animation: "animation.lottie",
    Drawing: "bracket.dxf",
  };
  const EXAMPLE_FILES = {
    "document.convert.markup": "article.md",
    "document.convert.markdown-to-pdf": "article.md",
    "document.convert.html-to-pdf": "page.html",
    "document.convert.office-format": "sheet.xlsx",
    "image.animated.optimize": "animation.gif",
    "image.animated.extract-frames": "animation.gif",
    "image.layers.to-psd": "character.ai",
  };
  const MODES = { first: "Mac / Linux", windows: "Windows", ai: "AI prompt", local: "Local repo" };
  const STATUS = { working: "Works now", mapped: "Coming", gap: "No tool yet" };
  const $ = id => document.getElementById(id);
  const input = $("q"), results = $("results"), wrap = $("results-wrap");
  const windows = /^win/i.test(navigator.userAgentData?.platform || navigator.platform);
  let mode = windows ? "windows" : "first";
  try {
    const saved = localStorage.getItem("cw-run-mode");
    if (Object.hasOwn(MODES, saved)) mode = saved;
  } catch {}
  const esc = text => String(text).replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  function runSpec(item) {
    const id = item.id;
    const conversion = id === "image.format.convert" &&
      input.value.trim().toLowerCase().match(/^(?:convert\s+)?(png|jpe?g|webp|tiff?)\s+(?:in)?to\s+(png|jpe?g|webp|tiff?)$/);
    const file = conversion ? "photo." + conversion[1] : EXAMPLE_FILES[id] || FILES[item.input];
    const format = conversion && ({ jpg: "jpeg", tif: "tiff" }[conversion[2]] || conversion[2]);
    const settings = format ? " --format " + format : "";
    const used = new Set(file ? [file] : []);
    const extra = Object.entries(item.extraInputs || {}).map(([name, kind]) => {
      let source = FILES[kind];
      if (source && used.has(source)) {
        const dot = source.lastIndexOf(".");
        const ext = dot > 0 ? source.slice(dot) : "";
        const stem = name.replaceAll("_", "-");
        source = stem + ext;
        for (let n = 2; used.has(source); n++) source = stem + "-" + n + ext;
      }
      if (source) used.add(source);
      return [name, source];
    });
    const runnable = file && extra.every(([, source]) => source);
    const filenames = [file, ...extra.map(([, source]) => source)].map(source => '<code>' + esc(source) + '</code>');
    const extraFlags = extra.map(([name, source]) => " --" + name.replaceAll("_", "-") + " " + source).join("");
    const password = id === "document.pdf.encrypt" || id === "document.pdf.decrypt";
    const command = password || !runnable ? "describe " + id : "run " + id + " " + file + extraFlags + settings;
    const note = password
      ? "Review the settings, then use <code>run</code> with your PDF and your own passwords. The defaults are public."
      : !runnable ? "Check the input type and settings before running this tool."
      : 'Replace ' + filenames.join(" and ") + (extra.length ? ' with your files.' : ' with your file.') +
        ' <a href="reference.html#' + esc(id) + '">View settings</a>';
    if (mode === "ai") {
      return {
        code: 'Use CreativeWorkshop (' + REPO + ') to run ' + id + ' on my file' +
          (settings ? ' with' + settings : '') + '.' +
          extra.map(([name, source]) => source
            ? ' Use my file in place of ' + source + ' as the ' + name + ' input.'
            : ' Ask me for the ' + name + ' input.').join("") +
          ' Check the settings with cw describe ' +
          id + ' and show me the plan before running it. Save the result as a new file.' +
          (password ? ' Stop before entering credentials. The default passwords are public.' : ''),
        note: 'Paste this into an AI assistant that can run local commands, such as Claude Code or Codex. <a href="' + REPO + '/blob/main/interfaces/interface-mcp/README.md">MCP setup</a>',
      };
    }
    if (mode === "local") return { code: (windows ? "bin\\cw.cmd " : "bin/cw ") + command, note };

    const dirs = "bin assembly spec modules runtimes interfaces providers recipes";
    const clone = "git clone --depth 1 --filter=blob:none --sparse " + REPO;
    const code = mode === "windows"
      ? '$cw = "$HOME\\.creativeworkshop"\nif (!(Test-Path "$cw\\bin\\cw.cmd")) {\n  ' + clone +
        ' "$cw"\n  git -C "$cw" sparse-checkout set ' + dirs + '\n}\n& "$cw\\bin\\cw.cmd" ' + command
      : '[ -x ~/.creativeworkshop/bin/cw ] || (\n  ' + clone + ' ~/.creativeworkshop &&\n  git -C ~/.creativeworkshop sparse-checkout set ' +
        dirs + '\n)\n~/.creativeworkshop/bin/cw ' + command;
    return { code, note: (mode === "windows" ? "PowerShell" : "Terminal") +
      ' · Requires Git and <a href="https://docs.astral.sh/uv/getting-started/installation/">uv</a>. ' + note };
  }

  function detail(item) {
    if (item.status === "mapped") return 'We’ve found a project that can do this. <a href="' +
      REPO + '/blob/main/CONTRIBUTING.md">Help build it</a> · <a href="' + REPO + '/blob/main/docs/research/coverage.md">Read the research</a>';
    if (item.status === "gap") return 'Know an open-source project that can do this? <a href="' +
      REPO + '/issues/new?template=tool-suggestion.yml">Suggest a tool</a>';
    const spec = runSpec(item);
    const modes = Object.entries(MODES).map(([id, label]) =>
      `<button data-mode="${id}" aria-pressed="${mode === id}">${label}</button>`).join("");
    return `<div class="modes" role="group" aria-label="How to run">${modes}</div>
      <div class="code-box"><pre><code>${esc(spec.code)}</code></pre>
        <button class="copy" aria-live="polite">${mode === "ai" ? "Copy prompt" : "Copy"}</button></div>
      <p>${spec.note}</p>`;
  }

  const state = { task: "all", domain: "all", status: "all" };

  function highlight(container, text, matches) {
    if (!matches) {
      container.textContent = text;
      return;
    }
    for (const word of text.split(/([a-z0-9]+)/i)) {
      if (!matches(word)) {
        container.append(word);
        continue;
      }
      const mark = document.createElement("mark");
      mark.textContent = word;
      container.append(mark);
    }
  }

  function card(item, matches, openIds) {
    const row = $("result-card").content.firstElementChild.cloneNode(true);
    const details = row.querySelector("details");
    details.dataset.id = item.id;
    details.open = openIds.has(item.id);
    highlight(row.querySelector(".title"), item.title, matches);
    highlight(row.querySelector(".summary"), item.summary, matches);
    const badge = row.querySelector(".badge");
    badge.classList.add(item.status);
    badge.textContent = STATUS[item.status];
    row.querySelector("code").textContent = item.id;
    if (item.input || item.output) {
      row.querySelector(".io").textContent = (item.input || "Any") + " → " + (item.output || "Any");
    }
    row.querySelector(".pill-tag").hidden = !item.recipe;
    return row;
  }

  function matchesStatus(item) {
    if (state.status === "working") return item.status === "working";
    if (state.status === "coming") return item.status !== "working";
    return true;
  }

  function renderTaskBrowse() {
    const counts = new Map();
    for (const u of state.all) {
      if (u.status === "working") counts.set(u.task, (counts.get(u.task) || 0) + 1);
    }
    $("task-grid").innerHTML = TASKS.filter((t) => counts.get(t.id)).map((t) =>
      "<button type=\"button\" class=\"task-card\" data-task=\"" + esc(t.id) + "\">" +
      "<span class=\"task-top\"><span class=\"task-name\">" + esc(t.label) + "</span><span class=\"task-n\">" + counts.get(t.id) + "</span></span>" +
      "<span class=\"task-hint\">" + esc(t.hint) + "</span></button>"
    ).join("");
  }

  function mediaButton(id, label) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.domain = id;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", MEDIA[id]?.[1] || MORE_ICONS[id] || MORE_ICONS.media);
    svg.append(path);
    button.append(svg, MEDIA[id]?.[0] || label);
    return button;
  }

  function renderDomains(choices) {
    const main = choices.filter(([id]) => Object.hasOwn(MEDIA, id));
    const extra = choices.filter(([id]) => !Object.hasOwn(MEDIA, id));
    const bar = $("domains");
    const focused = bar.contains(document.activeElement);
    const toggle = $("extra-toggle");
    const menu = $("extra-domains");
    const selected = extra.find(([id]) => state.domain === id);
    const item = ([id, label]) => {
      const button = mediaButton(id, label);
      button.setAttribute("aria-pressed", state.domain === id);
      return button;
    };
    if (!menu.hidePopover) {
      toggle.hidden = menu.hidden = true;
      $("primary-domains").replaceChildren(...choices.map(item));
      if (focused) bar.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
      return;
    }
    menu.hidePopover();
    $("primary-domains").replaceChildren(...main.map(item));
    menu.replaceChildren(...extra.map(item));
    toggle.hidden = !extra.length;
    toggle.querySelector("span").textContent = selected ? selected[1] : "More";
    toggle.classList.toggle("selected", !!selected);
    if (focused) (selected ? toggle : bar.querySelector('[aria-pressed="true"]')).focus({ preventScroll: true });
  }

  function setupExtraDomains() {
    const toggle = $("extra-toggle");
    const menu = $("extra-domains");
    if (!menu.showPopover) return;
    function position() {
      if (!menu.matches(":popover-open")) return;
      const rect = toggle.getBoundingClientRect();
      if (!rect.width || rect.bottom < 0 || rect.top > innerHeight) return menu.hidePopover();
      const below = innerHeight - rect.bottom;
      const above = below < menu.scrollHeight + 20 && rect.top > below;
      menu.style.maxHeight = Math.max(0, (above ? rect.top : below) - 20) + "px";
      menu.style.left = Math.max(12, rect.right - menu.offsetWidth) + "px";
      menu.style.top = (above ? rect.top - menu.offsetHeight - 8 : rect.bottom + 8) + "px";
    }
    menu.addEventListener("toggle", event => {
      if (event.newState === "open") {
        position();
        const active = menu.querySelector('[aria-pressed="true"]') || menu.firstElementChild;
        active?.focus({ preventScroll: true });
        active?.scrollIntoView({ block: "nearest" });
      }
    });
    $("domains").addEventListener("focusout", event => {
      if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) menu.hidePopover();
    });
    window.addEventListener("resize", position);
    window.addEventListener("scroll", position, { passive: true });
    toggle.addEventListener("keydown", event => {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        menu.showPopover();
      }
    });
    menu.addEventListener("keydown", event => {
      const button = event.target;
      const next = {
        ArrowDown: button.nextElementSibling || menu.firstElementChild,
        ArrowUp: button.previousElementSibling || menu.lastElementChild,
        Home: menu.firstElementChild, End: menu.lastElementChild,
      }[event.key];
      if (next) {
        event.preventDefault();
        next.focus();
      }
    });
  }

  function renderFilter(key, rows, labels, all) {
    const counts = new Map();
    for (const { item } of rows) counts.set(item[key], (counts.get(item[key]) || 0) + 1);
    const choices = [["all", all, rows.length]];
    for (const [id, label] of labels) {
      if (counts.has(id) || id === state[key]) choices.push([id, label, counts.get(id) ?? 0]);
    }
    const select = $(key);
    select.replaceChildren(...choices.map(([id, label]) => new Option(label, id)));
    select.value = state[key];
    if (key === "domain") return renderDomains(choices);
    const chips = $("tasks");
    const focused = chips.contains(document.activeElement);
    chips.innerHTML = choices.map(([id, label, n]) =>
      `<button type="button" data-${key}="${esc(id)}" aria-pressed="${state[key] === id}">
        ${id === "all" ? "All" : esc(label)} <span class="chip-n">${n}</span></button>`).join("");
    if (focused) chips.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
  }

  function showFilters(visible) {
    $("filter-toggle").setAttribute("aria-expanded", visible);
  }

  function filter(key, value) {
    const fromHome = wrap.hidden;
    state[key] = value;
    document.body.classList.add("browsing");
    run();
    if (fromHome) {
      if (!document.activeElement?.getClientRects().length) wrap.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    }
  }

  function syncStatusButtons() {
    for (const b of $("status").children) {
      b.setAttribute("aria-pressed", b.getAttribute("data-status") === state.status);
    }
  }

  function syncUrl(query) {
    const params = new URLSearchParams();
    if (query) params.set("q", query);
    if (state.task !== "all") params.set("task", state.task);
    if (state.domain !== "all") params.set("domain", state.domain);
    if (state.status !== "all") params.set("status", state.status);
    if (!params.size && document.body.classList.contains("browsing")) params.set("browse", "all");
    const url = location.pathname + (params.size ? "?" + params : "");
    if (params.size && !location.search) history.pushState(null, "", url);
    else history.replaceState(null, "", url);
  }

  let shown = [], rendered = 0, matches, openIds, timer;

  function more() {
    const batch = shown.slice(rendered, rendered + 24);
    results.append(...batch.map(r => card(r.item, matches, openIds)));
    rendered += batch.length;
    $("more").hidden = rendered === shown.length;
    $("more").textContent = "Show more (" + (shown.length - rendered) + " remaining)";
  }

  function run() {
    clearTimeout(timer);
    const query = input.value.trim();
    syncStatusButtons();

    const activeFilter = state.task !== "all" || state.domain !== "all" || state.status !== "all";
    const browsing = document.body.classList.contains("browsing") || activeFilter;
    const base = query
      ? window.CWSearch.search(state.index, query, matchesStatus)
      : state.all.filter(matchesStatus).map((item) => ({ item: item }));

    renderFilter("task", base, Object.entries(TASK_LABEL), "All tasks");
    const afterTask = state.task === "all" ? base : base.filter((r) => r.item.task === state.task);
    renderFilter("domain", afterTask, state.labels, "All media");
    syncUrl(query);
    const searching = Boolean(query || browsing);
    if (searching !== document.body.classList.contains("searching")) showFilters(searching);
    document.body.classList.toggle("searching", searching);
    wrap.hidden = !searching;
    $("featured").hidden = $("task-browse").hidden = $("examples").hidden = searching;
    if (!searching) {
      results.replaceChildren();
      return;
    }
    openIds = new Set([...results.querySelectorAll("details[open]")].map(el => el.dataset.id));
    if (query) openIds.add(query.toLowerCase());
    shown = state.domain === "all" ? afterTask : afterTask.filter((r) => r.item.domain === state.domain);

    matches = query ? CWSearch.matchesQuery(query) : null;
    const parts = [];
    if (state.task !== "all") parts.push(TASK_LABEL[state.task] || state.task);
    if (state.domain !== "all") {
      const domObj = state.all.find((u) => u.domain === state.domain);
      if (domObj) parts.push(domObj.domainLabel);
    }
    if (state.status === "working") parts.push("Works now");
    if (state.status === "coming") parts.push("Coming");

    const scope = parts.length ? " in " + parts.join(" · ") : "";
    $("count").textContent = shown.length + (shown.length === 1 ? " tool" : " tools") +
      (query ? " for \u201C" + query + "\u201D" : "") + scope;

    results.replaceChildren();
    rendered = 0;
    more();
    if (!shown.length) {
      results.innerHTML = '<li class="empty">Try another search or reset your filters. <a href="' +
        REPO + '/issues/new?template=utility-request.yml">Request a tool</a></li>';
    }
  }

  function resetAll() {
    input.value = "";
    state.task = "all";
    state.domain = "all";
    state.status = "all";
    document.body.classList.remove("browsing");
    showFilters(false);
    run();
  }

  async function copy(button) {
    const target = button.previousElementSibling;
    if (!target || button.ariaDisabled === "true") return;
    const label = button.textContent;
    // A native disabled button loses keyboard focus during the clipboard write.
    button.ariaDisabled = "true";
    try {
      await navigator.clipboard.writeText(target.textContent);
      button.textContent = "Copied";
    } catch {
      if (target.isConnected) getSelection()?.selectAllChildren(target);
      button.textContent = "Copy manually";
    }
    setTimeout(() => {
      button.textContent = label;
      button.removeAttribute("aria-disabled");
    }, 1800);
  }

  const setupDialog = $("setup");
  if (setupDialog.showModal) {
    const trigger = document.querySelector(".start");
    trigger.setAttribute("aria-haspopup", "dialog");
    trigger.onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      setupDialog.showModal();
    };
    setupDialog.querySelector(".copy").onclick = event => copy(event.currentTarget);
  }

  function setup(data) {
    // Keep the complete roadmap searchable, but show runnable tools first when browsing.
    state.all = data.utilities.slice().sort((a, b) => (b.status === "working") - (a.status === "working"));
    const order = Object.keys(MEDIA);
    const rank = key => order.includes(key) ? order.indexOf(key) : order.length;
    state.labels = [...new Map(state.all.map(u => [u.domain, u.domainLabel]))]
      .sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b));
    const byId = new Map(state.all.map((u) => [u.id, u]));
    state.index = window.CWSearch.build(data.utilities);
    const workingCount = state.all.filter((u) => u.status === "working").length;
    $("total").textContent = workingCount + " free,";
    $("browse-working").textContent = workingCount + " available now";
    $("browse").href = "?browse=all";
    $("toolbar").hidden = false;
    $("filters").hidden = false;
    $("filter-toggle").onclick = event => showFilters(event.currentTarget.getAttribute("aria-expanded") !== "true");
    setupExtraDomains();
    $("media-list").replaceChildren(...state.labels.map(([id, label]) => mediaButton(id, label)));
    $("media-list").onclick = event => {
      const button = event.target.closest("button");
      if (!button) return;
      $("media-picker").hidePopover();
      filter("domain", button.dataset.domain);
    };
    renderTaskBrowse();

    $("home-link").addEventListener("click", function (e) {
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      e.preventDefault();
      resetAll();
      input.focus();
    });
    function browse(task, status, query = "") {
      state.task = task;
      state.status = status;
      state.domain = "all";
      input.value = query;
      document.body.classList.toggle("browsing", !query);
      run();
      wrap.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    }
    $("examples").addEventListener("click", function (e) {
      if (e.target.tagName === "BUTTON") browse("all", "all", e.target.textContent);
    });
    $("task-grid").addEventListener("click", function (e) {
      const btn = e.target.closest("button[data-task]");
      if (!btn) return;
      browse(btn.dataset.task, "working");
    });
    for (const link of [$("browse"), $("browse-working")]) {
      link.onclick = event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey) return;
        event.preventDefault();
        browse("all", link.id === "browse" ? "all" : "working");
      };
    }
    for (const key of ["task", "domain"]) {
      $(key + "s").onclick = event => {
        const button = event.target.closest("button[data-" + key + "]");
        if (button) filter(key, button.dataset[key]);
      };
      $(key).onchange = event => filter(key, event.target.value);
    }
    $("status").onclick = event => {
      const button = event.target.closest("button");
      if (button) filter("status", button.dataset.status);
    };
    $("clear-filters").onclick = () => { resetAll(); input.focus(); };
    $("more").onclick = () => {
      const first = rendered;
      more();
      results.children[first].querySelector("summary").focus();
    };
    results.addEventListener("toggle", event => {
      const el = event.target;
      if (el.open) el.querySelector(".detail").innerHTML = detail(byId.get(el.dataset.id));
    }, true);
    results.onclick = event => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.classList.contains("copy")) return copy(button);
      mode = button.dataset.mode;
      try { localStorage.setItem("cw-run-mode", mode); } catch {}
      const current = button.closest("details");
      for (const el of results.querySelectorAll("details[open]")) {
        el.querySelector(".detail").innerHTML = detail(byId.get(el.dataset.id));
      }
      current.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
    };
    input.form.onsubmit = event => {
      event.preventDefault();
      if (!input.value.trim()) document.body.classList.add("browsing");
      run();
      wrap.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    };
    input.oninput = () => {
      if (input.value.trim()) document.body.classList.remove("browsing");
      clearTimeout(timer);
      timer = setTimeout(run, 80);
    };
    document.addEventListener("keydown", event => {
      if (setupDialog.open || event.ctrlKey || event.altKey || event.metaKey || event.target.tagName === "SELECT") return;
      // Let Escape close the menu or media picker without clearing the search.
      if (event.target.closest("[popover], [popovertarget]")) return;
      if (event.key === "/" && event.target !== input) { event.preventDefault(); input.focus(); }
      if (event.key === "Escape") { resetAll(); input.focus(); }
    });
    function restore(fallback) {
      const params = new URLSearchParams(location.search);
      input.value = (params.get("q") || fallback).slice(0, input.maxLength);
      state.task = Object.hasOwn(TASK_LABEL, params.get("task")) ? params.get("task") : "all";
      state.domain = state.labels.some(([id]) => id === params.get("domain")) ? params.get("domain") : "all";
      state.status = ["working", "coming"].includes(params.get("status")) ? params.get("status") : "all";
      document.body.classList.toggle("browsing", params.get("browse") === "all");
      run();
    }
    window.addEventListener("popstate", () => restore(""));
    restore(input.value);
  }

  fetch("data/utilities.json")
    .then(response => {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    })
    .then(setup)
    .catch(() => {
      $("stats").innerHTML = 'Search could not load. <a id="retry" href="">Retry</a> or <a href="reference.html">browse all tools</a>.';
      $("retry").setAttribute("href", location.pathname + location.search + location.hash);
      $("retry").onclick = event => { event.preventDefault(); location.reload(); };
    });
})();
