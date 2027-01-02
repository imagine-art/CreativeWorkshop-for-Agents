const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { utilities } = require("../site/data/utilities.json");
const stats = require("../site/data/stats.json");
global.window = global;
require("../site/search.js");

const index = CWSearch.build(utilities);
const working = utilities.filter(u => u.status === "working");

test("the badge and static reference match the runnable catalog", () => {
  assert.equal(stats.utilities, utilities.length);
  assert.equal(stats.working, working.length);
  const html = fs.readFileSync("site/reference.html", "utf8");
  assert.deepEqual([...html.matchAll(/id="([\w.-]+\.[\w.-]+)"/g)].map(m => m[1]).sort(),
    working.map(u => u.id).sort());
});

test("utility links resolve to exactly one result", () => {
  for (const u of utilities) {
    assert.deepEqual(CWSearch.search(index, u.id).map(r => r.item.id), [u.id]);
  }
});

test("the catalog and reference describe each After Effects workflow", () => {
  const html = fs.readFileSync("site/reference.html", "utf8");
  for (const [id, title] of Object.entries({
    "animation.character.rig-after-effects": "Rig a layered PSD for After Effects",
    "animation.rig-2d.after-effects": "Create a 2D rig for After Effects",
  })) {
    assert.equal(utilities.find(item => item.id === id).title, title);
    assert.ok(html.includes(title));
  }
});

test("common tasks find the intended utility", () => {
  for (const [query, id] of Object.entries({
    "resize a photo": "image.geometry.resize",
    "turn a video into a GIF": "video.format.to-animation",
    "trace a logo": "image.vectorize.trace",
    "image to svg": "image.vectorize.trace",
    "svg to png": "vector.render.raster",
    "png to jpg": "image.format.convert",
    "extract text from PDF": "document.extract.text",
    "turn a storyboard into a timed animatic": "video.generate.animatic",
    "trim video": "video.timeline.trim",
    "remove noise from audio": "audio.restore.denoise",
    "make my podcast louder": "audio.podcast.clean-and-loud",
    "make a voice sound like the same room": "audio.mix.match-room",
    "make a song shorter": "audio.edit.fit-length",
    "bleep swear words": "audio.edit.bleep",
    "remove background": "image.background.remove",
    "word to pdf": "document.convert.office-to-pdf",
    "docx to pdf": "document.convert.office-to-pdf",
    "excel to pdf": "document.convert.office-to-pdf",
    "powerpoint to pdf": "document.convert.office-to-pdf",
    "pdf to word": "document.convert.pdf-to-docx",
    "unlock pdf": "document.pdf.decrypt",
    "reszie": "image.geometry.resize",
  })) assert.equal(CWSearch.search(index, query)[0]?.item.id, id, query);
});

test("search distinguishes reading, creating and editing the same kind of file", () => {
  for (const [query, id] of Object.entries({
    "scan a QR code": "image.analyze.codes",
    "read QR code": "image.analyze.codes",
    "decode a barcode": "image.analyze.codes",
    "scan barcode": "image.analyze.codes",
    "generate QR code": "design.code.qr",
    "create a barcode": "design.code.barcode", "put my logo on a mug": "design.compose.mockup",
    "phone mockup": "design.compose.mockup", "t-shirt mockup": "design.compose.mockup",
    "tote bag mockup": "design.compose.mockup", "billboard mockup": "design.compose.mockup",
    "scan PDF": "document.ocr.searchable-pdf",
    "detect duplicate photos": "image.analyze.duplicates",
    "remove duplicate photos": "image.organize.deduplicate",
    "caption my video": "video.subtitle.generate",
    "add captions to a video": "video.subtitle.add-track",
    "convert subtitles": "video.subtitle.convert",
    "sync subtitles with video": "video.subtitle.sync",
    "remove background from video": "video.segment.remove-background",
    "separate vocals": "audio.separate.vocals",
    "combine fonts": "font.merge.combine",
    "fix contrast": "color.accessibility.fix-contrast",
    "laser cut layers": "3d.format.slices",
    "papercraft": "3d.format.papercraft",
    "screen print films": "image.convert.screen-print",
    "PDF letterhead": "document.pdf.letterhead",
    "attach files to PDF": "document.pdf.attach",
    "review PDF content": "document.review.pdf-content-kit",
    "prepare audio for editing": "audio.production.edit-handoff-kit",
    "match colors between photos": "image.color.match",
    "photo to 3D relief": "image.convert.relief",
    "clean plate": "image.composite.clean-plate",
    "HDR photos": "image.composite.merge-exposures",
    "green screen": "video.composite.green-screen",
    "clean up video": "video.restore.clean-up",
    "add video chapters": "video.timeline.chapters",
    "freeze frame": "video.timeline.freeze-frame",
    "reverse video": "video.timeline.reverse",
    "slow motion": "video.timeline.slow-motion",
    "flatten 360 video": "video.transform.flatten-360",
    "chroma key": "video.composite.green-screen",
    "boomerang video": "video.timeline.reverse",
    "check file type": "media.probe.file-type",
    "brighten dark photo": "image.enhance.low-light", "low light photo": "image.enhance.low-light",
    "split 3D model": "3d.mesh.split-parts",
    "rebuild 3D model": "3d.mesh.remesh", "retopology": "3d.mesh.remesh",
    "unwrap 3D model": "3d.uv.unwrap", "paint a 3D model": "3d.uv.unwrap",
    "convert a palette": "color.palette.convert-format", "ASE to ACO": "color.palette.convert-format",
    "compress 3D model": "3d.format.compress",
    "optimize 3D model": "3d.format.optimize",
    "SVG to embroidery": "vector.convert.embroidery",
    "pack texture channels": "material.texture.channel-pack",
  })) {
    assert.equal(CWSearch.search(index, query)[0]?.item.id, id, query);
    assert.equal(CWSearch.search(index, query, u => u.status === "working")[0]?.item.id, id, query);
  }
});

test("status filtering never leaks a result from another status", () => {
  const nonWorking = utilities.find(u => u.status !== "working");
  assert.ok(nonWorking, "expected at least one non-working utility in catalog");
  assert.deepEqual(CWSearch.search(index, nonWorking.id, u => u.status === "working"), []);
  assert.deepEqual(CWSearch.search(index, "image.background.remove", u => u.status === "mapped"), []);
});

const SITE = "https://imagine-art.github.io/CreativeWorkshop-for-Agents/";
const read = file => fs.readFileSync(path.join("site", file), "utf8");
const jobFiles = () => fs.readdirSync("site/jobs").map(name => "jobs/" + name);
const pageFiles = () => ["index.html", "reference.html", ...jobFiles()];
const articles = html => new Map([...html.matchAll(/<article id="([^"]+)">([^]*?)<\/article>/g)].map(m => [m[1], m[2]]));
const flags = article => [...article.matchAll(/<li><code>(--[\w-]+)<\/code> ([^<]*)/g)].map(m => [m[1], m[2]]);

test("every job in jobs.yaml has a page made of working utilities", () => {
  const slugs = [...read("jobs.yaml").matchAll(/^ *- slug: (\S+)$/gm)].map(m => m[1]);
  assert.ok(slugs.length >= 20, `only ${slugs.length} jobs`);
  assert.deepEqual(jobFiles().sort(), ["index", ...slugs].map(slug => `jobs/${slug}.html`).sort());
  const runnable = new Set(working.map(u => u.id));
  for (const slug of slugs) {
    const html = read(`jobs/${slug}.html`), ids = [...articles(html).keys()];
    assert.ok(ids.length, `${slug} has no utility`);
    for (const id of ids) {
      assert.ok(runnable.has(id), `${slug} names ${id}`);
      assert.ok(html.includes(`bin/cw run ${id} `), `${slug} has no command for ${id}`);
    }
    assert.ok(read("jobs/index.html").includes(`href="${slug}.html"`), `${slug} is not listed`);
    const lines = [...html.match(/<ul class="say">(.*?)<\/ul>/)[1].matchAll(/<li>(.*?)<\/li>/g)].map(m => m[1]);
    assert.ok(lines.length);
    for (const line of lines) assert.match(line, /^“.+[.?]”$/, `${slug} has a line that is cut short`);
  }
});

test("job pages show the same settings, limits and defaults as the reference", () => {
  const reference = articles(read("reference.html"));
  for (const file of jobFiles()) {
    for (const [id, article] of articles(read(file))) {
      const shown = new Map(flags(article));
      for (const [flag, limits] of flags(reference.get(id))) {
        assert.ok(shown.get(flag)?.startsWith(limits), `${file} ${id} ${flag}`);
      }
      assert.equal(shown.size, flags(reference.get(id)).length, `${file} ${id}`);
    }
  }
  assert.match(read("jobs/remove-image-background.html"), /<code>--feather<\/code> number from 0\.0 to 10\.0 \(default 0\.5\)/);
});

test("the build stops and says why when a job cannot be done today", () => {
  const unfinished = utilities.find(u => u.status !== "working").id;
  const cases = [
    ["image.background.vanish", "photo.png", "does not exist"],
    [unfinished, "photo.png", "does not work yet"],
    ["image.background.remove", "photo.mp3", "takes Image files, not photo.mp3"],
    ["image.background.remove", "photo.png --fether 2", "has no --fether setting"],
    ["image.background.remove", "photo.png --feather 11", "does not accept --feather 11"],
    ["image.format.convert", "photo.png --format bmp", "does not accept --format bmp"],
    ["video.audio.replace", "clip.mp4", "also needs --audio"],
  ];
  const jobs = cases.map(([id, example], i) => ({ slug: "job-" + i, related: [], tools: { [id]: example } }));
  const venv = [".venv/bin/python", ".venv/Scripts/python.exe"].find(file => fs.existsSync(file));
  const before = read("sitemap.xml");
  const { status, stderr } = spawnSync(venv || "python", ["-c",
    "import json, sys; sys.path.insert(0, 'tools'); import build_site; build_site.main(json.loads(sys.argv[1]))",
    JSON.stringify({ Image: jobs })], { encoding: "utf8" });
  assert.equal(status, 1);
  assert.deepEqual(stderr.trim().split(/\r?\n/),
    cases.map(([id, , problem], i) => `site/jobs.yaml: job-${i}: ${id} ${problem}`));
  assert.equal(read("sitemap.xml"), before);
});

test("every page can be told apart in search results and link previews", () => {
  const seen = new Map();
  for (const file of pageFiles()) {
    const html = read(file);
    const [title] = html.match(/(?<=<title>)[^<]+/);
    const [description] = html.match(/(?<=<meta name="description" content=")[^"]+/);
    const [canonical] = html.match(/(?<=<link rel="canonical" href=")[^"]+/);
    assert.equal(canonical, SITE + file.replace(/(^|\/)index\.html$/, "$1"));
    for (const value of [title, description, canonical]) {
      assert.equal(seen.get(value), undefined, `${file} repeats ${seen.get(value)}: ${value}`);
      seen.set(value, file);
    }
    assert.equal(html.match(/<h1[ >]/g).length, 1, file);
    for (const [property, content] of Object.entries({ title, description, url: canonical })) {
      assert.ok(html.includes(`<meta property="og:${property}" content="${content}">`), `${file} og:${property}`);
    }
    assert.match(html, /<meta property="og:image" content="https:/);
    assert.ok(title.length <= 70 && description.length <= 165, `${file} is cut short in results`);
    const theme = `<script src="${file.startsWith("jobs/") ? "../" : ""}theme.js"></script>`;
    assert.ok(html.includes(theme) && html.indexOf(theme) < html.indexOf('rel="stylesheet"'), file);
    assert.equal(html.match(/id="theme"/g)?.length, 1);
    if (file !== "index.html") assert.doesNotMatch(html.replace(theme, ""), /<script|\u2014|\{\{/, file);
  }
});

test("the static catalog, guide links and plain text directory agree", () => {
  const home = read("index.html");
  const info = JSON.parse(home.match(/<script type="application\/ld\+json">([^]*?)<\/script>/)[1]);
  assert.equal(info.url, SITE);
  assert.equal(info.name, "CreativeWorkshop");
  assert.ok(home.includes('id="' + new URL(info["@id"]).hash.slice(1) + '"'));
  assert.match(home, /CreativeWorkshop is a free, open-source toolkit/);
  const directory = read("llms.txt");
  const reference = articles(read("reference.html"));
  assert.ok(directory.includes("(" + SITE + "reference.html)"));
  const guides = jobFiles().filter(file => file !== "jobs/index.html");
  const listed = [...directory.matchAll(/\]\((https:[^)]+\/jobs\/[^)]+)\)/g)].map(m => m[1]);
  assert.deepEqual(listed.sort(), guides.map(file => SITE + file).sort());
  for (const file of guides) {
    const html = read(file);
    assert.ok(html.includes('itemtype="https://schema.org/TechArticle" itemid="' + SITE + file + '"'), file);
    assert.match(html, /<p itemprop="description">[^<]+/);
    for (const id of articles(html).keys()) {
      assert.ok(reference.get(id).includes('href="' + file + '"'), id);
    }
  }
});

test("the sitemap lists exactly the pages that exist", () => {
  const listed = [...read("sitemap.xml").matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => m[1]);
  assert.deepEqual(listed.sort(), pageFiles().map(file => SITE + file.replace(/(^|\/)index\.html$/, "$1")).sort());
});

test("internal links lead to real files and sections", () => {
  for (const file of pageFiles()) {
    for (const [, url] of read(file).matchAll(/ (?:href|src)="([^"]+)"/g)) {
      if (/^https?:/.test(url)) continue;
      const [, target, , anchor] = url.match(/^([^?#]*)(\?[^#]*)?(?:#(.*))?$/);
      let found = target ? path.posix.join(path.posix.dirname(file), target) : file;
      if (found.endsWith("/") || found === ".") found = path.posix.join(found, "index.html");
      assert.ok(fs.existsSync(path.join("site", found)), `${file} links to ${url}`);
      if (anchor) assert.ok(read(found).includes(`id="${anchor}"`), `${file} links to ${url}`);
    }
  }
});

test("the home page and reference link to the jobs without JavaScript", () => {
  const home = read("index.html");
  for (const part of [home.match(/<header[^]*<\/header>/)[0], home.match(/<footer[^]*<\/footer>/)[0], read("reference.html")]) {
    assert.match(part, /<a href="jobs\/">/);
  }
});
