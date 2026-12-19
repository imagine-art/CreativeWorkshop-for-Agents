const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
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

test("common tasks find the intended utility", () => {
  for (const [query, id] of Object.entries({
    "resize a photo": "image.geometry.resize",
    "turn a video into a GIF": "video.format.to-animation",
    "trace a logo": "image.vectorize.trace",
    "image to svg": "image.vectorize.trace",
    "svg to png": "vector.render.raster",
    "png to jpg": "image.format.convert",
    "extract text from PDF": "document.extract.text",
    "trim video": "video.timeline.trim",
    "remove noise from audio": "audio.restore.denoise",
    "make my podcast louder": "audio.podcast.clean-and-loud",
    "remove background": "image.background.remove",
    "reszie": "image.geometry.resize",
  })) assert.equal(CWSearch.search(index, query)[0]?.item.id, id, query);
});

test("status filtering never leaks a result from another status", () => {
  const nonWorking = utilities.find(u => u.status !== "working");
  assert.ok(nonWorking, "expected at least one non-working utility in catalog");
  assert.deepEqual(CWSearch.search(index, nonWorking.id, u => u.status === "working"), []);
  assert.deepEqual(CWSearch.search(index, "image.background.remove", u => u.status === "mapped"), []);
});
