const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { utilities } = require("../site/data/utilities.json");

async function check() {
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(10000);
    const errors = [];
    page.on("pageerror", error => errors.push(error));
    await page.route("https://**/*", route => route.abort());
    await page.goto("http://127.0.0.1:8765/");
    await page.click("#browse");
    await page.waitForSelector("summary");
    while (await page.isVisible("#more")) await page.click("#more");
    const ids = await page.locator("details").evaluateAll(rows => rows.map(row => row.dataset.id));
    assert.deepEqual(ids.sort(), utilities.map(item => item.id).sort());

    await page.setViewportSize({ width: 375, height: 800 });
    await page.click('[data-status="working"]');
    await page.selectOption("#task", "edit");
    await page.selectOption("#domain", "video");
    await page.reload();
    await page.waitForSelector("summary");
    assert.equal(await page.inputValue("#domain"), "video");
    assert.equal(await page.inputValue("#task"), "edit");
    assert.equal(await page.getAttribute('[data-status="working"]', "aria-pressed"), "true");

    await page.click("#clear-filters");
    assert.equal(await page.evaluate(() => document.activeElement.id), "q");
    await page.keyboard.type("image.geometry.resize");
    await page.waitForSelector("details[open] pre");
    assert.equal(await page.locator("details").count(), 1);
    await page.click('[data-mode="local"]');
    assert.match(await page.textContent("pre"), /run image\.geometry\.resize photo\.png/);
    for (const width of [320, 390, 740, 741, 1024, 1440]) {
      await page.setViewportSize({ width, height: 850 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
    for (const [id, file] of Object.entries({
      "document.convert.markdown-to-pdf": "article.md",
      "document.convert.html-to-pdf": "page.html",
      "document.convert.office-format": "sheet.xlsx",
      "image.animated.optimize": "animation.gif",
      "image.animated.extract-frames": "animation.gif",
    })) {
      await page.fill("#q", id);
      const code = await page.textContent(`details[data-id="${id}"][open] pre`);
      assert.ok(code.endsWith(`run ${id} ${file}`), code);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

check().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
