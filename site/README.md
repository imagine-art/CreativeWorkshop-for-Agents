# Utility catalog

Run these commands from the repository root. The first command prepares the engine with [uv](https://github.com/astral-sh/uv).

```bash
bin/cw --help
.venv/bin/python tools/build_site.py
node --test tests/site.test.js
python3 -m http.server 8765 --directory site
```

Open [the catalog](http://localhost:8765/) or the [CLI reference](http://localhost:8765/reference.html).
On Windows use `bin\cw.cmd` and `.venv\Scripts\python.exe`.

- `tools/build_site.py` combines research, provider bindings, contracts and recipes. It generates the search data, CLI reference, README statistics and `sitemap.xml`. Edit the sources instead of the generated files. Each job in `jobs.yaml` becomes a page in `jobs/`, and the build stops when a job names something that does not work today. Use `titles.yaml` for catalog labels when the generated title reads poorly.
- `search.js` ranks queries in the browser. An exact utility ID opens one result, so you can share a link such as [resize](https://imagine-art.github.io/CreativeWorkshop-for-Agents/?q=image.geometry.resize).
- `app.js` handles filtering and commands. The static reference uses `reference.template` and works without JavaScript.

The [website workflow](../.github/workflows/pages.yml) tests changes on pull requests and publishes from `main` to GitHub Pages.

To run the browser checks locally, keep the preview server on port 8765 and run the following in a second terminal with Chrome installed.

```bash
npm install --prefix . --no-save --no-package-lock --ignore-scripts playwright-core@1.60.0
node tests/site.browser.js
```
