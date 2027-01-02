// Runs Kiri:Moto's slicer once, without its web page: triangles in, G-code out.
// Takes the place of Kiri:Moto's web worker (src/kiri/run/worker.js), with threads for the part that takes longest.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { gyroid } from "./gyroid.mjs";

const job = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const source = (name) => import(pathToFileURL(path.join(process.env.CW_SOURCE_DIR, "src", name)).href);

globalThis.self = globalThis;
console.log = console.error;                                  // standard output is for the answer alone
await source("add/array.js");
await source("add/class.js");
await source("add/three.js");
const { codec } = await source("kiri/core/codec.js");
const { newWidget } = await source("kiri/core/widget.js");
const { polygons } = await source("geo/polygons.js");
const { FDM } = await source("kiri/mode/fdm/work/init-work.js");
const { fill } = await source("kiri/mode/fdm/work/fill.js");
fill.gyroid = gyroid;

const bytes = fs.readFileSync(job.triangles);
const corners = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
const widget = newWidget("model").setInWorker().loadVertices(corners);
widget.center(false);                                         // also measures the model, which the slicer relies on

let fail;
const failed = new Promise((_, reject) => (fail = reject));
failed.catch(() => {});
process.on("unhandledRejection", fail);                       // the slicer leaves errors in promises that nobody awaits

const threads = Array.from({ length: job.threads ?? Math.min(8, os.availableParallelism()) }, () => {
    const thread = new Worker(new URL("./layers.mjs", import.meta.url), { workerData: corners });
    return thread.on("error", fail).on("message", ({ id, layers, error }) => {
        if (error) fail(new Error(error));
        else waiting.get(id)(codec.decode(layers));
    });
});
const waiting = new Map();
let shadows;

const minions = {
    concurrent: 1,                                            // the same plan on every computer, however many threads
    setPoints() {},                                           // every thread has the model already
    broadcast(command, data) {
        if (command === "cam_shadow_stack") shadows = data.clear ? undefined : data;
    },
    async queueAsync({ cmd, z, t }) {
        if (cmd !== "cam_shadow_z") throw new Error(`unknown work: ${cmd}`);
        return { data: codec.encode(newWidget().computeShadowAtZ(z, t, shadows)) };
    },
    async subtract({ a, b, outA, outB, z, area }) {
        polygons.subtract(a, b, outA, outB, z, area);
    },
    async fill(shapes, angle, spacing, output, shortest, longest) {
        polygons.fillArea(shapes, angle, spacing, output, shortest, longest);
    },
    async clip(slice, areas, lines) {                         // keeps the part of the infill that is inside the walls
        const { Clipper, PolyTree, PolyType, ClipType, PolyFillType } = globalThis.ClipperLib;
        const clipper = new Clipper(), inside = new PolyTree();
        clipper.AddPaths(lines.map((line) => line.map((point) => point.toClipper())), PolyType.ptSubject, false);
        clipper.AddPaths(polygons.toClipper(areas), PolyType.ptClip, true);
        if (!clipper.Execute(ClipType.ctIntersection, inside, PolyFillType.pftNonZero, PolyFillType.pftEvenOdd)) return;
        for (const node of inside.m_AllPolys) {
            const line = polygons.fromClipperNode(node, slice.z);
            for (const top of slice.tops) {
                if (line.isInside(top.poly)) top.fill_sparse.push(line);
            }
        }
    },
    async sliceZ(heights, _, { each, ...options }) {
        // Neighbouring layers take about equally long, so they are dealt out like cards.
        const hands = threads.map((_, i) => heights.filter((_, n) => n % threads.length === i));
        await Promise.all(hands.map((hand, i) => hand.length && new Promise((resolve) => {
            const id = waiting.size;
            waiting.set(id, resolve);
            threads[i].postMessage({ id, heights: hand, options: codec.toCodable(options) });
        }).then((layers) => layers.forEach(each))));
    },
};

const settings = { mode: "FDM", render: false, controller: { threaded: true }, filter: {}, device: job.device, process: job.process };
globalThis.kiri_worker = { minions, cache: { model: widget }, current: {} };

await Promise.race([failed, new Promise((done) => {
    FDM.slice(settings, widget, () => {}, (error) => (error ? fail(new Error(error)) : done()));
})]);
const layers = widget.slices?.filter((slice) => slice.tops?.length) ?? [];
// Parts thinner than the nozzle have an outline but no line in it.
const empty = (top) => !top.shells?.length && !top.fill_lines?.length;
const printed = layers.some((layer) => !layer.tops.every(empty));
if (!printed) {
    process.stdout.write(JSON.stringify({ printed }));
    process.exit(0);
}
await FDM.prepare([widget], settings, () => {});
const print = globalThis.kiri_worker.current.print;

// A tip leaves a sliver in a layer here and there. A thin part is missing from many layers in a row.
let lost = 0, row = 0;
for (const layer of layers) {
    row = layer.tops.some(empty) ? row + 1 : 0;
    lost = Math.max(lost, row);
}

const file = fs.openSync(job.output, "w");
FDM.export(print, (lines) => lines && fs.writeSync(file, lines + "\n"), () => {});
fs.closeSync(file);
process.stdout.write(JSON.stringify({
    printed, layers: print.output.length, seconds: print.time, filament: print.distance,
    lost,
    supported: widget.slices.some((slice) => slice.supports?.length),
}));
process.exit(0);
