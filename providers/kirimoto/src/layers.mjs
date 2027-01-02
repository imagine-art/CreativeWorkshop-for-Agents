// One thread of the slicer: cuts the model at the heights it is given and lays the walls of those layers.
// The same work as `sliceZ` in Kiri:Moto's src/kiri/run/minion.js, which also loads its milling code.
import path from "node:path";
import { pathToFileURL } from "node:url";
import { parentPort, workerData } from "node:worker_threads";

const source = (name) => import(pathToFileURL(path.join(process.env.CW_SOURCE_DIR, "src", name)).href);

globalThis.self = globalThis;
console.log = console.error;
await source("add/array.js");
await source("add/class.js");
await source("add/three.js");
const { codec } = await source("kiri/core/codec.js");
const { newPoint } = await source("geo/point.js");
const { sliceZ } = await source("geo/slicer.js");
await source("kiri/mode/fdm/work/post.js");

const points = [];
for (let i = 0; i < workerData.length; i += 3) {
    points.push(newPoint(workerData[i], workerData[i + 1], workerData[i + 2]).round(3));
}

parentPort.on("message", async ({ id, heights, options }) => {
    try {
        const layers = [];
        await sliceZ(heights, points, { ...options, each: (layer) => layers.push(layer) });
        for (const layer of layers) delete layer.lines;       // drawn on screen only, and cannot be sent
        parentPort.postMessage({ id, layers: codec.encode(layers) });
    } catch (error) {
        parentPort.postMessage({ id, error: String(error?.message ?? error) });
    }
});
