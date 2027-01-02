// Lets Node load Kiri:Moto's slicing code without its web page.
// Kiri:Moto bundles three.js and a script sandbox with webpack, and draws its models on screen. Slicing needs
// three.js for boxes and matrices only, so the single file of its core stands in, and the rest is left out.
import { registerHooks } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const files = process.env.CW_FILES_DIR;
const real = (name) => pathToFileURL(path.join(files, name)).href;

const replaced = {
    "src/ext/three.js": `
        import * as core from ${JSON.stringify(real("three.core.js"))};
        export const THREE = { ...core };
        export const SVGLoader = {}, BufferGeometryUtils = {}, LineMaterial = class {}, Line2 = class {};
        export const LineGeometry = class {}, LineSegments2 = class {}, LineSegmentsGeometry = class {}, MeshBVHLib = {};`,
    "src/ext/earcut.js": `export { default } from ${JSON.stringify(real("earcut.js"))};`,
    "src/mesh/tool.js": "export const tool = class {};",
    "src/mesh/util.js": "export const util = {};",
    // Fills in the {words} of start and end codes. The adapter fills those in itself, so nothing is left to run.
    "src/moto/quickjs.js": "export async function createVM() { return { eval() {}, setContext() {}, dispose() {} }; }",
};

registerHooks({
    load(url, context, next) {
        const name = Object.keys(replaced).find((end) => url.endsWith("/" + end));
        return name
            ? { format: "module", source: replaced[name], shortCircuit: true }
            : next(url, url.endsWith(".js") ? { ...context, format: "module" } : context);
    },
    resolve(specifier, context, next) {
        try {
            return next(specifier, context);
        } catch (error) {                          // the bundled files do not exist in the source
            const url = new URL(specifier, context.parentURL).href;
            if (Object.keys(replaced).some((end) => url.endsWith("/" + end))) {
                return { url, format: "module", shortCircuit: true };
            }
            throw error;
        }
    },
});
