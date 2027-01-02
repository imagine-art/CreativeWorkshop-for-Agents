// The gyroid infill: sin x cos y + sin y cos z + sin z cos x = 0, cut at the height of each layer.
// Kiri:Moto traces this shape on a grid of points and joins the pieces one by one, which takes minutes when the
// infill is dense, and how much it fills is hard to tell. Solved for y, or for x, it is one line per wave.

// How long the lines are for each square millimetre when a wave is 1 mm long, on average over all heights.
const LENGTH = 2.4586;
const STEPS = 24;       // points per wave
const CLOSE = 0.04;     // millimetres

export function gyroid(target) {
    const wave = (LENGTH * target.lineWidth()) / target.density();
    const { min, max } = target.bounds();
    const turn = (2 * Math.PI) / wave;
    const a = Math.sin(target.zValue() * turn), b = Math.cos(target.zValue() * turn);
    const wide = Math.abs(b) >= Math.abs(a);                    // do the lines run along x or along y here?
    const [along, across] = wide ? [max.x - min.x, max.y - min.y] : [max.y - min.y, max.x - min.x];

    for (let n = -1; n <= across / wave + 1; n++) {
        for (const second of [false, true]) {
            const line = [];
            for (let i = 0; i <= Math.ceil((along / wave) * STEPS); i++) {
                const t = (i / STEPS) * 2 * Math.PI;
                const [p, q, r] = wide ? [Math.sin(t), b, -a * Math.cos(t)] : [a, Math.cos(t), -b * Math.sin(t)];
                const lean = wide ? Math.PI / 2 - Math.atan2(q, p) : Math.atan2(p, q);      // both without jumps
                const s = Math.asin(Math.max(-1, Math.min(1, r / Math.hypot(p, q))));
                line.push([t / turn, ((second ? Math.PI - s : s) - lean) / turn + n * wave]);
            }
            target.newline();
            for (const [u, v] of straightened(line)) {
                if (wide) target.emit(min.x + u, min.y + v);
                else target.emit(min.x + v, min.y + u);
            }
        }
    }
    target.newline();
}

// Leaves out the points that the line passes anyway. The file gets a good third smaller.
function straightened(line) {
    const kept = [line[0]];
    for (let from = 0, to = 2; to <= line.length; to++) {
        const [x, y] = line[from], [dx, dy] = to < line.length ? [line[to][0] - x, line[to][1] - y] : [0, 0];
        const strays = to === line.length || line.slice(from + 1, to).some(([u, v]) =>
            Math.abs((u - x) * dy - (v - y) * dx) > CLOSE * Math.hypot(dx, dy));
        if (strays) kept.push(line[(from = to - 1)]);
    }
    return kept;
}
