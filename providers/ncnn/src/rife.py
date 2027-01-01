"""RIFE v4.6 on the CPU: the picture at any moment between two others."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import ncnn
import numpy as np

WORKERS = min(8, os.cpu_count() or 1)
STRIP = 32                     # rows that one worker warps at a time


class MissingModel(Exception):
    pass


def _warp_rows(picture, flow, out, top, end):
    _, height, width = picture.shape
    x = np.arange(width, dtype=np.float32) + flow[0, top:end]
    y = np.arange(top, end, dtype=np.float32)[:, None] + flow[1, top:end]
    left, above = np.floor(x), np.floor(y)
    x -= left
    y -= above
    left, above = left.astype(np.intp), above.astype(np.intp)
    x0, x1 = np.clip(left, 0, width - 1), np.clip(left + 1, 0, width - 1)
    y0, y1 = np.clip(above, 0, height - 1) * width, np.clip(above + 1, 0, height - 1) * width
    corners = y0 + x0, y0 + x1, y1 + x0, y1 + x1
    for channel, made in zip(picture, out):
        a, b, c, d = (np.take(channel.reshape(-1), corner, mode="clip") for corner in corners)
        made[top:end] = (a * (1 - x) + b * x) * (1 - y) + (c * (1 - x) + d * x) * y


def warp(picture, flow, pool):
    """Fetch every pixel from where the flow points, mixing the four around it. Edges repeat outwards."""
    out, height = np.empty(picture.shape, np.float32), picture.shape[1]
    list(pool.map(lambda top: _warp_rows(picture, flow, out, top, min(top + STRIP, height)), range(0, height, STRIP)))
    return out


class Rife:
    def __init__(self):
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "rife-v4.6")
        param, weights = os.path.join(folder, "flownet.param"), os.path.join(folder, "flownet.bin")
        if not (os.path.isfile(param) and os.path.isfile(weights)):
            raise MissingModel("the model is not downloaded yet")
        self.pool = ThreadPoolExecutor(WORKERS)
        pool, self.layers = self.pool, []      # ncnn does not keep the Python layers alive

        class Warp(ncnn.Layer):
            def __init__(self):
                ncnn.Layer.__init__(self)
                self.one_blob_only = False
                self.support_inplace = False

            def forward(self, bottoms, tops, opt):
                made = warp(np.asarray(bottoms[0]), np.asarray(bottoms[1]), pool)
                tops[0].clone_from(ncnn.Mat(made), opt.blob_allocator)
                return -100 if tops[0].empty() else 0

        def make():
            self.layers.append(Warp())
            return self.layers[-1]

        self.net = ncnn.Net()
        self.net.opt.num_threads = WORKERS
        for name in ("use_vulkan_compute", "use_packing_layout", "use_fp16_storage", "use_fp16_arithmetic", "use_fp16_packed"):
            setattr(self.net.opt, name, False)
        self.net.register_custom_layer("rife.Warp", make, lambda layer: None)
        if self.net.load_param(param) or self.net.load_model(weights):
            raise RuntimeError("the model could not be loaded")

    def between(self, first, second, moment):
        """Two RGB pictures and a moment from 0 to 1 between them; returns the picture at that moment."""
        height, width, _ = first.shape
        tall, wide = -(-height // 32) * 32, -(-width // 32) * 32

        def planes(picture):
            values = picture.transpose(2, 0, 1).astype(np.float32) / 255
            return np.ascontiguousarray(np.pad(values, ((0, 0), (0, tall - height), (0, wide - width))))

        arrays = planes(first), planes(second), np.full((1, tall, wide), moment, np.float32)
        # The clones own their memory. Without them ncnn reads arrays that Python has already freed.
        inputs = [ncnn.Mat(array).clone() for array in arrays]
        extractor = self.net.create_extractor()
        for name, value in zip(("in0", "in1", "in2"), inputs):
            extractor.input(name, value)
        failed, made = extractor.extract("out0")
        if failed:
            raise MemoryError("the new picture could not be drawn; there may not be enough memory")
        made = np.array(made)[:, :height, :width].transpose(1, 2, 0)
        return np.clip(made * 255 + 0.5, 0, 255).astype(np.uint8)

    def close(self):
        self.pool.shutdown()
