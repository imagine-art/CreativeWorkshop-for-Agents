"""Diagnostic charts of display RGB samples. Plot only picture pixels, never preview padding."""
from collections import Counter
import math

WIDTH, HEIGHT = 1472, 800
PANEL = 448
LEFT = (32, 512, 992)
TOP, BOTTOM = 92, 472
INK = (14, 20, 28)
GRID = (42, 57, 70)
WHITE = (218, 234, 237)
COLORS = ((255, 104, 100), (95, 231, 173), (103, 169, 255))


def components(r, g, b):
    # Full-range Rec. 709 coefficients applied to nonlinear display values.
    y = (2126 * r + 7152 * g + 722 * b) / 10000
    return round(y), round(127.5 + (b-y)/1.8556), round(127.5 + (r-y)/1.5748)


def distributions(rgb, width):
    traces = [Counter() for _ in range(5)]
    for i in range(0, len(rgb), 3):
        x = i // 3 % width
        r, g, b = rgb[i:i+3]
        y, cb, cr = components(r, g, b)
        for trace, level in zip(traces, (r, g, b, y)):
            trace[x, 255-level] += 1
        traces[4][cb, 255-cr] += 1
    return traces


def chart(rgb, width, height):
    canvas = bytearray(bytes(INK) * (WIDTH * HEIGHT))

    def pixel(x, y, color):
        offset = 3 * (y * WIDTH + x)
        canvas[offset:offset+3] = bytes(color)

    def line(x, y, data):
        offset = 3 * (y * WIDTH + x)
        canvas[offset:offset+len(data)] = data

    for row in range(height):
        offset = 3 * width * row
        line(LEFT[0]+(PANEL-width)//2, TOP+(256-height)//2+row, rgb[offset:offset+3*width])
    traces = distributions(rgb, width)
    for index, trace in enumerate(traces):
        left = LEFT[index] if index < 3 else LEFT[index-2]
        top = BOTTOM if index < 3 else TOP
        vector = index == 4
        if vector:
            left += (PANEL-256)//2
            for i in range(256):
                pixel(left+i, top+127, GRID)
                pixel(left+128, top+i, GRID)
            for radius in (32, 64, 96, 126):
                for i in range(720):
                    angle = i * math.pi / 360
                    pixel(left+128+round(radius*math.cos(angle)), top+127+round(radius*math.sin(angle)), GRID)
        else:
            for i in (0, 64, 128, 192, 255):
                line(left, top+i, bytes(GRID)*PANEL)
            for x in range(0, PANEL, 56):
                for y in range(0, 256, 4):
                    pixel(left+x, top+y, GRID)
        ink = COLORS[index] if index<3 else WHITE
        for (x, y), count in trace.items():
            strength = min(1, .42 + .08 * math.log2(count))
            color = tuple(round(v * strength) for v in ink)
            if vector:
                pixel(left+x, top+y, color)
            else:
                for col in range(x*PANEL//width, (x+1)*PANEL//width):
                    pixel(left+col, top+y, color)
    return canvas


def titles(at):
    labels = [(32, 20, "FRAME   /   "+format(at, ".3f")+" s", WHITE),
              (512, 20, "LUMA   /   709", WHITE), (992, 20, "CHROMA   /   Cb  Cr", WHITE)]
    labels.extend((x, 405, label, tint) for x, label, tint in zip(LEFT, ("RED", "GREEN", "BLUE"), COLORS))
    labels.extend((x, top-28, "255", WHITE) for x, top in [(512, TOP), *((x, BOTTOM) for x in LEFT)])
    labels.extend((x, top+261, "0", WHITE) for x, top in [(512, TOP), *((x, BOTTOM) for x in LEFT)])
    labels.extend([(992, 211, "-Cb", WHITE), (1380, 211, "+Cb", WHITE),
                   (1196, 62, "+Cr", WHITE), (1196, 351, "-Cr", WHITE)])
    return ",".join(f"drawtext=fontfile=label.ttf:text='{label}':x={x}:y={y}:fontsize={size}:fontcolor=0x{bytes(color).hex()}"
                    for x, y, label, color in labels for size in [22 if y in (20, 405) else 15])
