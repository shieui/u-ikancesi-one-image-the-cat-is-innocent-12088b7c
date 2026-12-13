#!/usr/bin/env python3
"""One Image: The Cat Is Innocent.

A prim orange cat sits with its eyes serenely shut and a crooked
halo, paws neatly together -- except one front paw is dipped in
bright blue paint, and a trail of blue pawprints leads straight
from a tipped-over paint can to that paw. It saw nothing.

The picture is drawn from scratch at run time with nothing but the
Python standard library: a tiny scanline rasteriser paints flat
shapes at twice the final size, the result is box-downsampled for
smooth edges, and a minimal PNG encoder writes /output/entry.png
(1024x1024, well under the gate's 1 MiB cap).
"""
import math
import os
import struct
import zlib

SIZE = 1024          # final picture is SIZE x SIZE pixels
SS = 2               # supersample factor while drawing
W = H = SIZE * SS    # canvas size in device pixels

# palette (r, g, b)
WALL = (250, 238, 214)
SKIRTING = (255, 250, 238)
FLOOR = (222, 196, 160)
FLOOR_LINE = (203, 172, 132)
RUG = (238, 214, 178)
RUG_RING = (222, 188, 146)
ORANGE = (244, 141, 52)
ORANGE_DARK = (214, 104, 32)
CREAM = (255, 243, 222)
PINK = (244, 138, 150)
BLUSH = (250, 178, 148)
INK = (58, 40, 34)
WHITE = (255, 255, 255)
BLUE = (28, 110, 235)
BLUE_DARK = (18, 80, 190)
BLUE_LIGHT = (110, 175, 255)
GOLD = (250, 197, 66)
GOLD_LIGHT = (255, 226, 140)
CAN = (196, 202, 210)
CAN_LIGHT = (225, 230, 236)
CAN_DARK = (140, 148, 160)
CAN_MOUTH = (90, 96, 108)


class Canvas:
    """An RGB pixel buffer with flat-shape scanline painting.

    All public coordinates are in final-picture units; the canvas
    scales them by SS internally, so the scene code reads in the
    same 1024x1024 space the judge sees.
    """

    def __init__(self, width, height, background):
        self.width = width
        self.height = height
        self.pixels = bytearray(bytes(background) * (width * height))

    def span(self, y, x0, x1, colour):
        """Fill one horizontal run of device pixels on row y."""
        if y < 0 or y >= self.height:
            return
        x0 = max(0, x0)
        x1 = min(self.width - 1, x1)
        if x1 < x0:
            return
        start = (y * self.width + x0) * 3
        self.pixels[start:start + (x1 - x0 + 1) * 3] = (
            bytes(colour) * (x1 - x0 + 1))

    def rect(self, x0, y0, x1, y1, colour):
        for y in range(round(y0 * SS), round(y1 * SS)):
            self.span(y, round(x0 * SS), round(x1 * SS) - 1, colour)

    def ellipse(self, cx, cy, rx, ry, colour):
        """Filled ellipse, one computed span per row."""
        cy_px, ry_px = cy * SS, ry * SS
        for y in range(math.ceil(cy_px - ry_px),
                       math.floor(cy_px + ry_px) + 1):
            t = (y - cy_px) / ry_px
            if abs(t) > 1.0:
                continue
            half = rx * SS * math.sqrt(1.0 - t * t)
            self.span(y, round(cx * SS - half),
                      round(cx * SS + half), colour)

    def ring(self, cx, cy, rx, ry, width, colour):
        """Ellipse outline: outer spans minus the inner ellipse."""
        cy_px, ry_px = cy * SS, ry * SS
        inner_rx, inner_ry = (rx - width) * SS, (ry - width) * SS
        for y in range(math.ceil(cy_px - ry_px),
                       math.floor(cy_px + ry_px) + 1):
            t = (y - cy_px) / ry_px
            if abs(t) > 1.0:
                continue
            half = rx * SS * math.sqrt(1.0 - t * t)
            left, right = round(cx * SS - half), round(cx * SS + half)
            dy = y - cy_px
            if abs(dy) < inner_ry:
                inner_half = inner_rx * math.sqrt(
                    1.0 - (dy / inner_ry) ** 2)
                self.span(y, left, round(cx * SS - inner_half), colour)
                self.span(y, round(cx * SS + inner_half), right, colour)
            else:
                self.span(y, left, right, colour)

    def polygon(self, points, colour):
        """Filled polygon by scanline edge intersections."""
        pts = [(x * SS, y * SS) for x, y in points]
        top = math.ceil(min(p[1] for p in pts))
        bottom = math.floor(max(p[1] for p in pts))
        for y in range(top, bottom + 1):
            crossings = []
            for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                if ay == by:
                    continue
                if min(ay, by) <= y < max(ay, by):
                    crossings.append(ax + (y - ay) * (bx - ax) / (by - ay))
            crossings.sort()
            for i in range(0, len(crossings) - 1, 2):
                self.span(y, round(crossings[i]),
                          round(crossings[i + 1]), colour)

    def dot(self, cx, cy, radius, colour):
        self.ellipse(cx, cy, radius, radius, colour)

    def line(self, x0, y0, x1, y1, width, colour):
        """Thick line as a chain of overlapping round dots."""
        length = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(length * SS))
        for i in range(steps + 1):
            t = i / steps
            self.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t,
                      width / 2.0, colour)

    def arc(self, cx, cy, rx, ry, start_deg, end_deg, width, colour):
        """Elliptical arc; 0 degrees is east, angles run clockwise
        (screen coordinates, y down), so 0..180 sweeps the bottom."""
        sweep = math.radians(abs(end_deg - start_deg))
        steps = max(8, int(sweep * max(rx, ry) * SS))
        for i in range(steps + 1):
            a = math.radians(start_deg
                             + (end_deg - start_deg) * i / steps)
            self.dot(cx + rx * math.cos(a), cy + ry * math.sin(a),
                      width / 2.0, colour)

    def _rounded_row(self, y, x0, x1, y0, y1, radius):
        """Left/right edges of a rounded rect on device row y."""
        inset = 0.0
        for edge in (y0 * SS + radius * SS, y1 * SS - radius * SS):
            dy = abs(y - edge)
            if dy < radius * SS and (
                    (edge < (y0 + y1) * SS / 2 and y < edge)
                    or (edge > (y0 + y1) * SS / 2 and y > edge)):
                inset = radius * SS - math.sqrt(
                    (radius * SS) ** 2 - dy ** 2)
        return round(x0 * SS + inset), round(x1 * SS - inset)

    def rounded_rect(self, x0, y0, x1, y1, radius, colour):
        for y in range(round(y0 * SS), round(y1 * SS)):
            left, right = self._rounded_row(y, x0, x1, y0, y1, radius)
            self.span(y, left, right, colour)

    def rounded_outline(self, x0, y0, x1, y1, radius, width, colour):
        """Outline as outer spans minus an inset rounded rect, so
        the band follows the corner curve instead of flattening it."""
        for y in range(round(y0 * SS), round(y1 * SS)):
            left, right = self._rounded_row(y, x0, x1, y0, y1, radius)
            if (y0 + width) * SS <= y < (y1 - width) * SS:
                inner_left, inner_right = self._rounded_row(
                    y, x0 + width, x1 - width, y0 + width, y1 - width,
                    max(0.0, radius - width))
                self.span(y, left, inner_left - 1, colour)
                self.span(y, inner_right + 1, right, colour)
            else:
                self.span(y, left, right, colour)

    def rotated_ellipse(self, cx, cy, rx, ry, angle_deg, colour,
                        inner=None):
        """Ellipse (or ring, when inner=(rx, ry) is given) whose
        major axis is tilted angle_deg up from horizontal."""
        a = math.radians(angle_deg)
        cos_a, sin_a = math.cos(a), math.sin(a)
        reach = math.hypot(rx, ry) + 2
        for py in range(round((cy - reach) * SS),
                        round((cy + reach) * SS)):
            dy = py / SS - cy
            run_start = None
            for px in range(round((cx - reach) * SS),
                            round((cx + reach) * SS) + 1):
                dx = px / SS - cx
                local_x = dx * cos_a - dy * sin_a
                local_y = dx * sin_a + dy * cos_a
                inside = (local_x / rx) ** 2 + (local_y / ry) ** 2 <= 1.0
                if inside and inner is not None:
                    inside = ((local_x / inner[0]) ** 2
                              + (local_y / inner[1]) ** 2 > 1.0)
                if inside and run_start is None:
                    run_start = px
                elif not inside and run_start is not None:
                    self.span(py, run_start, px - 1, colour)
                    run_start = None
            if run_start is not None:
                self.span(py, run_start,
                          round((cx + reach) * SS), colour)


def pawprint(canvas, cx, cy, size, angle_deg):
    """One blue pawprint: a main pad plus four toe beans.

    angle_deg says how far the print is turned from toes-up;
    around 90 the toes point left, the way the cat walked --
    away from the paint can and toward its sitting spot.
    """
    a = math.radians(angle_deg)
    cos_a, sin_a = math.cos(a), math.sin(a)
    beans = [(0.0, 0.34, 0.54, 0.44),
             (-0.66, -0.30, 0.21, 0.29), (-0.24, -0.56, 0.21, 0.29),
             (0.24, -0.56, 0.21, 0.29), (0.66, -0.30, 0.21, 0.29)]
    for dx, dy, rx, ry in beans:
        world_x = cx + (dx * cos_a + dy * sin_a) * size
        world_y = cy + (-dx * sin_a + dy * cos_a) * size
        canvas.rotated_ellipse(world_x, world_y, rx * size, ry * size,
                               angle_deg, BLUE)


def paint_scene():
    """Draw the whole picture and return the finished canvas."""
    c = Canvas(W, H, WALL)
    cx = 345  # the cat's centre line; the evidence sits to its right

    # --- the room: floor, skirting board, rug ---------------------
    c.rect(0, 700, SIZE, SIZE, FLOOR)
    c.rect(0, 682, SIZE, 706, SKIRTING)
    for y in range(770, SIZE, 64):
        c.line(0, y, SIZE, y, 4, FLOOR_LINE)
    c.ellipse(355, 895, 285, 95, RUG)
    c.ring(355, 895, 250, 73, 6, RUG_RING)

    # --- the evidence: a tipped paint can and its puddle ----------
    c.ellipse(785, 896, 180, 58, BLUE)
    c.ellipse(765, 890, 125, 38, BLUE_DARK)
    c.ellipse(745, 883, 70, 21, BLUE)
    for drop_x, drop_y, r in [(592, 885, 14), (935, 845, 13),
                              (905, 952, 10)]:
        c.ellipse(drop_x, drop_y, r, r // 2, BLUE)
    # can body lying on its side, mouth facing the puddle
    c.polygon([(760, 735), (955, 700), (975, 855), (785, 890)], CAN)
    c.polygon([(760, 735), (955, 700), (963, 762), (770, 798)],
              CAN_LIGHT)
    c.polygon([(822, 722), (900, 708), (912, 868), (838, 880)], BLUE)
    c.polygon([(838, 748), (888, 739), (894, 800), (846, 808)],
              BLUE_LIGHT)
    c.ellipse(762, 813, 44, 85, CAN_DARK)     # rim of the open mouth
    c.ellipse(762, 813, 30, 69, CAN_MOUTH)    # shadow inside
    c.ellipse(764, 822, 24, 50, BLUE)         # paint still in the can
    c.ellipse(764, 818, 16, 26, BLUE_LIGHT)
    c.polygon([(745, 855), (782, 862), (790, 920), (738, 918)], BLUE)
    # a wet highlight along the puddle's near edge
    c.arc(785, 896, 150, 44, 25, 130, 7, BLUE_LIGHT)

    # --- the cat: prim, upright, blameless ------------------------
    c.ellipse(cx, 687, 175, 217, ORANGE)          # sitting-pear body
    c.ellipse(cx, 700, 70, 155, CREAM)            # chest bib
    c.ellipse(cx - 130, 802, 75, 102, ORANGE)     # haunches
    c.ellipse(cx + 130, 802, 75, 102, ORANGE)
    for foot_x in (cx - 150, cx + 150):           # proper back feet
        c.ellipse(foot_x, 892, 62, 30, ORANGE)
        for toe in (-32, 0, 32):
            c.line(foot_x + toe, 872, foot_x + toe, 896, 5,
                   ORANGE_DARK)
    # tail wrapped neatly around the base, stripes across it
    c.arc(cx, 838, 228, 133, 18, 162, 50, ORANGE_DARK)
    c.arc(cx, 838, 228, 133, 18, 162, 36, ORANGE)
    for ang in (55, 82, 110, 138):
        a = math.radians(ang)
        x, y = cx + 206 * math.cos(a), 838 + 114 * math.sin(a)
        c.line(x - 9 * math.cos(a), y - 9 * math.sin(a),
               x + 9 * math.cos(a), y + 9 * math.sin(a), 11,
               ORANGE_DARK)
    # front legs straight down, paws together, outlined to read
    # against the chest; the right paw is dipped in blue paint --
    # paw only, not a boot, with one splash climbing the leg
    for leg_x in (cx - 90, cx + 10):
        c.rounded_rect(leg_x, 632, leg_x + 80, 908, 38, ORANGE)
        c.rounded_outline(leg_x, 632, leg_x + 80, 908, 38, 6,
                          ORANGE_DARK)
    c.rounded_rect(cx + 10, 828, cx + 90, 908, 36, BLUE)
    c.rect(cx + 10, 828, cx + 90, 868, BLUE)
    c.ellipse(cx + 50, 832, 40, 20, BLUE)         # uneven paint line
    c.ellipse(cx + 33, 821, 11, 17, BLUE)         # the splash
    c.rounded_outline(cx + 10, 632, cx + 90, 908, 38, 6, ORANGE_DARK)
    for toe in (-62, -38):                        # clean paw toes
        c.line(cx + toe, 864, cx + toe, 900, 5, ORANGE_DARK)
    for toe in (38, 62):                          # guilty paw toes
        c.line(cx + toe, 864, cx + toe, 900, 5, BLUE_DARK)
    c.ellipse(cx + 53, 914, 45, 14, BLUE)         # fresh smudge

    # head, ears, and a face that has seen nothing at all
    hy = 385
    c.ellipse(cx, hy, 185, 165, ORANGE)
    c.polygon([(cx - 168, hy - 95), (cx - 150, hy - 265),
               (cx - 28, hy - 150)], ORANGE)
    c.polygon([(cx + 168, hy - 95), (cx + 150, hy - 265),
               (cx + 28, hy - 150)], ORANGE)
    c.polygon([(cx - 138, hy - 118), (cx - 128, hy - 218),
               (cx - 58, hy - 148)], PINK)
    c.polygon([(cx + 138, hy - 118), (cx + 128, hy - 218),
               (cx + 58, hy - 148)], PINK)
    for dx, length in [(-62, 52), (0, 66), (62, 52)]:   # forehead
        c.line(cx + dx, hy - 158, cx + dx, hy - 158 + length, 13,
               ORANGE_DARK)
    for sgn in (-1, 1):                                  # cheeks
        for dy in (-6, 34):
            c.line(cx + sgn * 178, hy + dy, cx + sgn * 128,
                   hy + dy + 12, 10, ORANGE_DARK)
    c.ellipse(cx, hy + 98, 105, 60, CREAM)               # muzzle
    for sgn in (-1, 1):                                  # blush
        c.ellipse(cx + sgn * 128, hy + 72, 34, 20, BLUSH)
    for sgn in (-1, 1):                                  # shut eyes
        c.arc(cx + sgn * 82, hy - 12, 42, 40, 15, 165, 11, INK)
    c.polygon([(cx - 17, hy + 66), (cx + 17, hy + 66),
               (cx, hy + 88)], PINK)                    # nose
    c.arc(cx - 18, hy + 98, 18, 20, 20, 150, 7, INK)     # mouth
    c.arc(cx + 18, hy + 98, 18, 20, 30, 160, 7, INK)
    for sgn in (-1, 1):                                  # whiskers
        for dy, tilt in [(58, -14), (84, 0), (110, 14)]:
            c.line(cx + sgn * 78, hy + dy, cx + sgn * 205,
                   hy + dy + tilt, 6, WHITE)

    # crooked halo, tilted just enough to be suspicious
    c.rotated_ellipse(cx - 5, 103, 192, 37, 9, GOLD,
                      inner=(175, 20))
    c.rotated_ellipse(cx - 5, 103, 186, 31, 9, GOLD_LIGHT,
                      inner=(180, 25))

    # --- the trail: prints marching from puddle to paw ------------
    # Drawn last, in the foreground, big enough to read at
    # thumbnail size. Case closed.
    for print_x, print_y, size, angle in [(598, 938, 38, 72),
                                          (518, 898, 41, 104),
                                          (448, 948, 44, 78)]:
        pawprint(c, print_x, print_y, size, angle)
    return c


def downsample(canvas):
    """Box-average the supersampled canvas to SIZE x SIZE rows."""
    rows = []
    src, width = canvas.pixels, canvas.width
    for y in range(SIZE):
        row = bytearray(SIZE * 3)
        top = (2 * y) * width * 3
        bottom = (2 * y + 1) * width * 3
        for x in range(SIZE):
            i = top + 6 * x
            j = bottom + 6 * x
            for ch in range(3):
                row[3 * x + ch] = (src[i + ch] + src[i + 3 + ch]
                                   + src[j + ch]
                                   + src[j + 3 + ch] + 2) // 4
        rows.append(bytes(row))
    return rows


def png_bytes(rows):
    """Encode RGB rows as a PNG using only zlib and struct."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)
                              & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def main():
    data = png_bytes(downsample(paint_scene()))
    if len(data) > 1024 * 1024:
        raise ValueError("picture exceeds the 1 MiB gate")
    os.makedirs("/output", exist_ok=True)
    # Write via a temp file in the same directory, then rename, so
    # /output/entry.png is never seen half-written.
    tmp_path = os.path.join("/output", ".entry.png.tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(data)
    os.replace(tmp_path, os.path.join("/output", "entry.png"))


if __name__ == "__main__":
    main()
