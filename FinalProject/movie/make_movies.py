"""
The two explainer movies for Chris the Mari-Anne-ette, drawn frame by frame (same style as
the Imp-anne-etrable Safe CNN movie).

    python movie/make_movies.py system          -> movie/system_explainer.mp4       (~1 min, silent, captions)
    python movie/make_movies.py transformer     -> movie/transformer_explainer.mp4  (~3 min, add voice-over)
    python movie/make_movies.py transformer --scene 6    -> just scene 6, quick to check
    python movie/make_movies.py both --stills            -> one PNG per scene in movie/stills/

Needs Pillow, numpy and ffmpeg. The numbers on screen are real: data/llm_data.json and
data/system_data.json were recorded from Chris's model (Qwen2.5-1.5B on the UNO Q): the
tokens and their IDs, the top-5 probabilities for every token of a real plan, the prompt
length, the speed, and a real command with its real reply. The attention lines and the
embedding colors are illustrations (llama.cpp doesn't expose those) and are labeled so.
voiceover_script.md has the narration for the transformer movie.
"""
import argparse
import json
import math
import subprocess
import textwrap
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
LLM = json.load(open(HERE / "data" / "llm_data.json"))
SYS = json.load(open(HERE / "data" / "system_data.json"))
WAVE = LLM["wave your right arm and look happy"]

W, H = 1280, 720
FPS = 30
FADE = 0.35
BG = (247, 246, 242)
INK, MUTED, LINE = (29, 29, 31), (110, 110, 118), (214, 210, 202)
RED, BLUE, GREEN, GOLD = (192, 57, 43), (46, 111, 183), (34, 139, 84), (201, 154, 6)
PURPLE = (111, 66, 193)
PANEL = (255, 255, 255)
SF = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
WEIGHTS = {"regular": 400, "medium": 510, "semibold": 590, "bold": 700, "heavy": 860}


@lru_cache(maxsize=None)
def font(size, weight="regular", mono=False):
    try:
        f = ImageFont.truetype(MONO if mono else SF, size)
        if not mono:
            f.set_variation_by_axes([100, min(96, max(17, size)), 400, WEIGHTS[weight]])
        return f
    except (OSError, ValueError):
        try:
            return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
        except OSError:
            return ImageFont.load_default(size)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


@lru_cache(maxsize=None)
def shadow(w, h):
    pad = 24
    im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([pad, pad + 4, pad + w, pad + h + 4], 10, fill=(0, 0, 0, 34))
    return im.filter(ImageFilter.GaussianBlur(9))


class Frame:
    """One video frame. Drawing goes into layers; f.at(t0) starts a layer that fades in at t0."""

    def __init__(self, t, dur):
        self.t, self.dur = t, dur
        self.layers = []
        self._layer(1.0)

    def _layer(self, alpha):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.layers.append((img, alpha))
        self.img, self.d = img, ImageDraw.Draw(img)

    def at(self, start, fade=0.45):
        if self.t < start:
            return False
        self._layer(ease((self.t - start) / fade))
        return True

    def solid(self):
        self._layer(1.0)

    def p(self, start, length):
        return ease((self.t - start) / length)

    def text(self, xy, s, size=28, color=INK, weight="regular", anchor="la", mono=False):
        self.d.text(xy, s, font=font(size, weight, mono), fill=color, anchor=anchor)

    def width(self, s, size, weight="regular", mono=False):
        return font(size, weight, mono).getlength(s)

    def para(self, xy, s, size=22, color=MUTED, width=60, gap=1.35, weight="regular", anchor="la"):
        x, y = xy
        for i, line in enumerate(textwrap.wrap(s, width)):
            self.text((x, y + i * size * gap), line, size, color, weight, anchor)

    def heading(self, title, sub=None):
        self.text((64, 92), title, 44, INK, "bold")
        if sub:
            self.text((66, 152), sub, 24, MUTED)

    def panel(self, box, fill=PANEL, radius=14, outline=LINE, width=1):
        x0, y0, x1, y1 = [int(v) for v in box]
        self.img.alpha_composite(shadow(x1 - x0, y1 - y0), (x0 - 24, y0 - 24))
        self.d.rounded_rectangle([x0, y0, x1, y1], radius, fill=fill, outline=outline, width=width)

    def arrow(self, a, b, color=MUTED, width=3, head=13):
        a, b = np.array(a, float), np.array(b, float)
        v = (b - a) / (np.linalg.norm(b - a) + 1e-6)
        n = np.array([-v[1], v[0]])
        self.d.line([tuple(a), tuple(b - v * head * 0.8)], fill=color, width=width)
        self.d.polygon([tuple(b), tuple(b - head * v + head * 0.5 * n), tuple(b - head * v - head * 0.5 * n)], fill=color)

    def pill(self, center, s, color=RED, size=22, fg=(255, 255, 255)):
        w = self.width(s, size, "semibold") + 30
        x, y = center
        hh = size * 0.85
        self.d.rounded_rectangle([x - w / 2, y - hh, x + w / 2, y + hh], int(hh), fill=color)
        self.text((x, y), s, size, fg, "semibold", "mm")

    def chip(self, x, y, s, size=24, fill=PANEL, outline=LINE, color=INK, mono=True, pad=12):
        """A token chip with its left edge at x, centered on y. Returns its right edge."""
        w = self.width(s, size, mono=mono) + 2 * pad
        self.d.rounded_rectangle([x, y - size * 0.95, x + w, y + size * 0.95], 8, fill=fill, outline=outline, width=2)
        self.text((x + pad, y), s, size, color, "medium", "lm", mono=mono)
        return x + w

    def dot(self, xy, r=11, color=RED):
        x, y = xy
        self.d.ellipse([x - r, y - r, x + r, y + r], fill=color)


def show(piece):
    """Token text as shown on a chip: a leading space becomes a visible middle dot."""
    return piece.replace(" ", "·").replace("\n", "⏎")


# ── Shared drawings ─────────────────────────────────────────────────────────

def control_icon(d, x, y, s, color=RED):
    """A marionette control bar (the cross the strings hang from), s pixels wide."""
    w = max(2, int(s * 0.13))
    d.line([x, y + s * 0.3, x + s, y + s * 0.3], fill=color, width=w)
    d.line([x + s / 2, y, x + s / 2, y + s * 0.75], fill=color, width=w)
    for xx in (x + s * 0.08, x + s * 0.92):
        d.line([xx, y + s * 0.3, xx, y + s], fill=color, width=max(1, w // 2))


def brand_title(f, cx, y, size):
    parts = [("Chris the Mari-", INK), ("Anne", RED), ("-ette", INK)]
    x = cx - sum(f.width(p, size, "heavy") for p, _ in parts) / 2
    for p, c in parts:
        f.text((x, y), p, size, c, "heavy", "ls")
        x += f.width(p, size, "heavy")


def puppet(f, cx, top, s=1.0, la=10, ra=10, ll=0, rl=0, face="happy", strings=True, color=BLUE):
    """A simple Chris marionette. Arm angles in degrees from hanging down (0) to straight up
    (180); leg angles 0 (down) .. 90 (forward)."""
    d = f.d
    hy = top + 70 * s
    body_top, body_bot = hy + 34 * s, hy + 130 * s
    sh_y, hip_y = body_top + 10 * s, body_bot
    if strings:
        d.line([cx - 70 * s, top, cx + 70 * s, top], fill=(140, 110, 80), width=int(6 * s))
        d.line([cx, top - 10 * s, cx, top + 20 * s], fill=(140, 110, 80), width=int(6 * s))
    limbs = []
    for side, ang, length, y0 in ((-1, la, 70, sh_y), (1, ra, 70, sh_y)):
        a = math.radians(ang)
        x0 = cx + side * 28 * s
        x1, y1 = x0 + side * math.sin(a) * length * s, y0 + math.cos(a) * length * s
        limbs.append(((x0, y0), (x1, y1)))
    for side, ang in ((-1, ll), (1, rl)):
        a = math.radians(ang)
        x0 = cx + side * 16 * s
        x1, y1 = x0 + math.sin(a) * 80 * s * 0.35 * side, hip_y + math.cos(a) * 80 * s
        limbs.append(((x0, hip_y), (x1, y1)))
    if strings:
        for (_, (x1, y1)) in limbs[:2]:
            d.line([cx + (x1 - cx) * 0.9, top, x1, y1], fill=(170, 170, 170), width=1)
        d.line([cx, top, cx, hy - 30 * s], fill=(170, 170, 170), width=1)
    d.rounded_rectangle([cx - 30 * s, body_top, cx + 30 * s, body_bot], int(10 * s), fill=color)
    for (a, b) in limbs:
        d.line([a, b], fill=color, width=int(11 * s))
        d.ellipse([b[0] - 7 * s, b[1] - 7 * s, b[0] + 7 * s, b[1] + 7 * s], fill=color)
    d.ellipse([cx - 32 * s, hy - 32 * s, cx + 32 * s, hy + 32 * s], fill=(240, 205, 170), outline=(120, 90, 70), width=2)
    d.ellipse([cx - 13 * s, hy - 8 * s, cx - 7 * s, hy - 2 * s], fill=INK)
    d.ellipse([cx + 7 * s, hy - 8 * s, cx + 13 * s, hy - 2 * s], fill=INK)
    if face == "happy":
        d.arc([cx - 14 * s, hy - 4 * s, cx + 14 * s, hy + 16 * s], 20, 160, fill=INK, width=max(2, int(3 * s)))
    else:
        d.line([cx - 10 * s, hy + 12 * s, cx + 10 * s, hy + 12 * s], fill=INK, width=max(2, int(3 * s)))
    # chest screen
    d.rectangle([cx - 18 * s, body_top + 22 * s, cx + 18 * s, body_top + 46 * s], fill=(15, 15, 18))


def wave_angle(t, speed=5.0):
    return 150 + 25 * math.sin(t * speed)


# ── Movie 1: the whole system (silent, captions carry it) ──────────────────

LAPTOP = (70, 250, 340, 470)
BROKER = (520, 210, 760, 330)
UNOQ = (930, 230, 1215, 600)


def cloud(f, box, label="test.mosquitto.org", sub="MQTT broker"):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for dx, dy, r in ((-70, 10, 48), (-20, -20, 58), (45, -5, 52), (80, 18, 40), (0, 25, 50)):
        f.d.ellipse([cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r], fill=(232, 240, 250))
    f.text((cx, cy - 4), label, 19, INK, "semibold", "mm")
    f.text((cx, cy + 22), sub, 16, MUTED, anchor="mm")


def laptop(f, box=LAPTOP, content=None):
    x0, y0, x1, y1 = box
    f.panel((x0, y0, x1, y1 - 30), fill=(250, 250, 252))
    f.d.rounded_rectangle([x0 - 20, y1 - 30, x1 + 20, y1 - 14], 6, fill=(200, 200, 205))
    f.text(((x0 + x1) / 2, y1 + 12), "Laptop: the web page", 18, INK, "semibold", "mm")
    f.text(((x0 + x1) / 2, y1 + 34), "(served by the UNO Q)", 15, MUTED, anchor="mm")
    if content:
        content(f, (x0 + 10, y0 + 10, x1 - 10, y1 - 40))
    else:
        f.d.rectangle([x0 + 8, y0 + 8, x1 - 8, y1 - 38], fill=(214, 232, 214))
        f.d.polygon([(x0 + 8, y1 - 70), (x0 + 90, y0 + 70), (x0 + 170, y1 - 90), (x1 - 8, y0 + 60), (x1 - 8, y1 - 38), (x0 + 8, y1 - 38)], fill=(150, 170, 150))
        puppet(f, (x0 + x1) / 2, y0 + 18, 0.62, strings=True)


def unoq(f, box=UNOQ, glow=None):
    x0, y0, x1, y1 = box
    f.panel(box, fill=(232, 241, 251), outline=(30, 58, 138), width=2)
    f.text(((x0 + x1) / 2, y0 + 30), "Arduino UNO Q", 24, INK, "bold", "mm")
    mid = y0 + 210
    f.d.rounded_rectangle([x0 + 16, y0 + 56, x1 - 16, mid - 8], 10, fill=PANEL if glow != "linux" else (255, 244, 214), outline=LINE)
    f.text((x0 + 30, y0 + 80), "Linux side", 18, INK, "semibold", "lm")
    for i, s in enumerate(["Python app (MQTT, skills)", "LLM: Qwen2.5-1.5B", "web server for the page"]):
        f.text((x0 + 34, y0 + 112 + i * 28), "• " + s, 16, MUTED, anchor="lm")
    f.d.rounded_rectangle([x0 + 16, mid + 8, x1 - 16, y1 - 16], 10, fill=PANEL if glow != "mcu" else (255, 244, 214), outline=LINE)
    f.text((x0 + 30, mid + 32), "Microcontroller (sketch)", 18, INK, "semibold", "lm")
    for i, s in enumerate(["5 servos (PCA9685)", "gyro in the head", "chest screen, LED matrix"]):
        f.text((x0 + 34, mid + 64 + i * 28), "• " + s, 16, MUTED, anchor="lm")
    f.d.line([x0 + 30, mid, x1 - 30, mid], fill=LINE, width=1)
    f.text(((x0 + x1) / 2, mid), "Bridge", 14, MUTED, anchor="mm")


def travel(f, pts, prog, color=RED, label=None):
    """A dot moving along the polyline pts; prog 0..1."""
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(seg)
    dist = prog * total
    for (a, b), L in zip(zip(pts, pts[1:]), seg):
        if dist <= L:
            t = dist / L if L else 0
            pos = (lerp(a[0], b[0], t), lerp(a[1], b[1], t))
            break
        dist -= L
    else:
        pos = pts[-1]
    f.dot(pos, 12, color)
    if label:
        f.text((pos[0], pos[1] - 26), label, 15, color, "semibold", "mm")


def s1_title(f):
    control_icon(f.d, W / 2 - 40, 150, 80)
    brand_title(f, W / 2, 335, 80)
    if f.at(0.8):
        f.text((W / 2, 395), "How the whole system works", 30, MUTED, "medium", "mm")
    if f.at(1.6):
        f.text((W / 2, 470), "An LLM on an Arduino UNO Q, a real marionette and a virtual one", 22, MUTED, anchor="mm")


def s1_parts(f):
    f.heading("The pieces", "One board does the thinking; the laptop is only a screen, camera and speakers")
    if f.at(0.3):
        laptop(f)
    if f.at(1.3):
        cloud(f, BROKER)
    if f.at(2.3):
        unoq(f)
    if f.at(3.5):
        f.arrow((345, 300), (480, 275), BLUE, 3)
        f.arrow((480, 290), (345, 315), BLUE, 3)
        f.arrow((780, 275), (925, 300), BLUE, 3)
        f.arrow((925, 315), (780, 290), BLUE, 3)
        f.text((640, 360), "every message goes through the broker", 16, MUTED, anchor="mm")
    if f.at(4.6):
        f.panel((420, 450, 880, 640))
        f.text((440, 478), "The real marionette", 20, INK, "semibold", "lm")
        for i, s in enumerate(["5 SG90 servos: head, arms, legs", "MPU-6050 gyro measures where the head points",
                               "OLED chest screen + LED matrix: faces and words"]):
            f.text((444, 516 + i * 34), "• " + s, 17, MUTED, anchor="lm")
        f.arrow((925, 520), (885, 540), MUTED, 3)


def s1_command(f):
    f.heading("1. You send a command", "Typed on the page (or a held hand sign), published on ME193/q/anne/cmd")
    laptop(f)
    cloud(f, BROKER)
    unoq(f)
    cmd = SYS["cmd"]
    n = int(len(cmd) * f.p(0.3, 2.0))
    f.panel((90, 560, 900, 630))
    f.text((110, 595), cmd[:n] + ("|" if f.t < 2.5 and int(f.t * 3) % 2 == 0 else ""), 24, INK, "medium", "lm")
    if f.t > 2.5:
        travel(f, [(205, 300), (560, 260), (700, 260), (1000, 300)], f.p(2.5, 3.0), RED, "command")


def s1_plan(f):
    info = SYS["info"]
    f.heading("2. The LLM on the board writes a plan",
              f"{info['tokens']} tokens in {info['seconds']:.0f} s, one at a time, on the UNO Q's 4 small CPU cores")
    unoq(f, (930, 230, 1215, 600), glow="linux")
    plan = json.dumps({"steps": SYS["steps"]}, indent=1)
    plan = plan.replace('\n  ', ' ').replace('\n ', '\n  ')
    lines = ['{"steps": [', '  {"skill": "gesture", "name": "wave_right"},',
             '  {"skill": "report", "what": "location", "topic": "reply"}', ']}']
    total = sum(len(l) for l in lines)
    shown = int(total * f.p(0.5, 6.5))
    f.panel((64, 210, 880, 440), fill=(30, 32, 38))
    y = 250
    for l in lines:
        part = l[:max(0, shown)]
        shown -= len(l)
        f.text((90, y), part, 20, (230, 230, 230), mono=True, anchor="lm")
        y += 44
    if f.at(2.0):
        f.panel((64, 470, 880, 640))
        f.text((90, 500), "Why it is always a valid plan", 20, INK, "semibold", "lm")
        f.para((90, 530), "A grammar only lets the model write JSON with Chris's 9 real skills, so it can't "
               "invent a skill or break the format. Its instructions and examples (1,053 tokens) were read once "
               "at start-up and kept in memory.", 18, MUTED, 72)


def s1_guard(f):
    f.heading("3. Plain code double-checks the plan", "Small models slip, so guardrails fix the mistakes they keep making")
    checks = ["A refusal never mixes with actions", "Messages only go to topics you named",
              "\"run\" spelled as leg moves becomes the run gesture", "Fixed answers: where he is, best sport, best instrument"]
    for i, c in enumerate(checks):
        if f.at(0.4 + i * 0.7):
            f.panel((150, 220 + i * 90, 1130, 290 + i * 90))
            f.text((190, 255 + i * 90), c, 24, INK, "medium", "lm")
            f.pill((1060, 255 + i * 90), "✓", GREEN, 22)


def s1_act(f):
    f.heading("4. Chris acts", "Python sends each step over the Bridge to the microcontroller, and to the page")
    t = f.t
    waving = 0.8 < t < 6.5
    ang = wave_angle(t) if waving else 10
    # real servo
    f.panel((70, 220, 420, 560))
    f.text((245, 250), "Servo ch2: right arm", 20, INK, "semibold", "mm")
    cx, cy = 245, 400
    f.d.rounded_rectangle([cx - 70, cy - 40, cx + 70, cy + 40], 8, fill=(40, 90, 190))
    f.d.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(235, 235, 235))
    a = math.radians(ang - 90)
    f.d.line([cx, cy, cx + 90 * math.cos(a), cy - 90 * math.sin(a)], fill=(245, 245, 245), width=14)
    f.d.line([cx, cy, cx + 90 * math.cos(a), cy - 90 * math.sin(a)], fill=(200, 200, 200), width=2)
    f.text((245, 520), f"PCA9685 pulse {int(1000 + ang / 180 * 1000)} µs", 17, MUTED, anchor="mm", mono=True)
    # chest screen
    f.panel((460, 220, 820, 560))
    f.text((640, 250), "Chest screen + LED matrix", 20, INK, "semibold", "mm")
    f.d.rounded_rectangle([500, 300, 780, 440], 6, fill=(10, 10, 14))
    if t > 6.0:
        f.text((640, 350), "Austria, Wilder", 24, (140, 220, 255), "semibold", "mm", mono=True)
        f.text((640, 390), "Kaiser mountains", 24, (140, 220, 255), "semibold", "mm", mono=True)
    else:
        f.d.ellipse([590, 335, 610, 355], fill=(140, 220, 255))
        f.d.ellipse([670, 335, 690, 355], fill=(140, 220, 255))
        f.d.arc([590, 350, 690, 410], 20, 160, fill=(140, 220, 255), width=5)
    f.text((640, 500), "faces, words, a violin, a frisbee", 17, MUTED, anchor="mm")
    # virtual puppet
    f.panel((860, 220, 1215, 640))
    f.text((1037, 250), "The virtual Chris", 20, INK, "semibold", "mm")
    puppet(f, 1037, 285, 1.12, la=10, ra=ang)


def s1_reply(f):
    f.heading("5. He answers over MQTT", "Reports and remarks go to ME193/q/anne/reply, with sass")
    laptop(f)
    cloud(f, BROKER)
    unoq(f)
    travel(f, [(1000, 300), (700, 260), (560, 260), (205, 300)], f.p(0.3, 2.6), GREEN, "reply")
    if f.at(3.0):
        reply = SYS["reply"][0]
        f.panel((70, 540, 900, 660))
        f.para((95, 570), "“" + reply + "”", 22, INK, 66)


def s1_hands(f):
    f.heading("Or puppeteer him with your hands", "MediaPipe finds your fingers in the webcam; lifting a finger pulls a string")
    t = f.t
    lift = ease((math.sin(t * 2.2) + 1) / 2)
    f.panel((90, 210, 560, 600))
    f.text((325, 240), "Webcam (hand tracking runs in the browser)", 17, MUTED, anchor="mm")
    px, py = 325, 470
    f.d.rounded_rectangle([px - 70, py - 40, px + 70, py + 80], 30, fill=(240, 205, 170))
    for i, (dx, L) in enumerate(((-55, 70), (-22, 110), (10, 120), (40, 105), (70, 60))):
        ang = 0
        if i == 2:
            ang = 0
        length = L * (0.45 + 0.55 * lift) if i == 1 else L * 0.45
        f.d.line([px + dx, py - 30, px + dx, py - 30 - length], fill=(240, 205, 170), width=22)
        f.dot((px + dx, py - 30 - length), 6, RED)
    f.text((325, 580), "index finger → left leg string", 17, RED, "semibold", "mm")
    f.arrow((580, 400), (760, 400), RED, 4)
    f.text((670, 375), "puppet/live", 16, MUTED, anchor="mm", mono=True)
    f.panel((790, 210, 1190, 640))
    puppet(f, 990, 250, 1.1, la=10, ra=10, ll=70 * lift, rl=0)
    f.text((990, 618), "the virtual and the real Chris both follow", 17, MUTED, anchor="mm")


def s1_end(f):
    control_icon(f.d, W / 2 - 30, 140, 60)
    f.text((W / 2, 290), "All the thinking happens on one Arduino UNO Q", 40, INK, "bold", "mm")
    if f.at(0.7):
        for i, s in enumerate(["Qwen2.5-1.5B, 4-bit", "9 skills, 17 gestures", "5 servos + gyro + 2 screens"]):
            f.pill((W / 2 + (i - 1) * 330, 380), s, [RED, BLUE, GREEN][i], 22)
    if f.at(1.4):
        f.text((W / 2, 470), "Say “wave your right arm and tell me where you are”", 24, MUTED, anchor="mm")


SYSTEM = [  # (function, seconds, label)
    (s1_title, 4, None), (s1_parts, 8, "The pieces"), (s1_command, 6, "The command"),
    (s1_plan, 10, "The plan"), (s1_guard, 5, "Guardrails"), (s1_act, 10, "Acting"),
    (s1_reply, 7, "The reply"), (s1_hands, 6, "Hand puppeteering"), (s1_end, 4, None),
]


# ── Movie 2: how the transformer works (with voice-over) ───────────────────

TOKENS = WAVE["tokens"]                       # [{"id":…, "piece":…}]
PLAN_STEPS = WAVE["steps"]                    # [[piece, [[cand, p], …]], …]
N_INSTR = WAVE["n_before_cmd"]
N_PROMPT = WAVE["n_prompt"]
GEN = WAVE["info"]
SKILL_POS = next(i for i, (p, _) in enumerate(PLAN_STEPS) if p == "gesture")
SKILLS = ["show_text", "gesture", "turn_head", "move_part", "face", "wait", "send_mqtt", "report", "refuse"]


def token_row(f, y, size=26, start_x=None, highlight=None, ids=False, x0=None):
    widths = [f.width(show(t["piece"]), size, mono=True) + 24 for t in TOKENS]
    gap = 14
    total = sum(widths) + gap * (len(widths) - 1)
    x = (W - total) / 2 if x0 is None else x0
    centers = []
    for t, w in zip(TOKENS, widths):
        hl = highlight and t["piece"].strip() in highlight
        f.chip(x, y, show(t["piece"]), size, fill=(255, 244, 214) if hl else PANEL, outline=GOLD if hl else LINE)
        if ids:
            f.text((x + w / 2, y + size + 22), str(t["id"]), 18, MUTED, anchor="mm", mono=True)
        centers.append(x + w / 2)
        x += w + gap
    return centers


def s2_title(f):
    control_icon(f.d, W / 2 - 40, 150, 80)
    brand_title(f, W / 2, 335, 80)
    if f.at(0.8):
        f.text((W / 2, 395), "How Chris's transformer turns words into a plan", 30, MUTED, "medium", "mm")
    if f.at(1.6):
        f.text((W / 2, 470), "Real tokens and probabilities from Qwen2.5-1.5B running on the UNO Q", 22, MUTED, anchor="mm")


def s2_job(f):
    f.heading("The job", "Text in, a JSON plan out: the model's only job is to write the next token")
    f.panel((70, 300, 420, 400))
    f.text((245, 350), "wave your right arm", 24, INK, "medium", "mm")
    f.text((245, 380), "and look happy", 24, INK, "medium", "mm")
    if f.at(1.0):
        f.arrow((430, 350), (510, 350), MUTED, 4)
        f.panel((520, 270, 770, 430), fill=(255, 244, 214), outline=GOLD, width=2)
        f.text((645, 330), "Qwen2.5-1.5B", 26, INK, "bold", "mm")
        f.text((645, 370), "1.5 billion weights", 18, MUTED, anchor="mm")
    if f.at(2.2):
        f.arrow((780, 350), (850, 350), MUTED, 4)
        f.panel((860, 250, 1220, 450), fill=(30, 32, 38))
        for i, l in enumerate(['{"steps": [', ' {"skill": "gesture",', '  "name": "wave_right"},', ' {"skill": "face",',
                               '  "name": "happy"}]}']):
            f.text((880, 285 + i * 34), l, 18, (230, 230, 230), mono=True, anchor="lm")
    if f.at(3.5):
        f.text((W / 2, 530), "Runs on the board's 4 CPU cores. No internet needed for the thinking.", 22, MUTED, anchor="mm")


def s2_tokens(f):
    f.heading("1. Tokens", "Text is cut into tokens: common words or word pieces, each with an ID number")
    f.text((W / 2, 260), "wave your right arm and look happy", 34, INK, "medium", "mm")
    if f.at(1.2):
        f.arrow((W / 2, 290), (W / 2, 340), MUTED, 3)
        token_row(f, 400, 28, ids=True)
        f.text((W / 2, 490), "·  marks a space: “ right” (with its space) is one token", 18, MUTED, anchor="mm")
    if f.at(4.0):
        f.panel((300, 540, 980, 630))
        f.text((W / 2, 572), "The model only ever sees these numbers", 22, INK, "semibold", "mm")
        f.text((W / 2, 605), "Its vocabulary has 151,936 tokens", 20, MUTED, anchor="mm")


def s2_prompt(f):
    f.heading("2. It reads its instructions first", "Chris's rules, skills and examples come before your command")
    x0, x1 = 80, 1200
    total = N_PROMPT
    split = x0 + (x1 - x0) * N_INSTR / total
    grow = f.p(0.4, 2.0)
    f.d.rounded_rectangle([x0, 260, lerp(x0, split, grow), 330], 10, fill=(232, 241, 251), outline=BLUE, width=2)
    if grow > 0.6:
        f.text(((x0 + split) / 2, 295), f"instructions + examples: {N_INSTR:,} tokens", 24, INK, "semibold", "mm")
    if f.at(2.6):
        f.d.rounded_rectangle([split + 4, 260, x1, 330], 6, fill=(255, 244, 214), outline=GOLD, width=2)
        f.text((x1, 360), f"your command: {N_PROMPT - N_INSTR} tokens", 20, RED, "semibold", "ra")
    if f.at(3.6):
        f.panel((80, 420, 1200, 620))
        for i, (a, b) in enumerate([("Skills", "show_text, gesture, turn_head, move_part, face, wait, send_mqtt, report, refuse"),
                                    ("Rules", "never add steps they didn't ask for; refuse what a marionette can't do"),
                                    ("Examples", "“sit down” → sit;  “wave your right arm and tell me your yaw” → …")]):
            f.text((110, 465 + i * 52), a, 20, INK, "semibold", "lm")
            f.text((240, 465 + i * 52), b, 19, MUTED, anchor="lm")


def emb_colors(seed, n=24):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, n)


def s2_embed(f):
    f.heading("3. Embeddings", "Each token ID becomes a list of 1,536 numbers that stands for its meaning")
    cents = token_row(f, 230, 24)
    for k, (t, cx) in enumerate(zip(TOKENS, cents)):
        if f.at(0.8 + k * 0.25, 0.3):
            vals = emb_colors(t["id"])
            for j, v in enumerate(vals):
                c = mix((255, 255, 255), BLUE if v > 0 else RED, min(1, abs(v) / 2))
                f.d.rectangle([cx - 16, 270 + j * 11, cx + 16, 280 + j * 11], fill=c)
            f.text((cx, 548), "…", 24, MUTED, anchor="mm")
    if f.at(3.5):
        f.panel((180, 590, 1100, 660))
        f.text((W / 2, 625), "Similar meanings get similar lists: “ wave” sits near “ greet” and “ waving”", 21, INK, "medium", "mm")
    f.text((W - 64, 690), "colors: illustration (the real lists have 1,536 numbers each)", 14, MUTED, anchor="rm")


def s2_attention(f):
    f.heading("4. Attention", "Every token looks back at earlier tokens and pulls in what matters to it")
    row = 500
    cents = token_row(f, row, 26, highlight={"right", "arm"} if f.t > 5 else None)
    base = row - 30
    links = [(2, 3, 1.0), (1, 3, 0.35), (0, 3, 0.25), (6, 5, 0.9), (5, 0, 0.3), (3, 0, 0.55)]
    for k, (a, b, w) in enumerate(links):
        if f.at(1.0 + k * 0.6):
            xa, xb = cents[a], cents[b]
            hgt = 24 + abs(xa - xb) * 0.25
            f.d.arc([min(xa, xb), base - hgt, max(xa, xb), base + hgt], 180, 360,
                    fill=mix((255, 255, 255), RED, w), width=int(2 + 8 * w))
    if f.at(5.0):
        f.text((W / 2, 225), "“ right” attends strongly to “ arm”: now it knows which arm", 24, INK, "medium", "mm")
    if f.at(14.0):
        f.text((W / 2, 265), "Each layer has 12 attention heads, each looking for a different kind of link", 20, MUTED, anchor="mm")
    if f.at(9.0):
        f.panel((120, 570, 1160, 668))
        f.text((150, 600), "It also looks back at the 1,053 instruction tokens:", 20, INK, "semibold", "lm")
        f.text((150, 638), "your command matches the example “wave your right arm and tell me your yaw” → wave_right",
               19, MUTED, anchor="lm")
    f.text((W - 64, 694), "line thickness: illustration of attention weights", 14, MUTED, anchor="rm")


def s2_layers(f):
    f.heading("5. 28 layers", "Attention, then a small neural network: repeated 28 times")
    n = 28
    for i in range(n):
        y = 600 - i * 13
        x = 360 + i * 4
        c = mix((232, 241, 251), (255, 244, 214), i / (n - 1))
        lit = f.t > 1 and int((f.t - 1) * 6) % n == i
        f.d.polygon([(x, y), (x + 420, y), (x + 460, y - 24), (x + 40, y - 24)], fill=(255, 220, 150) if lit else c,
                    outline=LINE)
    f.text((300, 610), "layer 1", 18, MUTED, anchor="rm")
    f.text((440, 225), "layer 28", 18, MUTED, anchor="rm")
    if f.at(2.0):
        f.panel((900, 240, 1220, 470))
        for i, (a, b) in enumerate([("attention", "mixes in context"), ("neural network", "processes each token"),
                                    ("× 28", "meaning gets refined")]):
            f.text((925, 285 + i * 66), a, 22, INK, "semibold", "lm")
            f.text((925, 313 + i * 66), b, 18, MUTED, anchor="lm")
    if f.at(5.0):
        f.text((1060, 540), "1.5 billion weights,", 22, INK, "semibold", "mm")
        f.text((1060, 572), "learned from internet text", 20, MUTED, anchor="mm")


def bars(f, x0, y0, cands, prog=1.0, blocked=(), chosen=None, maxw=520):
    for i, (tok, p) in enumerate(cands):
        y = y0 + i * 62
        name = show(tok)
        bad = tok in blocked
        f.text((x0 - 20, y), name, 26, MUTED if bad else INK, "medium", "rm", mono=True)
        w = max(4, maxw * p * prog)
        col = RED if (chosen == tok) else ((200, 200, 200) if bad else BLUE)
        f.d.rounded_rectangle([x0, y - 18, x0 + w, y + 18], 6, fill=col)
        f.text((x0 + w + 14, y), f"{p * 100:.1f}%", 22, INK, anchor="lm")
        if bad:
            f.d.line([x0 - 26 - f.width(name, 26, mono=True), y, x0 - 14, y], fill=RED, width=4)
            f.text((x0 + 120, y), "✗ not a skill: blocked", 20, RED, "semibold", "lm")


def s2_predict(f):
    f.heading("6. Predict the next token", "The last layer gives every one of the 151,936 tokens a probability")
    prefix = "".join(p for p, _ in PLAN_STEPS[:SKILL_POS])
    f.panel((64, 200, 1216, 260), fill=(30, 32, 38))
    f.text((90, 230), prefix + "▍", 22, (230, 230, 230), anchor="lm", mono=True)
    cands = PLAN_STEPS[SKILL_POS][1][:5]
    bars(f, 420, 320, cands, f.p(0.8, 1.5), chosen="gesture" if f.t > 4.5 else None)
    if f.at(4.5):
        f.pill((1000, 600), "temperature 0: always take the top token", RED, 20)


def s2_loop(f):
    f.heading("7. One token at a time", "Add the chosen token, run all 28 layers again, predict the next one")
    k = min(len(PLAN_STEPS), int(f.p(0.5, 12.0) * len(PLAN_STEPS) + 0.999))
    f.panel((64, 200, 1216, 420), fill=(30, 32, 38))
    x, y = 90, 240
    for i, (p, top) in enumerate(PLAN_STEPS[:k]):
        s = p
        w = f.width(s, 22, mono=True)
        if x + w > 1190:
            x, y = 90, y + 40
        col = (255, 200, 120) if i == k - 1 else (230, 230, 230)
        f.text((x, y), s, 22, col, anchor="lm", mono=True)
        x += w
    f.text((W / 2, 470), f"token {k} of {len(PLAN_STEPS)}", 26, INK, "semibold", "mm")
    if k:
        p, top = PLAN_STEPS[k - 1]
        f.text((W / 2, 520), f"picked “{p}” at {top[0][1] * 100:.1f}%", 22, MUTED, anchor="mm", mono=True)
    if f.at(6.0):
        f.pill((W / 2, 610), f"{GEN['tokens']} tokens in {GEN['seconds']:.1f} s: about {GEN['gen_tok_per_s']:.1f} tokens per second", BLUE, 22)


def s2_grammar(f):
    f.heading("8. The grammar keeps it on the rails", "Before each pick, tokens that would break the plan are blocked")
    prefix = "".join(p for p, _ in PLAN_STEPS[:SKILL_POS])
    f.panel((64, 200, 1216, 260), fill=(30, 32, 38))
    f.text((90, 230), prefix + "▍", 22, (230, 230, 230), anchor="lm", mono=True)
    cands = PLAN_STEPS[SKILL_POS][1][:5]
    blocked = {"wave", "movement"} if f.t > 2.0 else set()
    bars(f, 420, 320, cands, 1.0, blocked=blocked, chosen="gesture" if f.t > 5 else None)
    if f.at(5.5):
        f.panel((70, 610, 1210, 670))
        f.text((W / 2, 640), "Allowed skills: " + ", ".join(SKILLS) + "  (“move” can become move_part)", 17, INK, anchor="mm")


def s2_cache(f):
    f.heading("9. Remember what it read", "The 1,053 instruction tokens are processed once and saved")
    f.panel((80, 230, 560, 500))
    f.text((320, 270), "Without saving", 24, INK, "semibold", "mm")
    f.text((320, 360), "3.5 min", 64, RED, "heavy", "mm")
    f.text((320, 430), "to read the instructions", 20, MUTED, anchor="mm")
    f.text((320, 460), "at every start", 20, MUTED, anchor="mm")
    if f.at(2.0):
        f.arrow((580, 365), (690, 365), MUTED, 4)
        f.panel((720, 230, 1200, 500), fill=(234, 247, 239), outline=GREEN, width=2)
        f.text((960, 270), "With the saved KV cache (30 MB)", 22, INK, "semibold", "mm")
        f.text((960, 360), "16 s", 64, GREEN, "heavy", "mm")
        f.text((960, 430), "load the file, then read only", 20, MUTED, anchor="mm")
        f.text((960, 460), "the new command's tokens", 20, MUTED, anchor="mm")
    if f.at(5.0):
        f.text((W / 2, 570), "KV cache: what attention computed for each earlier token (its keys and values)", 20, MUTED, anchor="mm")


def s2_quant(f):
    f.heading("10. Squeezed to fit", "Each weight shrinks from 16 bits to about 4 (“quantization”)")
    g = f.p(1.0, 2.0)
    full, q = 3.1, 1.1
    base, top = 600, 230
    f.d.rounded_rectangle([200, top, 420, base], 10, fill=(200, 200, 200))
    f.text((310, base + 34), "16-bit: 3.1 GB", 22, INK, "semibold", "mm")
    h = lerp(full, q, g) / full * (base - top)
    f.d.rounded_rectangle([700, base - h, 920, base], 10, fill=BLUE)
    f.text((810, base + 34), f"4-bit: {lerp(full, q, g):.1f} GB", 22, INK, "semibold", "mm")
    if f.at(3.0):
        f.pill((1080, 400), "fits in the board's 4 GB", GREEN, 22)
        f.text((1080, 450), "with a small loss of accuracy", 18, MUTED, anchor="mm")


def s2_result(f):
    f.heading("And Chris waves", "Tokens → embeddings → attention × 28 → next token → grammar → plan")
    puppet(f, W / 2, 230, 1.5, la=10, ra=wave_angle(f.t) if f.t > 0.8 else 10, face="happy")


def s2_end(f):
    control_icon(f.d, W / 2 - 30, 160, 60)
    brand_title(f, W / 2, 320, 56)
    if f.at(0.6):
        f.text((W / 2, 380), "A next-token predictor with a grammar, running on an Arduino", 26, MUTED, "medium", "mm")


TRANSFORMER = [
    (s2_title, 6, None), (s2_job, 12, "The job"), (s2_tokens, 14, "Tokens"), (s2_prompt, 12, "The prompt"),
    (s2_embed, 14, "Embeddings"), (s2_attention, 22, "Attention"), (s2_layers, 14, "28 layers"),
    (s2_predict, 20, "Next token"), (s2_loop, 18, "One at a time"), (s2_grammar, 16, "Grammar"),
    (s2_cache, 12, "KV cache"), (s2_quant, 10, "Quantization"), (s2_result, 8, "The plan runs"), (s2_end, 6, None),
]

MOVIES = {"system": ("system_explainer.mp4", SYSTEM), "transformer": ("transformer_explainer.mp4", TRANSFORMER)}


# ── Rendering ──────────────────────────────────────────────────────────────

def chrome(img, name, number, progress):
    d = ImageDraw.Draw(img)
    if name:
        control_icon(d, 64, 30, 20, RED)
        x = 94
        for ch in "CHRIS THE MARI-ANNE-ETTE":
            d.text((x, 32), ch, font=font(15, "semibold"), fill=RED)
            x += font(15, "semibold").getlength(ch) + 1.6
        d.text((W - 64, 32), f"{number:02d}   {name}", font=font(15, "medium"), fill=MUTED, anchor="ra")
    d.rectangle([0, H - 5, W, H], fill=(230, 227, 220))
    d.rectangle([0, H - 5, int(W * progress), H], fill=RED)


def render(scenes, i, t):
    fn, d, label = scenes[i]
    fr = Frame(t, d)
    fn(fr)
    a_scene = min(ease(t / FADE) if i > 0 else 1.0, ease((d - t) / FADE) if i < len(scenes) - 1 else 1.0)
    out = Image.new("RGBA", (W, H), BG + (255,))
    for img, a in fr.layers:
        a *= a_scene
        if a <= 0.003 or img.getbbox() is None:
            continue
        if a < 0.997:
            img.putalpha(img.getchannel("A").point(lambda v, a=a: int(v * a)))
        out.alpha_composite(img)
    total = sum(dd for _, dd, _ in scenes)
    start = sum(dd for _, dd, _ in scenes[:i])
    chrome(out, label, i, (start + t) / total)
    return out.convert("RGB")


def make(name, scene=None, stills=False):
    filename, scenes = MOVIES[name]
    idx = [scene - 1] if scene else list(range(len(scenes)))
    if stills:
        out = HERE / "stills"
        out.mkdir(exist_ok=True)
        for i in idx:
            fn, d, _ = scenes[i]
            render(scenes, i, d - FADE - 0.05).save(out / f"{name}_{i + 1:02d}_{fn.__name__.split('_', 1)[1]}.png")
        print(f"{name}: stills in {out}")
        return
    path = HERE / (filename if not scene else f"{name}_scene_{scene:02d}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-crf", "18", str(path)],
                          stdin=subprocess.PIPE)
    for i in idx:
        fn, d, _ = scenes[i]
        for k in range(int(d * FPS)):
            ff.stdin.write(np.asarray(render(scenes, i, k / FPS)).tobytes())
        start = sum(dd for _, dd, _ in scenes[:i])
        print(f"{name} scene {i + 1:2d} {fn.__name__:14s} {d:3d} s  (starts at {start // 60}:{start % 60:02d})", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"\n{path}  ({sum(scenes[i][1] for i in idx)} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("movie", choices=["system", "transformer", "both"])
    ap.add_argument("--scene", type=int, help="render only scene N (1 = title)")
    ap.add_argument("--stills", action="store_true", help="save the end of every scene as PNG")
    args = ap.parse_args()
    for name in (["system", "transformer"] if args.movie == "both" else [args.movie]):
        make(name, args.scene, args.stills)


if __name__ == "__main__":
    main()
