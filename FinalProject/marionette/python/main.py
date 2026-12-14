"""Chris the Marionette: an LLM on the UNO Q that takes commands over MQTT.

  MQTT  ME193/q/anne/cmd  ->  queue  ->  LLM plan (planner.py)  ->  skills  ->  replies
                                                                    |
                         LED matrix face/text (sketch, over the Bridge)
                         virtual marionette (web page, over MQTT)

Topics (BASE = ME193/q/anne):
  BASE/cmd          in   plain-English commands; "/status", "/stop", "/model small|big"
  BASE/status       out  JSON heartbeat every 10 s and on request (send "/status"
                         to BASE/cmd or any non-JSON message to BASE/status)
  BASE/reply        out  default topic for answers ("reply" in a plan)
  BASE/puppet       out  pose keyframes for the virtual marionette
  BASE/puppet/live  in   live pose from the webcam page (so "what's your yaw" is true)
  BASE/llm          out  the model's tokens and top-5 guesses as it writes the plan
  BASE/log          out  one line per thing that happened
  BASE/calib        in   servo calibration commands from web/calib.html (JSON)
  BASE/calib/state  out  servo positions, calibration and sensors while calibrating
  BASE/calib/saved  out  (retained) a copy of the last saved calibration

The real marionette: the sketch drives 5 continuous-rotation servos through the
PCA9685 (head, left arm, right arm, left leg, right leg). Every pose the virtual
puppet gets is also sent to the sketch as servo targets; the sketch keeps each
servo inside the limits recorded with web/calib.html (saved in /app/servo_calib.json).
"""
import json
import os
import queue
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request

import paho.mqtt.client as mqtt
from arduino.app_utils import App, Bridge

import planner
import webserver

NAME = "anne"
BASE = f"ME193/q/{NAME}"
T_CMD, T_STATUS, T_REPLY = f"{BASE}/cmd", f"{BASE}/status", f"{BASE}/reply"
T_PUPPET, T_LIVE, T_LLM, T_LOG = f"{BASE}/puppet", f"{BASE}/puppet/live", f"{BASE}/llm", f"{BASE}/log"
T_CALIB, T_CALIB_STATE, T_CALIB_SAVED = f"{BASE}/calib", f"{BASE}/calib/state", f"{BASE}/calib/saved"

APP_DIR = "/app"
LLM_CACHE = f"{APP_DIR}/llm_cache"        # saved system-prompt state, one file per model+prompt
os.makedirs(LLM_CACHE, exist_ok=True)
MODELS = {
    "small": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "big": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "llama": "llama-3.2-1b-instruct-q4_k_m.gguf",
}
MODEL_FILE = os.path.join(APP_DIR, "model.txt")   # remembers the choice across restarts

FACE_IDS = {"happy": 0, "sad": 1, "surprised": 2, "thinking": 3, "sleepy": 4,
            "love": 5, "angry": 6, "idle": 7, "violin": 8, "frisbee": 9}   # props: only while he uses them

START = time.time()
state_lock = threading.Lock()
state = {
    "state": "starting",          # starting / warming up / idle / thinking / doing
    "detail": "",
    "last_command": "",
    "last_plan": None,
    "last_result": "",
    "commands_done": 0,
    "model": "",
    "llm_ready": False,
    "mqtt_route": "",
}
cmd_queue = queue.Queue(maxsize=5)
stop_event = threading.Event()     # "/stop": abandon the rest of the current plan


def set_state(name, detail=""):
    with state_lock:
        state["state"], state["detail"] = name, detail
    print(f"[state] {name} {detail}", flush=True)
    if mqtt_connected.is_set():
        publish_status()


# ---------------------------------------------------------------- puppet ----
# Joint angles in degrees. Arms: 0 hanging down, 180 straight up.
# Legs: 0 hanging, 90 kicked straight out. Head: yaw, -90 left, +90 right.
REST = {"head": 0, "left_arm": 10, "right_arm": 10, "left_leg": 0, "right_leg": 0,
        "tilt": 0, "lift": 0, "lean": 0, "left_elbow": 15, "right_elbow": 15,
        "left_knee": 0, "right_knee": 0, "left_foot": 0, "right_foot": 0}
LIMITS = {"head": (-90, 90), "left_arm": (0, 180), "right_arm": (0, 180),
          "left_leg": (0, 90), "right_leg": (0, 90), "tilt": (-30, 60), "lift": (0, 40),
          "lean": (-25, 25), "left_elbow": (0, 140), "right_elbow": (0, 140),
          "left_knee": (0, 120), "right_knee": (0, 120), "left_foot": (0, 45), "right_foot": (0, 45)}
pose = dict(REST)
face = "idle"
last_live = 0.0


def k(ms, **joints):
    return (ms, joints)


GESTURES = {
    "wave_right": [k(300, right_arm=150), k(250, right_arm=110), k(250, right_arm=160),
                   k(250, right_arm=110), k(250, right_arm=160), k(350, right_arm=10)],
    "wave_left": [k(300, left_arm=150), k(250, left_arm=110), k(250, left_arm=160),
                  k(250, left_arm=110), k(250, left_arm=160), k(350, left_arm=10)],
    "wave_both": [k(300, left_arm=150, right_arm=150), k(250, left_arm=110, right_arm=110),
                  k(250, left_arm=160, right_arm=160), k(250, left_arm=110, right_arm=110),
                  k(350, left_arm=10, right_arm=10)],
    "nod": [k(250, tilt=20), k(250, tilt=0), k(250, tilt=20), k(250, tilt=0)],
    "shake_head": [k(250, head=-40), k(250, head=40), k(250, head=-40), k(250, head=40), k(250, head=0)],
    "bow": [k(500, tilt=55, left_arm=30, right_arm=30), k(700, tilt=55), k(500, tilt=0, left_arm=10, right_arm=10)],
    # jump: arms up, then both legs together, three hops
    "jump": [k(300, left_arm=170, right_arm=170)] +
            [k(350, left_leg=55, right_leg=55, left_knee=70, right_knee=70, lift=30) if up else
             k(350, left_leg=0, right_leg=0, left_knee=0, right_knee=0, lift=0)
             for _ in range(3) for up in (True, False)] +
            [k(400, **REST)],
    # sit: arms up, both legs out, and he stays like that (the next command starts from rest)
    "sit": [k(300, left_arm=170, right_arm=170), k(600, left_leg=85, right_leg=85, left_knee=0, right_knee=0, tilt=-5)],
    # run (walk, jog, march): arms up, legs pumping up and down in turn
    "run": [k(300, left_arm=170, right_arm=170)] +
           [k(350, left_leg=55 if left else 0, right_leg=0 if left else 55,
              left_knee=80 if left else 0, right_knee=0 if left else 80, lift=6 if left else 0, lean=3 if left else -3)
            for _ in range(6) for left in (True, False)] +
           [k(400, **REST)],
    "kick_right": [k(250, right_leg=85), k(300, right_leg=0)],
    "kick_left": [k(250, left_leg=85), k(300, left_leg=0)],
    "clap": [k(200, left_arm=90, right_arm=90), k(150, left_arm=70, right_arm=70),
             k(150, left_arm=90, right_arm=90), k(150, left_arm=70, right_arm=70), k(300, left_arm=10, right_arm=10)],
    "shrug": [k(300, left_arm=60, right_arm=60, head=-15), k(500, head=15), k(300, left_arm=10, right_arm=10, head=0)],
    "dance": [k(250, left_arm=160, right_arm=40, head=-30, left_leg=30), k(250, left_arm=40, right_arm=160, head=30, right_leg=30, left_leg=0),
              k(250, left_arm=160, right_arm=40, head=-30, left_leg=30, right_leg=0), k(250, left_arm=40, right_arm=160, head=30, right_leg=30, left_leg=0),
              k(250, lift=20, left_arm=170, right_arm=170, left_leg=0, right_leg=0), k(300, **REST)],
    # props: the page draws the frisbee / violin while these run (see PROPS)
    "throw_frisbee": [k(400, right_arm=40, right_elbow=130, head=-20, lean=8),          # wind up, frisbee at the chest
                      k(400, right_arm=35, right_elbow=135, tilt=10),
                      k(180, right_arm=120, right_elbow=0, head=-45, lean=-10),          # fling! (released here)
                      k(700, right_arm=110, right_elbow=10, head=-60),                   # follow through, watch it fly
                      k(500, **REST)],
    "play_violin": [k(500, left_arm=95, left_elbow=20, head=20, tilt=15)] +
                   [k(550, right_arm=a, right_elbow=e, lean=l) for _ in range(7)
                    for a, e, l in ((70, 140, 3), (90, 70, -3))] +
                   [k(400, right_arm=110, right_elbow=10, tilt=0), k(500, **REST)],
    "reset": [k(400, **REST)],
}
# gesture -> (prop the puppet holds, keyframe index after which the prop is released)
PROPS = {"throw_frisbee": ("frisbee", 2), "play_violin": ("violin", None)}
# What Chris plays on the violin: recordings in web/music/ (gitignored), played by the
# page on the laptop. A word in the command picks one (checked in this order); otherwise
# he plays DEFAULT_PIECE.
VIOLIN_SECONDS = 25                     # how long he plays before fading out
DEFAULT_PIECE = "music/tchaikovsky.mp3"
PIECES = [
    {"file": "music/swanlake.mp3", "start": 0, "words": ["swan"]},
    {"file": "music/laendler.mp3", "start": 0, "words": ["laendler", "ländler", "landler", "sound of music"]},
    {"file": "music/tchaikovsky.mp3", "start": 0, "words": ["tchaikovsky"]},
]


def pick_piece(command):
    low = (command or "").lower()
    for piece in PIECES:
        if any(w in low for w in piece["words"]):
            return piece
    return next(p for p in PIECES if p["file"] == DEFAULT_PIECE)


def violin_frames(seconds):
    """Bow for `seconds`: the play_violin keyframes with as many bow strokes as fit."""
    intro, bows, outro = GESTURES["play_violin"][0], GESTURES["play_violin"][1:3], GESTURES["play_violin"][-2:]
    strokes = max(1, round(seconds * 1000 / sum(ms for ms, _ in bows)))
    return [intro] + bows * strokes + outro
PART_JOINTS = {"left_arm": ["left_arm"], "right_arm": ["right_arm"], "both_arms": ["left_arm", "right_arm"],
               "left_leg": ["left_leg"], "right_leg": ["right_leg"]}
ARM_POS = {"up": 170, "middle": 90, "down": 10}
LEG_POS = {"up": 85, "middle": 45, "down": 0}


def clamp(joint, value):
    lo, hi = LIMITS[joint]
    return max(lo, min(hi, float(value)))


def move(ms, joints, src="llm"):
    """Send one keyframe to the virtual puppet and wait for it to finish."""
    with state_lock:
        for j, v in joints.items():
            pose[j] = clamp(j, v)
        msg = {"t": "pose", "joints": dict(pose), "ms": ms, "face": face, "src": src}
    publish(T_PUPPET, msg)
    send_targets()
    sleep_interruptible(ms / 1000)


def set_face(name):
    global face
    face = name
    publish(T_PUPPET, {"t": "face", "face": name, "src": "llm"})
    bridge_call("set_face", FACE_IDS.get(name, 7))


def sleep_interruptible(seconds):
    end = time.time() + seconds
    while time.time() < end and not stop_event.is_set():
        time.sleep(0.05)


# ---------------------------------------------------------------- bridge ----
bridge_lock = threading.Lock()
bridge_ok = True


def bridge_call(name, *args):
    global bridge_ok
    try:
        with bridge_lock:
            result = Bridge.call(name, *args)
        bridge_ok = True
        return result
    except Exception as exc:  # the MCU link can drop; keep going without the matrix
        bridge_ok = False
        print(f"Bridge call {name} failed: {exc}", flush=True)
        return None


def matrix_text(text, max_wait=None):
    """Show text on the LED matrix and chest screen, and in the page's speech bubble.

    Waits until the matrix has scrolled it (or max_wait seconds, then carries on while
    it finishes scrolling)."""
    # The matrix font is ASCII only: emoji and accents would draw as junk.
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "-"),
                 ("\u2013", "-"), ("\u2026", "...")):
        text = text.replace(a, b)
    text = text.strip()[:120].encode("ascii", "replace").decode() or "?"
    publish(T_PUPPET, {"t": "text", "text": text, "src": "llm"})
    if bridge_call("show_text", text) is None and not bridge_ok:
        return False
    deadline = time.time() + 4 + 0.6 * len(text)   # ~6 columns per char at 70 ms
    if max_wait is not None:
        deadline = min(deadline, time.time() + max_wait)
    time.sleep(0.3)
    while time.time() < deadline and not stop_event.is_set():
        busy = bridge_call("busy")
        if busy is None or int(busy) == 0:
            break
        time.sleep(0.2)
    return bridge_ok


def say(text, max_wait=3):
    """Chris's own words (quips, brags, refusals): screens + speech bubble, held ~3 s."""
    return matrix_text(text, max_wait)


# -------------------------------------------------------------- hardware ----
# The sketch does the servo control (see sketch.ino); Python sends it targets and
# keeps the calibration file.
SERVOS = ["head", "left_arm", "right_arm", "left_leg", "right_leg"]
CALIB_FILE = os.path.join(APP_DIR, "servo_calib.json")
hw = {"state": None,          # last get_state() from the sketch
      "calib_until": 0.0,     # the calibration page is in control until then
      "page_until": 0.0,      # the calibration page is open: stream the state to it
      "fault": "", "last_sent": 0.0}


def pose_targets(p):
    """Puppet pose in degrees -> servo targets: head in degrees, limbs 0 (home) .. 1 (top)."""
    def frac(v, lo, hi):
        return round(max(0.0, min(1.0, (v - lo) / (hi - lo))), 3)
    return [round(p["head"], 1), frac(p["left_arm"], 10, 170), frac(p["right_arm"], 10, 170),
            frac(p["left_leg"], 0, 85), frac(p["right_leg"], 0, 85)]


def send_targets():
    if time.time() < hw["calib_until"]:
        return
    with state_lock:
        t = pose_targets(pose)
    hw["last_sent"] = time.time()
    bridge_call("set_targets", ",".join(str(v) for v in t))


def load_calib():
    """Push the saved calibration to the sketch. Returns True if there was one."""
    try:
        with open(CALIB_FILE) as f:
            cal = json.load(f)
    except (OSError, ValueError):
        return False
    bridge_call("set_speed", int(cal.get("speed", 150)))
    bridge_call("set_gyro_sign", int(cal.get("gyro_sign", -1)))
    for ch, name in enumerate(SERVOS):
        c = cal.get("servos", {}).get(name)
        if c:
            typ = 1 if c.get("type", "180") == "180" else 0
            bridge_call("set_config", f"{ch},{c['stop']},{c['sign']},{c['t_pos']},{c['t_neg']},{c['lo']},{c['hi']},"
                                      f"{typ},{c.get('mid', 1500)},{c.get('a_lo', 0)},{c.get('a_hi', 0)}")
    log(f"servo calibration loaded from {CALIB_FILE}")
    return True


def save_calib():
    st = get_hw_state()
    if not st:
        return "no answer from the sketch, nothing saved"
    cal = {"speed": st["spd"], "gyro_sign": st["gs"], "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
           "servos": {name: {"type": "180" if st["typ"][i] else "360",
                             "stop": st["stop"][i], "sign": st["sign"][i], "t_pos": st["tp"][i],
                             "t_neg": st["tn"][i], "lo": st["lo"][i], "hi": st["hi"][i],
                             "mid": st["mid"][i], "a_lo": st["alo"][i], "a_hi": st["ahi"][i]}
                      for i, name in enumerate(SERVOS)}}
    with open(CALIB_FILE, "w") as f:
        json.dump(cal, f, indent=1)
    publish(T_CALIB_SAVED, cal, retain=True)     # a backup copy on the broker
    log(f"servo calibration saved to {CALIB_FILE}")
    return "saved"


def get_hw_state():
    raw = bridge_call("get_state")
    try:
        st = json.loads(raw) if raw else None
    except ValueError:
        st = None
    hw["state"] = st
    return st


def wait_settled(timeout):
    """Wait (up to timeout s) for the servos to reach their targets."""
    end = time.time() + timeout
    while time.time() < end and not stop_event.is_set():
        st = get_hw_state()
        if not st or not st["mov"]:
            return
        time.sleep(0.2)


def hardware_thread():
    """Watch the sketch: reload the calibration if it restarted, report faults,
    and stream its state to the calibration page while that is open."""
    bridge_call("stop_all")
    while True:
        calibrating = time.time() < max(hw["calib_until"], hw["page_until"])
        st = get_hw_state()
        if st:
            if not st["cfg"] and load_calib():    # first start, or the sketch restarted
                send_targets()
            if st["fault"] != hw["fault"]:
                hw["fault"] = st["fault"]
                if st["fault"]:
                    log(f"servo fault: {st['fault']}")
            if calibrating:
                publish(T_CALIB_STATE, {"t": "state", **st})
        time.sleep(0.2 if calibrating else 1.0)


def calib_reply(text):
    publish(T_CALIB_STATE, {"t": "msg", "text": text})
    log(f"calib: {text}")


def handle_calib(text):
    """Commands from web/calib.html. While it is open, poses don't move the servos."""
    try:
        m = json.loads(text)
        cmd, ch = m.get("cmd"), int(m.get("ch", 0))
    except (ValueError, TypeError, AttributeError):
        return
    if not 0 <= ch < len(SERVOS):
        return
    name = SERVOS[ch].replace("_", " ")
    hw["page_until"] = time.time() + 15
    if cmd == "get":            # the page's keep-alive: show the state, don't take control
        return
    if cmd != "done":           # any real calibration action takes the servos from the poses
        hw["calib_until"] = time.time() + 120
    if cmd == "jog":
        bridge_call("jog", ch, int(m.get("dir", 0)))
    elif cmd == "home":
        r = bridge_call("mark_home", ch)
        calib_reply({1: f"{name}: home set here" if ch else "head: center set here (set both limits again)",
                     2: f"{name}: home set, and the time down measured"}.get(
            r, f"{name}: not taken. Move it with - / + first"))
    elif cmd == "top":
        r = bridge_call("mark_top", ch)
        st = hw["state"] or {}
        positional = bool(st.get("typ", [0] * 5)[ch])
        calib_reply({2: f"{name}: top set" + ("" if positional else
                        ", time up measured. Now hold - back down to home and press Home."),
                     3: "head: right limit set", 4: "head: left limit set"}.get(
            r, "head: set the center first, then turn it further from center" if ch == 0 else
               f"{name}: not taken. Press Home at the bottom first, then move it further up"))
    elif cmd == "type":
        positional = bool(m.get("positional"))
        bridge_call("set_type", ch, 1 if positional else 0)
        calib_reply(f"{name}: now a {'180 (SG90)' if positional else '360 (continuous)'} servo, "
                    "calibration cleared. Its first - / + press moves it to the middle of its range."
                    if positional else f"{name}: now a 360 (continuous) servo, calibration cleared.")
    elif cmd == "trim":
        bridge_call("set_trim", ch, int(m["us"]))
    elif cmd == "test_stop":
        st = hw["state"] or get_hw_state()
        if st:
            bridge_call("spin", ch, st["stop"][ch], 2000)
    elif cmd == "reverse":
        bridge_call("set_reverse", ch, 1 if m.get("on") else 0)
    elif cmd == "speed":
        bridge_call("set_speed", int(m["us"]))
        calib_reply("speed changed: re-measure the arms and legs (home -> top -> home)")
    elif cmd == "gyro_flip":
        bridge_call("set_gyro_sign", 1 if m.get("on") else -1)   # default: MPU z down
    elif cmd == "goto":
        st = get_hw_state()
        if st:
            t = list(st["tgt"])
            t[ch] = float(m["value"])
            bridge_call("set_targets", ",".join(str(v) for v in t))
    elif cmd == "stop":
        bridge_call("stop_all")
    elif cmd == "pause_imu":        # before a redeploy (see pause_imu in sketch.ino)
        bridge_call("pause_imu", int(m.get("s", 60)))
        calib_reply(f"gyro paused for {int(m.get('s', 60))} s")
    elif cmd == "save":
        calib_reply(save_calib())
    elif cmd == "done":
        hw["calib_until"] = 0
        send_targets()
        calib_reply("calibration closed: poses drive the servos again")


# ------------------------------------------------------------------ info ----
def cpu_temperature():
    temps = []
    base = "/sys/class/thermal"
    try:
        for zone in os.listdir(base):
            try:
                with open(f"{base}/{zone}/temp") as f:
                    temps.append(int(f.read().strip()) / 1000)
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    return round(max(temps), 1) if temps else None


def status_dict():
    with state_lock:
        s = dict(state)
        s["pose"] = {j: round(v) for j, v in pose.items()}
        s["face"] = face
    s.update({
        "running": True,
        "name": "Chris the Marionette",
        "uptime_s": round(time.time() - START),
        "queued": cmd_queue.qsize(),
        "matrix_ok": bridge_ok,
        "hardware": hw_summary(),
        "cpu_temp_c": cpu_temperature(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return s


def hw_summary():
    st = hw["state"]
    if not st:
        return {"sketch": "not answering"}
    return {"servo_driver": bool(st["pca"]), "imu": bool(st["mpu"]), "chest_screen": bool(st["oled"]),
            "calibrated": {name: bool(st["rdy"][i]) for i, name in enumerate(SERVOS)},
            "head_measured_deg": st["pos"][0] if st["mpu"] else None,
            "fault": st["fault"]}


# Chris adds a little attitude after the value itself, so the number still comes first.
SASS = {
    "yaw": ["Eyes up here.", "I look where I please.", "Not that you asked nicely."],
    "temperature": ["Hot, I know.", "Running warm, thinking hard.", "Still cooler than you."],
    "time": ["Late for something?", "Time flies when you're puppeteering.", "Get a watch."],
    "uptime": ["And not one break.", "Never tired, always fabulous."],
    "status": ["Thanks for checking in.", "Living my best string life."],
    "skills": ["Talented, I know."],
    "best_sport": ["Did you not see my throw?", "Was that a real question?", "Next question, please."],
    "best_instrument": ["Have you not heard me play?", "Ask Tchaikovsky.", "Was that even a question?"],
    "location": ["The hills are alive, darling.", "Wish you were here. Mostly.", "Come visit. Bring strudel."],
}


def screen_text(what, value):
    """Short version of a report for the screens: the number, not the explanation."""
    if what == "pose":
        p = json.loads(value)
        return f"head {p['head']} arms {p['left_arm']}/{p['right_arm']} legs {p['left_leg']}/{p['right_leg']}"
    if what == "location":
        return "Austria, Wilder Kaiser mountains"
    if what == "skills":
        return f"9 skills, {len(planner.GESTURES)} gestures"
    if what == "status":                  # the state is always "doing" mid-plan: show health instead
        st = hw["state"]
        if not st:
            return "status: no servos"
        return f"status: {st['fault'][:30]}" if st["fault"] else "status: all good"
    return re.sub(r"\s*\(.*?\)", "", value)[:40]


def sassy(what, value):
    lines = SASS.get(what)
    return f"{value}. {random.choice(lines)}" if lines else value


def info_value(what):
    with state_lock:
        p = {j: round(v) for j, v in pose.items()}
    if what == "yaw":
        st = hw["state"]
        if st and st["mpu"] and st["rdy"][0]:
            return f"yaw {round(st['pos'][0])} deg (measured by the gyro in my head)"
        return f"yaw {p['head']} deg"
    if what == "pose":
        return json.dumps(p)
    if what == "temperature":
        t = cpu_temperature()
        return f"CPU {t} C" if t is not None else "temperature unavailable"
    if what == "time":
        return time.strftime("%H:%M:%S")
    if what == "uptime":
        return f"up {round(time.time() - START)} s"
    if what == "status":
        s = status_dict()
        return f"{s['state']} {s['detail']}".strip()
    if what == "best_sport":
        return "Frisbee. Obviously"
    if what == "best_instrument":
        return "The violin. Obviously"
    if what == "location":               # the page's backdrop: the Kaisertal under the Wilder Kaiser
        return "I'm in Austria, in the Wilder Kaiser mountains (the Kaisertal valley in Tyrol)"
    if what == "skills":
        return ("show_text, gesture (" + ", ".join(planner.GESTURES) + "), turn_head, move_part, face, "
                "wait, send_mqtt, report")
    return "unknown"


# ------------------------------------------------------------------ mqtt ----
client = None
mqtt_connected = threading.Event()


def publish(topic, payload, retain=False):
    if client is None:
        return
    if not isinstance(payload, str):
        payload = json.dumps(payload)
    client.publish(topic, payload, qos=0, retain=retain)


def log(line):
    print(line, flush=True)
    publish(T_LOG, f"{time.strftime('%H:%M:%S')} {line}")


def resolve_topic(topic):
    topic = (topic or "").strip().strip("/")
    if not topic or topic.lower() == "reply" or "#" in topic or "+" in topic:
        return T_REPLY
    return topic


def on_connect(c, userdata, flags, reason_code, properties):
    log(f"MQTT connected via {state['mqtt_route']} ({reason_code})")
    c.subscribe([(T_CMD, 0), (T_STATUS, 0), (T_LIVE, 0), (T_CALIB, 0)])
    mqtt_connected.set()
    publish_status()


def on_disconnect(c, userdata, flags, reason_code, properties):
    mqtt_connected.clear()
    print(f"MQTT disconnected ({reason_code})", flush=True)


def on_message(c, userdata, msg):
    text = msg.payload.decode("utf-8", "replace").strip()
    if msg.topic == T_LIVE:
        handle_live(text)
        return
    if msg.topic == T_CALIB:
        handle_calib(text)
        return
    if msg.topic == T_STATUS:
        if not text.startswith("{"):        # a request, not our own heartbeat
            publish_status()
        return
    if not text:
        return
    low = text.lower()
    if low in ("/status", "status", "status?"):
        publish_status()
        return
    if low in ("/stop", "stop", "freeze"):
        stop_event.set()
        bridge_call("stop_all")
        drained = 0
        while not cmd_queue.empty():
            cmd_queue.get_nowait()
            drained += 1
        log(f"STOP: abandoned current plan, cleared {drained} queued commands")
        publish(T_REPLY, "Fine. Stopped.")
        threading.Thread(target=say, args=("Fine. Stopped.", 0), daemon=True).start()
        return
    if low.startswith("/model"):
        want = low.split()[-1]
        if want in MODELS:
            threading.Thread(target=start_llm, args=(want,), daemon=True).start()
        else:
            publish(T_REPLY, f"Models: {', '.join(MODELS)} (now {state['model']})")
        return
    try:
        cmd_queue.put_nowait(text)
        log(f"queued: {text!r} ({cmd_queue.qsize()} waiting)")
    except queue.Full:
        publish(T_REPLY, "I'm busy and my queue is full (5). Take a number and try again.")
        log(f"queue full, dropped {text!r}")


def handle_live(text):
    """Pose from the webcam page; only taken when the LLM isn't moving the doll."""
    global last_live
    if state["state"] == "doing":
        return
    try:
        msg = json.loads(text)
        with state_lock:
            for j, v in msg.get("joints", {}).items():
                if j in LIMITS:
                    pose[j] = clamp(j, v)
        last_live = time.time()
        if last_live - hw["last_sent"] > 0.1:     # the webcam sends ~30/s; servos need 10/s
            send_targets()
    except (ValueError, TypeError, AttributeError):
        pass


def publish_status():
    publish(T_STATUS, status_dict(), retain=True)


def mqtt_routes():
    """Where to reach the broker, best first.

    At school the board is on Wi-Fi and talks to test.mosquitto.org directly
    (websockets on 8080, as the assignment says, or plain MQTT on 1883). With no
    Wi-Fi, the laptop relays over USB: see tools/README.md.
    """
    routes = [("test.mosquitto.org", 8080, "websockets"), ("test.mosquitto.org", 1883, "tcp")]
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                parts = line.split()
                if parts[1] == "00000000":
                    gw = socket.inet_ntoa(int(parts[2], 16).to_bytes(4, "little"))
                    routes.append((gw, 18830, "tcp"))
                    break
    except OSError:
        pass
    return routes


def mqtt_thread():
    global client
    while True:
        for host, port, transport in mqtt_routes():
            try:
                socket.create_connection((host, port), timeout=4).close()
            except OSError:
                continue
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                            client_id=f"chris-marionette-{os.getpid()}-{int(time.time())}",
                            transport=transport)
            if transport == "websockets":
                c.ws_set_options(path="/")
            c.on_connect, c.on_disconnect, c.on_message = on_connect, on_disconnect, on_message
            state["mqtt_route"] = f"{transport}://{host}:{port}"
            try:
                c.connect(host, port, keepalive=30)
            except Exception as exc:
                print(f"MQTT connect to {host}:{port} failed: {exc}", flush=True)
                continue
            client = c
            c.loop_start()
            # Stay on this route while it works (paho reconnects by itself);
            # give up on it after 60 s without a connection.
            last_ok = time.time()
            while time.time() - last_ok < 60:
                time.sleep(2)
                if mqtt_connected.is_set():
                    last_ok = time.time()
            c.loop_stop()
            try:
                c.disconnect()
            except Exception:
                pass
            client = None
        print("no MQTT broker reachable, retrying", flush=True)
        time.sleep(5)


def heartbeat_thread():
    while True:
        time.sleep(10)
        if mqtt_connected.is_set():
            publish_status()


# ------------------------------------------------------------------- llm ----
llm_proc = None
llm_lock = threading.Lock()


def start_llm(which=None):
    """(Re)start llama-server with the chosen model and warm up its prompt cache."""
    global llm_proc
    with llm_lock:
        if which is None:
            try:
                which = open(MODEL_FILE).read().strip()
            except OSError:
                which = "big"
            if which not in MODELS:
                which = "big"
        with state_lock:
            state["llm_ready"] = False
            state["model"] = MODELS[which]
        if llm_proc and llm_proc.poll() is None:
            llm_proc.terminate()
            llm_proc.wait(timeout=10)
        try:
            with open(MODEL_FILE, "w") as f:
                f.write(which)
        except OSError:
            pass
        set_state("warming up", f"loading {MODELS[which]}")
        env = dict(os.environ, LD_LIBRARY_PATH=f"{APP_DIR}/bin")
        llm_proc = subprocess.Popen(
            [f"{APP_DIR}/bin/llama-server", "-m", f"{APP_DIR}/models/{MODELS[which]}",
             "--host", "127.0.0.1", "--port", "8081", "-t", "4", "-c", "2048", "-np", "1",
             "--no-webui", "--slot-save-path", f"{LLM_CACHE}/"],
            env=env, stdout=open("/tmp/llama.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(180):
            if planner.server_ready():
                break
            if llm_proc.poll() is not None:
                set_state("error", "llama-server exited, see /tmp/llama.log")
                return
            time.sleep(1)
        bridge_call("set_face", FACE_IDS["thinking"])
        # Reading the system prompt takes ~3.5 min on the UNO Q. The first time,
        # save what the model built while reading it (its key/value cache) to a
        # file; on later starts load that file instead of reading again.
        name = planner.cache_name(MODELS[which])
        t0 = time.time()
        restored = False
        if os.path.exists(f"{LLM_CACHE}/{name}"):
            set_state("warming up", "loading the saved system prompt")
            try:
                planner.slot("restore", name)
                restored = True
            except Exception as exc:
                log(f"couldn't load the saved prompt ({exc}); reading it instead")
        if not restored:
            set_state("warming up", "reading the system prompt (saved for next time)")
        try:
            planner.plan("reset", max_tokens=30)
            log(f"LLM ready: {MODELS[which]} (warm-up {time.time() - t0:.0f} s, "
                f"{'loaded saved prompt' if restored else 'read the prompt'})")
            if not restored:
                planner.slot("save", name)
                for old in os.listdir(LLM_CACHE):      # saves for older prompts
                    if old != name:
                        os.remove(f"{LLM_CACHE}/{old}")
        except Exception as exc:
            log(f"LLM warm-up failed: {exc}")
        with state_lock:
            state["llm_ready"] = True
        bridge_call("set_face", FACE_IDS["idle"])
        set_state("idle")
        publish_status()


# ---------------------------------------------------------------- skills ----
def run_step(i, n, step):
    skill = step.get("skill")
    set_state("doing", f"step {i}/{n}: {skill} {json.dumps({a: b for a, b in step.items() if a != 'skill'})}")
    if skill == "show_text":
        ok = matrix_text(str(step.get("text", "")))
        return f"showed {step.get('text')!r}" + ("" if ok else " (matrix not answering)")
    if skill == "gesture":
        name = step.get("name")
        prop, release = PROPS.get(name, (None, None))
        frames = GESTURES.get(name, [])
        hold = {"t": "prop", "prop": prop, "action": "hold", "src": "llm"}
        if prop == "violin":
            piece = pick_piece(state["last_command"])
            hold.update(music=piece["file"], start=piece["start"])
            frames = violin_frames(VIOLIN_SECONDS)
        if prop:
            publish(T_PUPPET, hold)
        if prop:                        # the prop on the chest screen and LED matrix while he uses it
            bridge_call("set_face", FACE_IDS[prop])
        try:
            for i, (ms, joints) in enumerate(frames):
                if stop_event.is_set():
                    break
                move(ms, joints)
                if prop and i == release:
                    publish(T_PUPPET, {"t": "prop", "prop": prop, "action": "release", "src": "llm"})
        finally:
            if prop:
                publish(T_PUPPET, {"t": "prop", "prop": None, "src": "llm"})
            if prop:
                bridge_call("set_face", FACE_IDS.get(face, 7))
        return f"did {name}" + (f" ({hold['music']})" if prop == "violin" else "")
    if skill == "turn_head":
        move(500, {"head": step.get("angle", 0)})
        return f"head at {round(pose['head'])} deg"
    if skill == "move_part":
        part, pos = step.get("part"), step.get("position")
        table = ARM_POS if "arm" in part else LEG_POS
        move(500, {j: table[pos] for j in PART_JOINTS.get(part, [])})
        return f"{part} {pos}"
    if skill == "face":
        set_face(step.get("name", "happy"))
        return f"face {step.get('name')}"
    if skill == "wait":
        sleep_interruptible(min(10, max(0, int(step.get("seconds", 1)))))
        return f"waited {step.get('seconds')} s"
    if skill == "send_mqtt":
        topic = resolve_topic(step.get("topic"))
        message = str(step.get("message", ""))
        publish(topic, message)
        if message.strip():
            say(message)
        return f"sent {message!r} on {topic}"
    if skill == "report":
        what = step.get("what")
        topic = resolve_topic(step.get("topic"))
        raw = info_value(what)
        value = sassy(what, raw)
        publish(topic, value)
        quip = value[len(raw):].lstrip(". ")     # sassy() puts the quip after the value
        shown = screen_text(what, raw) + (f". {quip}" if quip else "")
        ok = say(shown, max_wait=6)             # screens + speech bubble
        return f"reported {value!r} on {topic}, showed {shown!r}" + ("" if ok else " (screens not answering)")
    if skill == "refuse":
        reason = step.get("reason") or "I can't do that."
        set_face("sad")
        for ms, joints in GESTURES["shrug"]:
            move(ms, joints)
        publish(T_REPLY, f"Nope. {reason}")
        say(f"Nope. {reason}")
        return f"refused: {reason}"
    return f"skipped unknown skill {skill!r}"


def handle_command(command):
    stop_event.clear()
    if time.time() - last_live > 1.0:     # nobody is puppeteering: start from rest, not a stale hand pose
        with state_lock:
            pose.update(REST)
        send_targets()
    with state_lock:
        state["last_command"] = command
    set_state("thinking", f"planning {command!r}")
    set_face("thinking")
    publish(T_LLM, {"t": "start", "cmd": command, "model": state["model"]})

    def on_token(piece, top):
        publish(T_LLM, {"t": "tok", "tok": piece, "top": top})

    try:
        plan, info = planner.plan(command, on_token=on_token)
    except Exception as exc:
        plan, info = None, {"error": str(exc)}
        if llm_proc is None or llm_proc.poll() is not None:   # the model crashed: bring it back
            log(f"LLM not running ({exc}); restarting it")
            threading.Thread(target=start_llm, daemon=True).start()
    steps, notes = planner.guardrails(command, plan)
    publish(T_LLM, {"t": "end", "plan": plan, "steps": steps, "notes": notes, "info": info})
    log(f"plan for {command!r}: {json.dumps(steps)} ({info.get('seconds')} s) {'; '.join(notes)}")
    with state_lock:
        state["last_plan"] = steps
    if not steps:
        steps = [{"skill": "refuse", "reason": "I didn't understand that command."}]
    results = []
    for i, step in enumerate(steps, 1):
        if stop_event.is_set():
            results.append("stopped")
            break
        try:
            results.append(run_step(i, len(steps), step))
        except Exception as exc:
            results.append(f"step {i} failed: {exc}")
    wait_settled(3)                       # let the real limbs catch up with the plan
    chose_face = any(s.get("skill") == "face" for s in steps)
    if steps[0].get("skill") != "refuse" and not chose_face:
        set_face("happy")                 # a face the user asked for stays; otherwise he looks pleased
    summary = "; ".join(results)
    with state_lock:
        state["last_result"] = summary
        state["commands_done"] += 1
    log(f"done {command!r}: {summary}")
    set_state("idle")
    publish_status()
    shown = face

    def back_to_idle():                   # unless another command changed the face meanwhile
        if state["state"] == "idle" and face == shown:
            set_face("idle")
    threading.Timer(8 if chose_face else 1.5, back_to_idle).start()


def worker_thread():
    while True:
        command = cmd_queue.get()
        while not state["llm_ready"]:
            time.sleep(0.5)
        try:
            handle_command(command)
        except Exception as exc:
            log(f"command {command!r} crashed: {exc}")
            set_state("idle")


webserver.start(log)      # the web pages, served from the board
threading.Thread(target=mqtt_thread, daemon=True).start()
threading.Thread(target=heartbeat_thread, daemon=True).start()
threading.Thread(target=start_llm, daemon=True).start()
threading.Thread(target=worker_thread, daemon=True).start()
threading.Thread(target=hardware_thread, daemon=True).start()

App.run()
