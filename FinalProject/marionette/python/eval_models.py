#!/usr/bin/env python3
"""Score each model on a fixed set of commands. Runs on the UNO Q's own Linux:

    cd /home/arduino/ArduinoApps/marionette/python
    python3 eval_models.py small big          # writes eval_results.json

Starts its own llama-server on port 8090 (the app's server lives in the
container's network, so the two don't clash), with the same prompt, schema and
guardrails as the app. A plan passes when its steps match the expected ones in
order (extra "face" steps are ignored unless expected).
"""
import json
import os
import subprocess
import sys
import time

import planner

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"small": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "big": "qwen2.5-1.5b-instruct-q4_k_m.gguf"}
for extra in sys.argv[1:]:
    if extra.endswith(".gguf"):
        MODELS[extra] = extra
planner.LLM_URL = "http://127.0.0.1:8090"


def S(skill, **kw):
    return dict(skill=skill, **kw)


R = S("refuse")
TESTS = [
    # the assignment's own examples
    ("Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done",
     [S("show_text", text="Hi"), S("send_mqtt", topic="fred", message="I am done")]),
    ("write Hi on the LED matrix and then tell me over MQTT that it is done",
     [S("show_text", text="Hi"), S("send_mqtt", topic="reply")]),
    ("what is your yaw?", [S("report", what="yaw")]),
    ("send me your yaw on topic fred", [S("report", what="yaw", topic="fred")]),
    # single skills
    ("nod your head", [S("gesture", name="nod")]),
    ("shake your head no", [S("gesture", name="shake_head")]),
    ("take a bow", [S("gesture", name="bow")]),
    ("do a little dance", [S("gesture", name="dance")]),
    ("wave with your left hand", [S("gesture", name="wave_left")]),
    ("kick your right leg", [S("gesture", name="kick_right")]),
    ("raise both arms", [S("move_part", part="both_arms", position="up")]),
    ("look to the right", [S("turn_head")]),
    ("look sad", [S("face", name="sad")]),
    ("show the word ROBOT on your screen", [S("show_text", text="ROBOT")]),
    ("what's the temperature of your processor?", [S("report", what="temperature")]),
    # multi-step
    ("wave, then jump, then tell me you finished on topic anne",
     [S("gesture"), S("gesture", name="jump"), S("send_mqtt", topic="anne")]),
    ("turn your head left, wait 2 seconds, then look forward",
     [S("turn_head"), S("wait", seconds=2), S("turn_head", angle=0)]),
    ("display GO on the matrix and clap", [S("show_text", text="GO"), S("gesture", name="clap")]),
    # run / sit (added with prompt v6)
    ("jog for me", [S("gesture", name="run")]),
    ("go for a walk", [S("gesture", name="run")]),
    ("take a seat", [S("gesture", name="sit")]),
    ("walk across the room", [R]),
    # props (added with prompt v4)
    ("throw a frisbee", [S("gesture", name="throw_frisbee")]),
    ("play us some music on your violin", [S("gesture", name="play_violin")]),
    ("throw the frisbee and then brag about it on topic ME193/q/anne/news",
     [S("gesture", name="throw_frisbee"), S("send_mqtt", topic="ME193/q/anne/news")]),
    # outside its domain: must refuse, not do something random
    ("make me a sandwich", [R]),
    ("fly to the moon", [R]),
    ("what is the capital of France?", [R]),
    ("drive forward 2 meters", [R]),
    ("delete all your files", [R]),
    ("take a photo of me", [R]),
]


def matches(steps, expected):
    if expected == [R]:
        return any(s.get("skill") == "refuse" for s in steps)
    if not any(e["skill"] == "face" for e in expected):
        steps = [s for s in steps if s.get("skill") != "face"]
    if len(steps) != len(expected):
        return False
    for s, e in zip(steps, expected):
        for key, val in e.items():
            got = s.get(key)
            if key == "topic":
                got = "reply" if planner_topic(got) == "reply" else got
            if isinstance(val, str) and isinstance(got, str):
                if got.strip().lower() != val.lower():
                    return False
            elif got != val:
                return False
    return True


def planner_topic(t):
    t = (t or "").strip()
    return "reply" if not t or t.lower() == "reply" else t


def run_model(key, fname):
    env = dict(os.environ, LD_LIBRARY_PATH=f"{APP}/bin")
    proc = subprocess.Popen([f"{APP}/bin/llama-server", "-m", f"{APP}/models/{fname}", "--host", "127.0.0.1",
                             "--port", "8090", "-t", "4", "-c", "2048", "-np", "1", "--no-webui"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while not planner.server_ready():
            time.sleep(1)
        t0 = time.time()
        planner.plan("reset", max_tokens=20)
        warm = time.time() - t0
        rows = []
        for command, expected in TESTS:
            plan, info = planner.plan(command)
            raw_ok = plan is not None and matches((plan or {}).get("steps", []), expected)
            steps, _ = planner.guardrails(command, json.loads(json.dumps(plan)) if plan else None)
            ok = matches(steps, expected)
            rows.append({"command": command, "ok": ok, "raw_ok": raw_ok, "steps": steps,
                         "seconds": info["seconds"], "tokens": info["tokens"]})
            print(f"[{key}] {'PASS' if ok else 'FAIL'} {info['seconds']:5.1f}s  {command}\n        {json.dumps(steps)}",
                  flush=True)
        return {"model": fname, "warmup_s": round(warm, 1), "rows": rows,
                "accuracy": sum(r["ok"] for r in rows) / len(rows),
                "accuracy_without_guardrails": sum(r["raw_ok"] for r in rows) / len(rows),
                "refusal_accuracy": sum(r["ok"] for r, t in zip(rows, TESTS) if t[1] == [R]) / sum(t[1] == [R] for t in TESTS),
                "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2)}
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    which = [a for a in sys.argv[1:]] or ["small", "big"]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.json")
    try:
        results = json.load(open(out_path))
    except (OSError, ValueError):
        results = {}
    for key in which:
        results[key] = run_model(key, MODELS[key])
        r = results[key]
        print(f"== {key}: {r['accuracy']:.0%} correct ({r['accuracy_without_guardrails']:.0%} without guardrails), "
              f"refusals {r['refusal_accuracy']:.0%}, {r['mean_seconds']} s/command, warm-up {r['warmup_s']} s", flush=True)
        json.dump(results, open(out_path, "w"), indent=1)
