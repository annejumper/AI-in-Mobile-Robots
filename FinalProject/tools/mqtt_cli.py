#!/usr/bin/env python3
"""Talk to Chris from a laptop: send one command and print everything that comes back.

    python3 mqtt_cli.py "wave your right arm and tell me your yaw"
    python3 mqtt_cli.py /status
    python3 mqtt_cli.py --listen            # just watch ME193/q/anne/# (and fred)
Needs:  pip install paho-mqtt
"""
import sys
import time

import paho.mqtt.client as mqtt

BASE = "ME193/q/anne"
args = sys.argv[1:]
listen_only = "--listen" in args
wait_s = 90
extra = ["fred"]                       # the professor's example reply topic
command = " ".join(a for a in args if not a.startswith("--"))
start = time.time()


def on_connect(c, u, f, rc, p):
    c.subscribe([(f"{BASE}/#", 0)] + [(t, 0) for t in extra])
    if command:
        c.publish(f"{BASE}/cmd", command)
        print(f"[{0:5.1f}s] sent: {command}", flush=True)


def on_message(c, u, m):
    if m.topic.endswith("/llm") or m.topic.endswith("/puppet"):
        return
    if m.topic.endswith("/status") and command != "/status" and not listen_only:
        return
    print(f"[{time.time() - start:5.1f}s] {m.topic}: {m.payload.decode()[:400]}", flush=True)
    if m.topic.endswith("/log") and m.payload.decode().split(" ", 1)[-1].startswith("done") and not listen_only:
        c.disconnect()


c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
c.on_connect, c.on_message = on_connect, on_message
c.connect("test.mosquitto.org", 8080)
c.loop_start()
end = start + (10 ** 9 if listen_only else (8 if command == "/status" else wait_s))
while time.time() < end and (c.is_connected() or time.time() - start < 5):
    time.sleep(0.2)
c.loop_stop()
