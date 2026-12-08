#!/bin/sh
# Give the UNO Q a path to test.mosquitto.org through this laptop, over USB.
# Only needed when the board has no Wi-Fi. Leave this running; Ctrl+C stops it.
#   board (any interface, so the app's container can use it) :18830
#     -> adb reverse -> laptop 127.0.0.1:18830 -> test.mosquitto.org:1883
HERE="$(cd "$(dirname "$0")" && pwd)"
adb reverse tcp:18830 tcp:18830
exec python3 "$HERE/tcp_relay.py" 127.0.0.1 18830 test.mosquitto.org 1883
