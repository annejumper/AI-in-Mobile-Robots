"""Prints the sketch's hardware test report whenever it changes (see sketch/sketch.ino)."""
import threading
import time

from arduino.app_utils import App, Bridge


def watch():
    last = None
    while True:
        try:
            report = Bridge.call("report")
        except Exception as e:                      # sketch still starting
            report = f"(waiting for the sketch: {e})"
        if report != last:
            print("\n" + report, flush=True)
            last = report
        time.sleep(0.5)


threading.Thread(target=watch, daemon=True).start()
App.run()
