// One servo's calibration and live state (see sketch.ino).
#pragma once
#include <Arduino.h>

struct Servo5 {
  // calibration
  int stopUs = 1500;     // pulse at which this servo stands still (trim)
  int sign = 1;          // -1 if a pulse above stopUs turns it the "minus" way
  float tPos = 0;        // limbs: ms from home to top at speedUs (0 = not measured)
  float tNeg = 0;        // limbs: ms from top back to home
  float lo = 0, hi = 1;  // limbs: 0 (home) .. 1 (top); head: limits in degrees
  bool homed = false;
  // live
  float pos = 0;         // limbs: dead-reckoned 0..1; head: degrees from the gyro
  float target = 0;
  int dir = 0;           // what it did over the last 10 ms: -1, 0 (still or a test spin), +1
  bool tracking = false; // dir comes from moving to the target (not a jog)
  bool hold = true;      // after a jog or a mark, stay put until the next set_targets
  int outUs = -1;        // pulse the PCA9685 is sending (0 = off, -1 = unknown)
  unsigned long driveStart = 0;
  int jogDir = 0; unsigned long jogUntil = 0;
  int spinUs = 0; unsigned long spinUntil = 0;
  float runPlus = 0, runMinus = 0;       // ms driven + and - since the last mark
  char mark = '-';                       // last mark: H(ome), T(op) or -
  bool moving = false;
  // 180 (positional) servos
  bool positional = true;                // all five are SG90s (2026-12-13); calib.html can switch one to 360
  float cur = 0;                         // pulse being sent now, us (0 = none yet: servo limp)
  float mid = 1500;                      // head: pulse facing forward
  float aLo = 0, aHi = 0;                // head: angle (deg) at the lo / hi pulse
  uint8_t marks = 0;                     // 1 home/center, 2 top/right, 4 left
};
