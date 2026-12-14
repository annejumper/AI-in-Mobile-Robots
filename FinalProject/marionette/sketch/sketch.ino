// Chris the Marionette: the microcontroller side.
//
// Drives the five servos, reads the MPU-6050 in Chris's head, and shows his face on the
// LED matrix and the OLED chest screen. python/main.py (on the Linux side) tells it what
// to do over the Bridge.
//
// Wiring (same as hwtest/, confirmed working 2026-12-13):
//   UNO Q 3.3V, GND, SDA (D20), SCL (D21) -> PCA9685 side 1 VCC, GND, SDA, SCL
//   PCA9685 side 2 SDA, SCL, GND           -> OLED SDA, SCL, GND
//   UNO Q 5V -> breadboard row             -> OLED VCC and MPU VCC
//   MPU-6050 SDA -> A4, SCL -> A5, GND -> UNO Q GND (its own I2C bus, Wire2);
//   mounted in the back of the head upside down: z points DOWN
//   Servo battery (USB 5 V)                -> PCA9685 V+ terminal (red +, black -)
//   PCA9685 (0x45, found automatically): ch0 head, ch1 left arm, ch2 right arm,
//                                        ch3 left leg, ch4 right leg
//
// Each servo is one of two types, chosen per servo on web/calib.html (default 180):
//
// 180 (positional, SG90): a pulse sets an angle. Calibration records the pulse at each
// end of the safe range (limbs: home and top; head: left, center, right), and every
// target is mapped inside them. Moves are ramped at POS_RATE_US_PER_S.
//
// 360 (continuous, M5Stack 360): a pulse sets speed and direction, not an
// angle, so nothing in the servo stops it at the wall. Limits come from software:
//   - Arms and legs: dead reckoning. Calibration records how many ms each limb takes
//     to go from "home" (hanging down) to "top" (just short of the wall) and back, at
//     a fixed speed. Position = run time / that time, and a target is never outside
//     0 (home) .. 1 (top).
//   - Head: real feedback. The gyro's yaw says where the head points; calibration
//     records the left and right limits in degrees.
//   - When a servo has reached its target it gets no pulses at all (PCA9685 FULL_OFF),
//     so it can't creep. Jogs stop by themselves 0.4 s after the last jog command,
//     test spins after at most 3 s, and nothing moves until it has been calibrated.
//
// Bridge functions. They run on the main loop between loop() passes (provide_safe), so
// they never race the servo loop.
//   set_targets("head,la,ra,ll,rl")  head in degrees (+ = your right as you face Chris),
//                                    limbs 0 (home) .. 1 (top)
//   jog(ch, dir)                     run ch at the calibration speed for 0.4 s (dir +1/-1,
//                                    0 = stop now); repeat to keep it going
//   mark_home(ch)                    "the servo is at home now" (head: facing forward).
//                                    After mark_top, also measures the time down.
//   mark_top(ch)                     limbs: "at the top now", measures the time up.
//                                    head: "at a limit now", recorded as left or right
//   spin(ch, us, ms)                 raw pulse for at most 3 s (trim test)
//   set_trim(ch, us), set_reverse(ch, on), set_speed(us), set_gyro_sign(s)
//   set_type(ch, positional)         1 = 180 servo, 0 = 360 servo (clears its calibration)
//   set_config("ch,stopUs,sign,tPos,tNeg,lo,hi,type,mid,aLo,aHi")   load saved calibration
//                                    (180 servos: lo/hi/mid are pulses in us, aLo/aHi the
//                                    head's angles at lo/hi)
//   stop_all()                       everything off, targets = where they are
//   pause_imu(s)                     no MPU reads for s seconds: call before a redeploy, so the
//                                    MCU isn't reset mid-read (that leaves the MPU holding SDA
//                                    low and the next sketch start freezes)
//   get_state()                      JSON with positions, calibration and sensors
//   show_text(text), set_face(n), busy()   LED matrix + chest screen
#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <ArduinoGraphics.h>
#include <Wire.h>
#include <math.h>
#include <stdlib.h>
#include "servo5.h"

using Bus = decltype(Wire);
#define MPU_BUS Wire2

// ================================================================= faces ====
const int COLS = 13;
const int ROWS = 8;
const int SCROLL_SPEED_MS = 70;

// Faces drawn 13 wide by 8 tall, '#' = lit.
const char *FACES[][ROWS] = {
  {  // 0 happy
    ".............",
    "...#.....#...",
    "...#.....#...",
    ".............",
    ".#.........#.",
    "..#.......#..",
    "...#######...",
    "............."},
  {  // 1 sad
    ".............",
    "...#.....#...",
    "...#.....#...",
    ".............",
    "....#####....",
    "...#.....#...",
    "..#.......#..",
    "............."},
  {  // 2 surprised
    "..##.....##..",
    "..##.....##..",
    ".............",
    ".....###.....",
    "....#...#....",
    "....#...#....",
    ".....###.....",
    "............."},
  {  // 3 thinking
    ".............",
    "..###...###..",
    ".............",
    ".............",
    ".............",
    "..#...#...#..",
    ".............",
    "............."},
  {  // 4 sleepy
    ".............",
    ".............",
    "..###...###..",
    ".............",
    ".............",
    ".....###.....",
    ".............",
    "............."},
  {  // 5 love
    ".##.##.##.##.",
    "#############",
    ".###########.",
    "..###...###..",
    "...#.....#...",
    ".....###.....",
    "....#...#....",
    ".....###....."},
  {  // 6 angry
    "..#.......#..",
    "...#.....#...",
    "...##...##...",
    ".............",
    ".............",
    "...#######...",
    "..#.......#..",
    "............."},
  {  // 7 idle
    ".............",
    "...#.....#...",
    "...#.....#...",
    ".............",
    ".............",
    "...#######...",
    ".............",
    "............."},
  {  // 8 violin (while he plays; the chest screen draws a bigger one)
    "...........##",
    "..........##.",
    ".........#...",
    "..##....#....",
    ".####..#.....",
    "#######......",
    ".#####.......",
    "..###........"},
  {  // 9 frisbee (while he throws; the chest screen draws a bigger one)
    ".............",
    ".............",
    "....#####....",
    "..##.....##..",
    ".#.........#.",
    "#############",
    ".###########.",
    "............."},
};
const int FACE_VIOLIN = 8, FACE_FRISBEE = 9;
const int NUM_FACES = sizeof(FACES) / sizeof(FACES[0]);

// =================================================================== I2C ====
// Probe with a 1-byte read: an empty write gives inconsistent answers on this core.
bool present(uint8_t a, Bus &b = Wire) {
  for (int tries = 0; tries < 3; tries++) {
    int n = b.requestFrom((int)a, 1);
    while (b.available()) b.read();
    if (n == 1) return true;
    delayMicroseconds(200);
  }
  return false;
}
void writeReg(uint8_t a, uint8_t reg, uint8_t v, Bus &b = Wire) {
  b.beginTransmission(a); b.write(reg); b.write(v); b.endTransmission();
}
int readReg(uint8_t a, uint8_t reg, Bus &b = Wire) {
  b.beginTransmission(a); b.write(reg);
  if (b.endTransmission(false) == 0 && b.requestFrom((int)a, 1) == 1) return b.read();
  b.beginTransmission(a); b.write(reg);
  if (b.endTransmission(true) == 0 && b.requestFrom((int)a, 1) == 1) return b.read();
  return -1;
}
bool writeRegChecked(uint8_t a, uint8_t reg, uint8_t v, Bus &b = Wire) {
  for (int tries = 0; tries < 3; tries++) {
    writeReg(a, reg, v, b);
    if (readReg(a, reg, b) == v) return true;
  }
  return false;
}

// =============================================================== PCA9685 ====
uint8_t PCA = 0x40;
bool hasPca = false;
bool findPca() {
  if (present(0x40)) { PCA = 0x40; return true; }
  for (uint8_t a = 0x41; a < 0x80; a++)        // 0x70 is the all-call address, 0x68/0x69 an MPU
    if (a != 0x70 && a != 0x68 && a != 0x69 && present(a) && readReg(a, 0xFE) >= 0) {
      PCA = a; return true;
    }
  return false;
}
void pcaBegin() {
  writeReg(PCA, 0x00, 0x10);                  // sleep so the prescaler can be set
  writeReg(PCA, 0xFE, 121);                   // 25 MHz / (4096 * 50 Hz) - 1 -> 50 Hz
  writeReg(PCA, 0x00, 0x20);                  // wake, register auto-increment
  delay(2);
  writeReg(PCA, 0x00, 0xA0);                  // restart
}
// us = 0: FULL_OFF (no pulses, the servo is limp and still); else a pulse in microseconds.
bool pcaWrite(uint8_t ch, int us) {
  Wire.beginTransmission(PCA);
  Wire.write(0x06 + 4 * ch);
  if (us <= 0) { Wire.write(0); Wire.write(0); Wire.write(0); Wire.write(0x10); }
  else {
    uint16_t off = (uint32_t)us * 4096 / 20000;
    Wire.write(0); Wire.write(0); Wire.write(off & 0xFF); Wire.write(off >> 8);
  }
  return Wire.endTransmission() == 0;
}
void allServosOff() { for (int c = 0; c < 16; c++) pcaWrite(c, 0); }

// ============================================================== MPU-6050 ====
const uint8_t MPU_ADDR = 0x68;
bool mpuReady = false;
float ax, ay, az, gzRaw, gzBias = 0;
int mpuFailRun = 0;
bool mpuRead() {
  MPU_BUS.beginTransmission(MPU_ADDR); MPU_BUS.write(0x3B);
  if (MPU_BUS.endTransmission(false) != 0) { mpuFailRun++; return false; }
  if (MPU_BUS.requestFrom((int)MPU_ADDR, 14) != 14) { while (MPU_BUS.available()) MPU_BUS.read(); mpuFailRun++; return false; }
  int16_t v[7];
  for (int i = 0; i < 7; i++) { uint8_t hi = MPU_BUS.read(), lo = MPU_BUS.read(); v[i] = (int16_t)((hi << 8) | lo); }
  ax = v[0] / 16384.0; ay = v[1] / 16384.0; az = v[2] / 16384.0;   // g, +-2 g
  gzRaw = v[6] / 32.8;                                               // deg/s, +-1000
  mpuFailRun = 0;
  return true;
}
bool mpuWake() {                                   // registers only: quick, fine to call from loop()
  bool ok = writeRegChecked(MPU_ADDR, 0x6B, 0x00, MPU_BUS);   // wake up
  ok &= writeRegChecked(MPU_ADDR, 0x1B, 0x10, MPU_BUS);       // gyro +-1000 deg/s
  ok &= writeRegChecked(MPU_ADDR, 0x1A, 0x03, MPU_BUS);       // 44 Hz low-pass against servo buzz
  return ok;
}

// ================================================================== OLED ====
// 1.3" SH1106, 128x64, 1 bit per pixel. Frames go out one 16-byte chunk per loop() pass,
// so the screen never holds up the servo loop for more than ~2 ms.
class Oled : public ArduinoGraphics {
 public:
  uint8_t addr = 0x3C;
  uint8_t colOffset = 2;                 // the SH1106's 128 visible columns start at 2
  uint8_t buf[8][128];
  Oled() : ArduinoGraphics(128, 64) {}
  void cmd(uint8_t c) { Wire.beginTransmission(addr); Wire.write(0x00); Wire.write(c); Wire.endTransmission(); }
  void wake() {
    const uint8_t init[] = {0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0xA1, 0xC8,
                            0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF};
    for (uint8_t c : init) cmd(c);
  }
  int begin() override { cmd(0xFD); cmd(0x12); cmd(0xAE); wake(); memset(buf, 0, sizeof(buf)); return 1; }
  void set(int x, int y, uint8_t r, uint8_t g, uint8_t b) override {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    if (r | g | b) buf[y >> 3][x] |= (1 << (y & 7));
    else buf[y >> 3][x] &= ~(1 << (y & 7));
  }
  void fill(int x, int y, int w, int h, bool on = true) {
    for (int i = 0; i < w; i++) for (int j = 0; j < h; j++) set(x + i, y + j, on, on, on);
  }
  void blob(int cx, int cy, int rx, int ry, bool on = true) {   // filled ellipse
    for (int y = -ry; y <= ry; y++)
      for (int x = -rx; x <= rx; x++)
        if ((long)x * x * ry * ry + (long)y * y * rx * rx < (long)rx * rx * ry * ry) set(cx + x, cy + y, on, on, on);
  }
  void seg(int x0, int y0, int x1, int y1, bool on = true) {    // 1-px line (Bresenham)
    int dx = abs(x1 - x0), dy = -abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
    for (;;) {
      set(x0, y0, on, on, on);
      if (x0 == x1 && y0 == y1) break;
      int e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
  }
  void sendChunk(int page, int chunk) {  // chunk 0..7: 16 columns each
    if (chunk == 0) { cmd(0xB0 | page); cmd(0x00 | (colOffset & 0x0F)); cmd(0x10 | (colOffset >> 4)); }
    Wire.beginTransmission(addr);
    Wire.write(0x40);
    Wire.write(&buf[page][chunk * 16], 16);
    Wire.endTransmission();
  }
};
Oled oled;
// Double-size text: every pixel ArduinoGraphics draws here becomes 2x2 on the OLED.
class Big : public ArduinoGraphics {
 public:
  Big() : ArduinoGraphics(64, 32) {}
  int begin() override { return 1; }
  void set(int x, int y, uint8_t r, uint8_t g, uint8_t b) override {
    if (r | g | b) oled.fill(2 * x, 2 * y, 2, 2);
  }
};
Big big;
bool hasOled = false;
bool oledDirty = true;
int oledStep = -1;                       // -1 idle, else page * 8 + chunk being sent

void oledPump() {
  if (!hasOled) return;
  if (oledStep < 0) {
    if (!oledDirty) return;
    oledDirty = false;
    oled.wake();                         // re-send setup each frame: survives a screen reset
    oledStep = 0;
    return;
  }
  oled.sendChunk(oledStep >> 3, oledStep & 7);
  if (++oledStep == 64) oledStep = -1;
}

void oledDrawFace(int n) {
  memset(oled.buf, 0, sizeof(oled.buf));
  for (int r = 0; r < ROWS; r++)
    for (int c = 0; c < COLS; c++)
      if (FACES[n][r][c] == '#') oled.fill(12 + c * 8, r * 8, 7, 7);
  oledDirty = true;
}

// A violin lying on its side with the bow over it, for while Chris plays.
void oledDrawViolin() {
  memset(oled.buf, 0, sizeof(oled.buf));
  oled.blob(26, 38, 17, 21);             // lower bout
  oled.blob(56, 38, 13, 16);             // upper bout
  oled.blob(41, 38, 9, 12);              // waist
  oled.blob(41, 21, 6, 5, false);        // C-bout cut-outs
  oled.blob(41, 55, 6, 5, false);
  for (int k = 0; k < 2; k++) {          // f-holes
    int y = k ? 45 : 31;
    oled.seg(34, y, 47, y + (k ? -1 : 1), false);
    oled.fill(33, y - 1, 2, 2, false); oled.fill(47, y - 1 + (k ? -1 : 1), 2, 2, false);
  }
  oled.fill(38, 34, 2, 9, false);        // bridge
  oled.fill(8, 37, 12, 3, false);        // tailpiece
  oled.fill(46, 36, 22, 5, false);       // black fingerboard over the body
  oled.fill(68, 36, 36, 5);              // neck
  oled.fill(104, 34, 10, 9);             // pegbox
  oled.blob(118, 38, 5, 6);              // scroll
  oled.fill(117, 37, 2, 2, false);
  for (int x : {106, 111}) { oled.fill(x, 29, 2, 5); oled.fill(x, 43, 2, 5); }   // pegs
  oled.seg(4, 2, 127, 16);               // bow: stick
  oled.seg(4, 3, 127, 17);
  oled.seg(8, 6, 124, 19);               // and hair
  oled.fill(4, 1, 6, 7);                 // frog
  oledDirty = true;
}

// A frisbee seen from the side, flying left to right, with motion lines behind it.
void oledDrawFrisbee() {
  memset(oled.buf, 0, sizeof(oled.buf));
  oled.blob(72, 36, 46, 15);             // the disc
  oled.blob(72, 33, 39, 9, false);       // dark inside of the rim
  oled.blob(72, 31, 32, 5);              // the dome
  oled.fill(30, 40, 85, 2, false);       // the rim's lip
  for (int k = 0; k < 4; k++) {          // motion lines
    int y = 22 + k * 7, len = k == 1 || k == 2 ? 20 : 12;
    oled.fill(2 + (20 - len), y, len, 2);
  }
  oledDirty = true;
}

// Word-wrap text into at most maxLines lines of at most `width` characters.
int wrap(const char *s, char lines[][22], int width, int maxLines) {
  int n = 0;
  while (*s && n < maxLines) {
    while (*s == ' ') s++;
    if (!*s) break;
    int len = strlen(s);
    int take = len <= width ? len : width;
    if (len > width) {                   // break at the last space that fits
      int sp = -1;
      for (int i = 0; i <= width; i++) if (s[i] == ' ') sp = i;
      if (sp > 0) take = sp;
    }
    memcpy(lines[n], s, take); lines[n][take] = 0;
    s += take; n++;
  }
  return n;
}

void oledDrawText(const char *text) {
  memset(oled.buf, 0, sizeof(oled.buf));
  char lines[8][22];
  if (strlen(text) <= 40) {              // big letters: 10 per line, 4 lines
    int n = wrap(text, lines, 10, 4);
    big.stroke(0xFFFFFF); big.textFont(Font_5x7);
    int y0 = (4 - n) * 4;                // centered (in Big's half-size pixels)
    for (int i = 0; i < n; i++) {
      int x0 = (10 - (int)strlen(lines[i])) * 3;
      for (int k = 0; lines[i][k]; k++) { char c[2] = {lines[i][k], 0}; big.text(c, x0 + k * 6, y0 + i * 8); }
    }
  } else {                               // long text: small letters, 21 per line, 8 lines
    int n = wrap(text, lines, 21, 8);
    oled.stroke(0xFFFFFF); oled.textFont(Font_5x7);
    for (int i = 0; i < n; i++)
      for (int k = 0; lines[i][k]; k++) { char c[2] = {lines[i][k], 0}; oled.text(c, k * 6, i * 8); }
  }
  oledDirty = true;
}

// ============================================================ LED matrix ====
Arduino_LED_Matrix matrix;
char scrollText[128];
bool scrolling = false;
int scrollX = 0, scrollEnd = 0;
unsigned long scrollAt = 0;
int wantedFace = 7, shownFace = -1;

void matrixDrawFace(int n) {
  matrix.beginDraw();
  matrix.clear();
  matrix.stroke(0xFFFFFFFF);
  for (int r = 0; r < ROWS; r++)
    for (int c = 0; c < COLS; c++)
      if (FACES[n][r][c] == '#') matrix.point(c, r);
  matrix.endDraw();
}

// One step of the scroll per call, instead of ArduinoGraphics' blocking endText(SCROLL_LEFT):
// loop() must keep running so moving servos are stopped on time.
void matrixPump(unsigned long now) {
  if (scrolling) {
    if (now - scrollAt < (unsigned long)SCROLL_SPEED_MS) return;
    scrollAt = now;
    matrix.beginDraw();
    matrix.clear();
    matrix.stroke(0xFFFFFFFF);
    matrix.textFont(Font_5x7);
    matrix.text(scrollText, scrollX, 1);
    matrix.endDraw();
    if (--scrollX < scrollEnd) { scrolling = false; shownFace = -1; }
    return;
  }
  if (wantedFace != shownFace) {
    shownFace = wantedFace;
    matrixDrawFace(shownFace);
    if (hasOled) {
      if (shownFace == FACE_VIOLIN) oledDrawViolin();
      else if (shownFace == FACE_FRISBEE) oledDrawFrisbee();
      else oledDrawFace(shownFace);
    }
  }
}

// ================================================================ servos ====
const int NSERVO = 5;
const int HEAD_CH = 0;
const unsigned long CONTROL_MS = 10;     // 100 Hz servo loop
const unsigned long JOG_MS = 400;        // a jog runs this long after the last jog command
const int SPIN_MAX_MS = 3000;
const float HEAD_STOP_DEG = 2.5;         // head: close enough, stop
const float HEAD_START_DEG = 5;          // head: this far off target, move again
const float HEAD_US_PER_DEG = 4;         // head slows down as it gets close
const int HEAD_MIN_US = 50;              // slower than this and the servo may not turn at all
const float POS_RATE_US_PER_S = 2000;    // 180 servos: fastest pulse change (~180 deg/s)
const float POS_JOG_US_PER_S = 250;      // 180 servos: jog speed (~22 deg/s), slow near walls
const float SG90_DEG_PER_US = 0.09;      // 180 servos: nominal, used for the head without a gyro

// struct Servo5 is in servo5.h: the Arduino builder writes function prototypes above
// everything in this file, so a type used in a function's parameters must come from a header.

Servo5 sv[NSERVO];
int speedUs = 150;                       // offset from stopUs used for all calibrated moves
int gyroSign = -1;                       // MPU mounted z DOWN (2026-12-13), so turning to your right
                                         // reads as gyro z -. (z up would be +1.)
bool configured = false;                 // python/main.py has loaded the saved calibration
char fault[72] = "";
float headStartErr = 0, headBestErr = 0;
unsigned long headBestAt = 0;
bool headFault = false;

bool limbReady(const Servo5 &s) { return s.homed && s.tPos > 0 && s.tNeg > 0 && s.hi > s.lo; }
unsigned long imuPausedUntil = 0;
bool imuPaused() { return (long)(millis() - imuPausedUntil) < 0; }
bool headReady() { const Servo5 &s = sv[HEAD_CH]; return mpuReady && !imuPaused() && s.homed && s.hi - s.lo > 5 && !headFault; }
bool posReady(int ch) {
  const Servo5 &s = sv[ch];
  if (ch == HEAD_CH) return (s.marks & 7) == 7;
  return (s.marks & 3) == 3 && fabsf(s.hi - s.lo) >= 40;
}
bool ready(int ch) {
  if (sv[ch].positional) return posReady(ch);
  return ch == HEAD_CH ? headReady() : limbReady(sv[ch]);
}

// 180 servos: the pulse for the current target.
float goalPulse(int ch) {
  const Servo5 &s = sv[ch];
  if (ch != HEAD_CH) return s.lo + constrain(s.target, 0.0f, 1.0f) * (s.hi - s.lo);
  float deg = s.target;
  if (deg >= 0) return s.aHi > 0 ? s.mid + (s.hi - s.mid) * fminf(deg / s.aHi, 1) : s.mid;
  return s.aLo < 0 ? s.mid + (s.lo - s.mid) * fminf(deg / s.aLo, 1) : s.mid;
}

int pulseCount(int us) { return us > 0 ? (int)((uint32_t)us * 4096 / 20000) : -1; }

void positionalTick(int i, unsigned long now, float dt) {
  Servo5 &s = sv[i];
  bool ok = posReady(i);
  if (s.jogDir) {
    if ((long)(now - s.jogUntil) < 0) {
      if (s.cur <= 0) s.cur = s.stopUs;  // first press: wake at the middle of the servo's range
      else s.cur += s.sign * s.jogDir * POS_JOG_US_PER_S * dt / 1000;
      s.cur = constrain(s.cur, 500.0f, 2500.0f);
    } else { s.jogDir = 0; s.hold = true; }
  } else if (!s.hold && ok) {
    float goal = goalPulse(i), step = POS_RATE_US_PER_S * dt / 1000;
    if (s.cur <= 0 || fabsf(goal - s.cur) <= step) s.cur = goal;   // first target after start:
    else s.cur += goal > s.cur ? step : -step;                     // Chris is resting there already
  }
  s.moving = s.jogDir != 0 || (!s.hold && ok && s.cur > 0 && fabsf(goalPulse(i) - s.cur) > 0.5f);
  if (i != HEAD_CH && s.hi != s.lo && s.cur > 0) s.pos = (s.cur - s.lo) / (s.hi - s.lo);
  int us = s.cur > 0 ? (int)lroundf(s.cur) : 0;
  if (hasPca && pulseCount(us) != pulseCount(s.outUs)) {   // only write when the PCA9685's step changes
    if (pcaWrite(i, us)) s.outUs = us; else s.outUs = -1;
  }
}

void setFault(const char *msg) { strncpy(fault, msg, sizeof(fault) - 1); fault[sizeof(fault) - 1] = 0; }

int trackLimb(Servo5 &s) {
  if (!limbReady(s)) return 0;
  s.pos = constrain(s.pos, s.lo, s.hi);
  float range = s.hi - s.lo;
  float err = constrain(s.target, s.lo, s.hi) - s.pos;
  if (s.tracking && err * s.dir > 0.005f * range) return s.dir;   // keep going until there
  if (!s.tracking && fabsf(err) > 0.03f * range) return err > 0 ? 1 : -1;
  return 0;
}

// Returns the pulse to send (0 = off) and sets dir.
int trackHead(Servo5 &s, unsigned long now, int &dir) {
  dir = 0;
  if (!headReady()) return 0;
  float err = constrain(s.target, s.lo, s.hi) - s.pos;
  float a = fabsf(err);
  if (a < (s.tracking ? HEAD_STOP_DEG : HEAD_START_DEG)) return 0;
  if (!s.tracking) { headStartErr = a; headBestErr = a; headBestAt = now; }   // a new move
  if (a < headBestErr - 1) { headBestErr = a; headBestAt = now; }
  if (a > headStartErr + 15) {           // moving away from the target: a direction is flipped
    headFault = true;
    setFault("head turned the wrong way: check Reverse / Flip gyro, then mark center");
    return 0;
  }
  if (now - headBestAt > 1500) {         // not getting closer: stuck, or servo battery off
    headFault = true;
    setFault("head not reaching its target (battery off or stuck?)");
    return 0;
  }
  dir = err > 0 ? 1 : -1;
  int mag = constrain((int)(a * HEAD_US_PER_DEG), HEAD_MIN_US, speedUs);
  return s.stopUs + s.sign * dir * mag;
}

void controlTick(unsigned long now, float dt) {
  for (int i = 0; i < NSERVO; i++) {
    Servo5 &s = sv[i];
    if (s.positional) { positionalTick(i, now, dt); continue; }
    // dead reckoning (limbs): integrate what was driven over the last tick
    if (s.dir > 0) { s.runPlus += dt; if (i != HEAD_CH && s.tPos > 0) s.pos += (s.hi - s.lo) * dt / s.tPos; }
    if (s.dir < 0) { s.runMinus += dt; if (i != HEAD_CH && s.tNeg > 0) s.pos -= (s.hi - s.lo) * dt / s.tNeg; }

    int us = 0, dir = 0;
    bool jogging = false;
    if (s.spinUntil) {
      if ((long)(now - s.spinUntil) < 0) us = s.spinUs; else s.spinUntil = 0;
    }
    if (!us && s.jogDir) {
      if ((long)(now - s.jogUntil) < 0) { dir = s.jogDir; us = s.stopUs + s.sign * dir * speedUs; jogging = true; }
      else { s.jogDir = 0; s.target = s.pos; s.hold = true; }   // stay where the jog left it
    }
    bool tracking = false;
    if (!us && !s.jogDir && !s.spinUntil && !s.hold) {
      if (i == HEAD_CH) us = trackHead(s, now, dir);
      else { dir = trackLimb(s); if (dir) us = s.stopUs + s.sign * dir * speedUs; }
      tracking = dir != 0;
    }
    // safety net: no tracked limb move may run much longer than a full sweep
    if (dir != s.dir) s.driveStart = now;
    if (dir && !jogging && i != HEAD_CH) {
      float full = dir > 0 ? s.tPos : s.tNeg;
      if (now - s.driveStart > full * 1.3f + 500) {
        us = 0; dir = 0; s.target = s.pos; s.hold = true; tracking = false;
        setFault("a limb ran longer than a full sweep and was stopped");
      }
    }
    s.dir = dir;
    s.tracking = tracking && dir != 0;
    s.moving = us > 0;
    if (hasPca && us != s.outUs) {
      if (pcaWrite(i, us)) s.outUs = us; else s.outUs = -1;   // retry next tick if the write failed
    }
  }
}

bool anyMoving() { for (int i = 0; i < NSERVO; i++) if (sv[i].moving) return true; return false; }

// ======================================================= Bridge commands ====
// Parse up to n comma-separated numbers.
int parseCsv(const String &str, float *out, int n) {
  const char *p = str.c_str();
  int k = 0;
  while (*p && k < n) {
    char *end;
    out[k] = strtod(p, &end);
    if (end == p) break;
    k++;
    p = end;
    while (*p == ',' || *p == ' ') p++;
  }
  return k;
}
bool validCh(int ch) { return ch >= 0 && ch < NSERVO; }

void set_targets(String csv) {
  float v[NSERVO];
  int n = parseCsv(csv, v, NSERVO);
  for (int i = 0; i < n; i++)
    if (!isnan(v[i]) && !sv[i].jogDir) { sv[i].target = v[i]; sv[i].hold = false; }
}

void jog(int ch, int dir) {
  if (!validCh(ch)) return;
  Servo5 &s = sv[ch];
  if (ch == HEAD_CH) headFault = false;
  if (dir == 0) { s.jogDir = 0; s.jogUntil = 0; s.target = s.pos; s.hold = true; return; }
  s.spinUntil = 0;
  s.jogDir = dir > 0 ? 1 : -1;
  s.jogUntil = millis() + JOG_MS;
}

int mark_home(int ch) {                  // 1 = ok, 2 = ok and measured the time down
  if (!validCh(ch)) return 0;
  Servo5 &s = sv[ch];
  if (s.positional) {
    if (s.cur <= 0) return 0;            // never moved: jog it first
    if (ch == HEAD_CH) { s.mid = s.cur; s.marks = 1; s.pos = 0; s.target = 0; headFault = false; fault[0] = 0; }
    else { s.lo = s.cur; s.marks |= 1; s.target = 0; }
    s.hold = true; s.homed = true;
    return 1;
  }
  int result = 1;
  if (ch == HEAD_CH) {
    s.pos = 0; headFault = false; fault[0] = 0;
  } else {
    float net = s.runMinus - s.runPlus;
    if (s.mark == 'T' && net > 200) { s.tNeg = net; result = 2; }
    s.pos = s.lo;
  }
  s.target = s.pos; s.hold = true;
  s.homed = true; s.mark = 'H'; s.runPlus = s.runMinus = 0;
  return result;
}

int mark_top(int ch) {                   // limbs: 2 = measured; head: 3 = right, 4 = left; 0 = not taken
  if (!validCh(ch)) return 0;
  Servo5 &s = sv[ch];
  if (s.positional) {
    if (!(s.marks & 1) || s.cur <= 0) return 0;
    s.hold = true;
    if (ch != HEAD_CH) {
      if (fabsf(s.cur - s.lo) < 40) return 0;
      s.hi = s.cur; s.marks |= 2; s.target = 1;
      return 2;
    }
    float side = (s.cur - s.mid) * s.sign;           // which side, from the pulse (gyro-independent)
    if (fabsf(side) < 30) return 0;
    float deg = mpuReady && fabsf(s.pos) > 3 ? fabsf(s.pos) : fabsf(side) * SG90_DEG_PER_US;
    if (side > 0) { s.hi = s.cur; s.aHi = deg; s.marks |= 2; s.target = deg; return 3; }
    s.lo = s.cur; s.aLo = -deg; s.marks |= 4; s.target = -deg;
    return 4;
  }
  if (ch == HEAD_CH) {
    if (!s.homed) return 0;
    s.target = s.pos; s.hold = true;
    if (s.pos > 3) { s.hi = s.pos; return 3; }
    if (s.pos < -3) { s.lo = s.pos; return 4; }
    return 0;
  }
  float net = s.runPlus - s.runMinus;
  if (s.mark != 'H' || net < 200) return 0;   // start from home, and run up at least 0.2 s
  s.tPos = net;
  s.pos = s.hi; s.target = s.hi; s.hold = true;
  s.mark = 'T'; s.runPlus = s.runMinus = 0;
  return 2;
}

void spin(int ch, int us, int ms) {
  if (!validCh(ch) || sv[ch].positional) return;
  sv[ch].jogDir = 0;
  sv[ch].spinUs = constrain(us, 1000, 2000);
  sv[ch].spinUntil = millis() + constrain(ms, 0, SPIN_MAX_MS);
}

void set_trim(int ch, int us) { if (validCh(ch)) sv[ch].stopUs = constrain(us, 1300, 1700); }
void set_reverse(int ch, int on) { if (validCh(ch)) { sv[ch].sign = on ? -1 : 1; if (ch == HEAD_CH) headFault = false; } }
void set_speed(int us) { speedUs = constrain(us, 40, 500); }
void set_gyro_sign(int s) { gyroSign = s < 0 ? -1 : 1; headFault = false; }

void set_type(int ch, int positional) {
  if (!validCh(ch)) return;
  Servo5 &s = sv[ch];
  s.positional = positional != 0;
  s.marks = 0; s.homed = false; s.tPos = s.tNeg = 0; s.mark = '-';
  s.lo = 0; s.hi = ch == HEAD_CH ? 0 : 1; s.mid = 1500; s.aLo = s.aHi = 0;
  s.cur = 0; s.jogDir = 0; s.spinUntil = 0; s.hold = true; s.dir = 0; s.tracking = false;
  s.pos = ch == HEAD_CH ? s.pos : 0; s.target = s.pos;
  if (hasPca) { pcaWrite(ch, 0); s.outUs = 0; }   // limp until it is jogged
}

void set_config(String csv) {
  float v[11];
  int n = parseCsv(csv, v, 11);
  if (n != 7 && n != 11) return;
  int ch = (int)v[0];
  if (!validCh(ch)) return;
  Servo5 &s = sv[ch];
  s.stopUs = constrain((int)v[1], 1300, 1700);
  s.sign = v[2] < 0 ? -1 : 1;
  s.tPos = v[3]; s.tNeg = v[4]; s.lo = v[5]; s.hi = v[6];
  s.positional = n == 11 && v[7] > 0;
  if (s.positional) {
    s.mid = v[8]; s.aLo = v[9]; s.aHi = v[10];
    s.marks = ch == HEAD_CH ? 7 : 3;
    s.cur = 0;                           // no pulses until the first target
  }
  // After a restart Chris is assumed to be resting: limbs at home, head facing forward
  // (the gyro's zero is wherever the head pointed when the sketch started).
  s.homed = true;
  if (ch != HEAD_CH) s.pos = s.lo;
  s.target = s.pos;
  configured = true;
}

void pause_imu(int seconds) { imuPausedUntil = millis() + (unsigned long)constrain(seconds, 0, 600) * 1000; }

void stop_all() {
  for (int i = 0; i < NSERVO; i++) {
    Servo5 &s = sv[i];
    s.jogDir = 0; s.spinUntil = 0; s.target = s.pos; s.dir = 0; s.tracking = false; s.hold = true;
    s.moving = false;
    if (s.positional) continue;          // a 180 servo stops by holding its current angle
    if (hasPca) { pcaWrite(i, 0); s.outUs = 0; }
  }
}

// ---- JSON state ----
struct Out {
  char *p, *end;
  void add(const char *s) { int n = snprintf(p, end - p, "%s", s); int room = end - p - 1; p += n < room ? n : room; }
  void num(long v) { char t[16]; snprintf(t, sizeof(t), "%ld", v); add(t); }
  void flt(float v, int dec) {           // no printf floats on this core
    if (isnan(v) || isinf(v)) { add("null"); return; }
    long scale = dec == 3 ? 1000 : dec == 2 ? 100 : dec == 1 ? 10 : 1;
    long n = lroundf(v * scale);
    char t[24];
    if (dec) snprintf(t, sizeof(t), "%s%ld.%0*ld", n < 0 ? "-" : "", labs(n) / scale, dec, labs(n) % scale);
    else snprintf(t, sizeof(t), "%ld", n);
    add(t);
  }
};
char stateBuf[1000];

String get_state() {
  Out o = {stateBuf, stateBuf + sizeof(stateBuf)};
  o.add("{\"pca\":"); o.num(hasPca);
  o.add(",\"oled\":"); o.num(hasOled);
  o.add(",\"mpu\":"); o.num(mpuReady);
  o.add(",\"cfg\":"); o.num(configured);
  o.add(",\"spd\":"); o.num(speedUs);
  o.add(",\"gs\":"); o.num(gyroSign);
  o.add(",\"mov\":"); o.num(anyMoving());
  o.add(",\"az\":"); o.flt(az, 2);
  o.add(",\"gz\":"); o.flt(gyroSign * (gzRaw - gzBias), 1);
  o.add(",\"fault\":\""); o.add(fault); o.add("\"");
  const char *keys[] = {"pos", "tgt", "us", "stop", "sign", "tp", "tn", "lo", "hi", "home", "rdy", "run",
                        "typ", "mid", "alo", "ahi", "mk"};
  for (int k = 0; k < 17; k++) {
    o.add(",\""); o.add(keys[k]); o.add("\":[");
    for (int i = 0; i < NSERVO; i++) {
      Servo5 &s = sv[i];
      if (i) o.add(",");
      switch (k) {
        case 0: o.flt(s.pos, i == HEAD_CH ? 1 : 3); break;
        case 1: o.flt(s.target, i == HEAD_CH ? 1 : 3); break;
        case 2: o.num(s.outUs); break;
        case 3: o.num(s.stopUs); break;
        case 4: o.num(s.sign); break;
        case 5: o.num(lroundf(s.tPos)); break;
        case 6: o.num(lroundf(s.tNeg)); break;
        case 7: o.flt(s.lo, 1); break;
        case 8: o.flt(s.hi, 1); break;
        case 9: o.num(s.homed); break;
        case 10: o.num(ready(i)); break;
        case 11: o.num(lroundf(s.runPlus - s.runMinus)); break;
        case 12: o.num(s.positional); break;
        case 13: o.num(lroundf(s.mid)); break;
        case 14: o.flt(s.aLo, 1); break;
        case 15: o.flt(s.aHi, 1); break;
        case 16: o.num(s.marks); break;
      }
    }
    o.add("]");
  }
  o.add(",\"mark\":\"");
  for (int i = 0; i < NSERVO; i++) { char m[2] = {sv[i].mark, 0}; o.add(m); }
  o.add("\"}");
  return String(stateBuf);
}

void show_text(String text) {
  text.toCharArray(scrollText, sizeof(scrollText));
  matrix.textFont(Font_5x7);
  scrolling = true;
  scrollX = COLS;                         // start just off the right edge
  scrollEnd = -(int)strlen(scrollText) * matrix.textFontWidth() - 1;
  scrollAt = 0;
  if (hasOled) oledDrawText(scrollText);
}
void set_face(int n) { if (n >= 0 && n < NUM_FACES) wantedFace = n; }
int busy() { return scrolling ? 1 : 0; }

// ================================================================= setup ====
void setup() {
  // Servos off first: the PCA9685 keeps its last pulses through an MCU reset.
  Wire.begin();
  Wire.setClock(100000);
  hasPca = findPca();
  if (hasPca) { pcaBegin(); allServosOff(); for (int i = 0; i < NSERVO; i++) sv[i].outUs = 0; }

  matrix.begin();
  Bridge.begin();
  Bridge.provide_safe("set_targets", set_targets);
  Bridge.provide_safe("jog", jog);
  Bridge.provide_safe("mark_home", mark_home);
  Bridge.provide_safe("mark_top", mark_top);
  Bridge.provide_safe("spin", spin);
  Bridge.provide_safe("set_trim", set_trim);
  Bridge.provide_safe("set_reverse", set_reverse);
  Bridge.provide_safe("set_speed", set_speed);
  Bridge.provide_safe("set_gyro_sign", set_gyro_sign);
  Bridge.provide_safe("set_config", set_config);
  Bridge.provide_safe("set_type", set_type);
  Bridge.provide_safe("pause_imu", pause_imu);
  Bridge.provide_safe("stop_all", stop_all);
  Bridge.provide_safe("get_state", get_state);
  Bridge.provide_safe("show_text", show_text);
  Bridge.provide_safe("set_face", set_face);
  Bridge.provide_safe("busy", busy);

  for (int tries = 0; tries < 3 && !hasOled; tries++) {   // write-only probe: never read the OLED
    Wire.beginTransmission(0x3C); Wire.write(0x00); Wire.write(0xE3);
    hasOled = Wire.endTransmission() == 0;
  }
  if (hasOled) oled.begin();

  MPU_BUS.begin();
  MPU_BUS.setClock(100000);
  delay(100);
  if (readReg(MPU_ADDR, 0x75, MPU_BUS) >= 0 && mpuWake()) {
    delay(100);
    float sum = 0; int n = 0;            // gyro bias: Chris hangs still for 1 s at startup
    for (int i = 0; i < 100; i++) { if (mpuRead()) { sum += gzRaw; n++; } delay(10); }
    gzBias = n ? sum / n : 0;
    mpuReady = n > 50;
  }
  sv[HEAD_CH].lo = 0; sv[HEAD_CH].hi = 0;      // head limits come from calibration
}

// ================================================================== loop ====
unsigned long lastImuUs = 0, lastControl = 0, lastCheck = 0, lastStill = 0, lastRefresh = 0;

void loop() {
  unsigned long now = millis();

  // head yaw from the gyro, ~200 Hz
  if (mpuReady && !imuPaused()) {
    unsigned long t = micros();
    float dt = (t - lastImuUs) / 1e6f;
    if (lastImuUs == 0) { lastImuUs = t; dt = 0; }
    if (dt >= 0.004f) {
      lastImuUs = t;
      if (dt > 0.05f) dt = 0.05f;        // after a pause, don't integrate a stale rate
      if (mpuRead()) {
        float rate = gzRaw - gzBias;
        sv[HEAD_CH].pos += gyroSign * rate * dt;
        // While the head servo is off and the head is still, slowly learn the gyro's drift.
        if (sv[HEAD_CH].moving || fabsf(rate) > 1.5f) lastStill = now;
        else if (now - lastStill > 1000) gzBias += 0.0005f * rate;
      } else if (mpuFailRun > 20) {
        mpuReady = false;                // head stops; the 5 s check wakes the MPU again
        setFault("MPU stopped answering: head disabled");
      }
    }
  }

  if (now - lastControl >= CONTROL_MS) {
    float dt = lastControl ? now - lastControl : 0;
    lastControl = now;
    controlTick(now, dt);
  }

  // every 5 s: make sure the PCA9685 and the MPU are still there
  if (now - lastCheck >= 5000) {
    lastCheck = now;
    if (!hasPca && findPca()) { hasPca = true; pcaBegin(); allServosOff(); for (int i = 0; i < NSERVO; i++) sv[i].outUs = 0; }
    int pwr = imuPaused() ? 0 : readReg(MPU_ADDR, 0x6B, MPU_BUS);
    if (mpuReady && pwr > 0) mpuReady = false;        // it reset, and woke up asleep
    if (!mpuReady && !imuPaused() && readReg(MPU_ADDR, 0x75, MPU_BUS) >= 0 && mpuWake()) {
      mpuReady = true; mpuFailRun = 0; lastImuUs = 0;  // keeps the old yaw and bias
    }
  }

  if (now - lastRefresh >= 10000) { lastRefresh = now; oledDirty = true; }   // in case the screen reset
  matrixPump(now);
  oledPump();
}
