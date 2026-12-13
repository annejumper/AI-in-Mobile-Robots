// Chris the Marionette: hardware test.
//
// Wiring (confirmed working 2026-12-13):
//   UNO Q 3.3V, GND, SDA (D20), SCL (D21) -> PCA9685 side 1 VCC, GND, SDA, SCL
//   PCA9685 side 2 SDA, SCL, GND           -> OLED SDA, SCL, GND
//   UNO Q 5V -> breadboard row             -> OLED VCC and MPU VCC (both have their own
//                                             3.3 V regulator, which needs the 5 V headroom)
//   MPU-6050 SDA -> A4, SCL -> A5, GND -> UNO Q GND (its own I2C bus, Wire2)
//   Servo battery (USB 5 V)                -> PCA9685 V+ terminal (red +, black -)
//
//   PCA9685 servo driver  0x45 (A0+A2 pads bridged on this board; found automatically)
//                         ch0 head, ch1 left arm, ch2 right arm, ch3 left leg, ch4 right leg
//   OLED chest screen     0x3C, 1.3" SH1106 (128 visible columns start at column 2)
//   MPU-6050 in the head  0x68, x forward, y left, z up
//
// Lessons from bring-up:
//   - Don't read from the OLED, and don't switch A4/A5 to plain digital pins: the latter
//     crashed the sketch so badly that only a power cycle recovered it.
//   - If the MCU resets while the MPU is mid-read, the MPU can hold SDA low and the next
//     start freezes (Bridge "report timed out"). Unplugging the MPU's VCC for 2 s, or a
//     full power cycle, frees it.
//
// What it does:
//   1. scans both I2C buses and says which boards answered
//   2. moves each servo once: center, +36 deg, -36 deg, center, then switches them all
//      off (while the head moves, the gyro measures how far it really turned)
//   3. shows live accelerometer/gyro readings on the OLED and checks z points up
// Everything is also returned by report() over the Bridge, which python/main.py prints
// to the app log.
#include <Arduino_RouterBridge.h>
#include <ArduinoGraphics.h>
#include <Wire.h>

// Two I2C buses: the PCA9685 and the OLED share the header SDA/SCL (D20/D21, Wire);
// the MPU-6050 has A4 (SDA) / A5 (SCL) to itself (Wire2), so its pull-ups and any
// hiccup in the head can't disturb the screen or the servos.
using Bus = decltype(Wire);
#define MPU_BUS Wire2
#include <math.h>
#include <stdlib.h>

// ------------------------------------------------------------------ OLED ----
// A 128x64 1-bit framebuffer; ArduinoGraphics supplies text and shapes.
class Oled : public ArduinoGraphics {
 public:
  uint8_t addr = 0x3C;
  uint8_t colOffset = 2;            // SH1106 (1.3" screens) has 132 columns: the 128 visible ones start at 2
  uint8_t buf[8][128];
  Oled() : ArduinoGraphics(128, 64) {}
  void cmd(uint8_t c) {
    Wire.beginTransmission(addr); Wire.write(0x00); Wire.write(c);
    if (Wire.endTransmission() == 0) okWrites++; else badWrites++;
  }
  int okWrites = 0, badWrites = 0;              // bus health for the screen
  void wake() {                                  // display settings + display on (no 0xAE, so no flicker)
    const uint8_t init[] = {0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0xA1, 0xC8,
                            0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF};
    for (uint8_t c : init) cmd(c);
  }
  void cmds(std::initializer_list<uint8_t> list) {   // several commands in one transaction
    Wire.beginTransmission(addr); Wire.write(0x00);
    for (uint8_t c : list) Wire.write(c);
    if (Wire.endTransmission() == 0) okWrites++; else badWrites++;
  }
  int begin() override {
    cmd(0xFD); cmd(0x12);                        // command unlock (SSD1309/SSD1306B), harmless elsewhere
    cmds({0xFD, 0x12});
    cmd(0xAE);
    wake();
    memset(buf, 0, sizeof(buf));
    return 1;
  }
  void set(int x, int y, uint8_t r, uint8_t g, uint8_t b) override {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    if (r | g | b) buf[y >> 3][x] |= (1 << (y & 7));
    else buf[y >> 3][x] &= ~(1 << (y & 7));
  }
  void show() {
    wake();                                      // re-send setup every frame: survives the screen resetting
    for (uint8_t p = 0; p < 8; p++) {
      cmd(0xB0 | p);
      cmd(0x00 | (colOffset & 0x0F));
      cmd(0x10 | (colOffset >> 4));
      for (int x = 0; x < 128; x += 16) {
        Wire.beginTransmission(addr);
        Wire.write(0x40);
        Wire.write(&buf[p][x], 16);
        if (Wire.endTransmission() == 0) okWrites++; else badWrites++;
      }
    }
  }
  void line8(int row, const char *s) {        // one line of text, 6 px per character, 8 rows
    int x = 0;
    for (; *s && x < 126; s++, x += 6) {
      char c[2] = {*s, 0};
      text(c, x, row * 8);
    }
  }
};
Oled oled;

// ------------------------------------------------------------------- I2C ----
// Probe with a 1-byte read: an empty write (the usual Arduino scan) gives
// inconsistent answers on this board's I2C driver.
int probeFails = 0;                              // probes that needed a retry: a sign of a marginal bus
bool present(uint8_t a, Bus &b = Wire) {
  for (int tries = 0; tries < 3; tries++) {
    int n = b.requestFrom((int)a, 1);
    while (b.available()) b.read();
    if (n == 1) { if (tries) probeFails++; return true; }
    delayMicroseconds(200);
  }
  return false;
}
void writeReg(uint8_t a, uint8_t reg, uint8_t v, Bus &b = Wire) {
  b.beginTransmission(a); b.write(reg); b.write(v); b.endTransmission();
}
// Register read: set the register pointer, then read. Tries a repeated start
// first and, if the device rejects that, a separate stop + read.
int lastErr1 = -9, lastErr2 = -9;
int readReg(uint8_t a, uint8_t reg, Bus &b = Wire) {
  b.beginTransmission(a); b.write(reg);
  lastErr1 = b.endTransmission(false);
  if (lastErr1 == 0 && b.requestFrom((int)a, 1) == 1) return b.read();
  b.beginTransmission(a); b.write(reg);
  lastErr2 = b.endTransmission(true);
  if (lastErr2 == 0 && b.requestFrom((int)a, 1) == 1) return b.read();
  return -1;
}

// --------------------------------------------------------------- PCA9685 ----
uint8_t PCA = 0x40;                           // 0x40 unless the A0-A5 address pads are bridged
void pcaBegin() {
  writeReg(PCA, 0x00, 0x10);                  // sleep so the prescaler can be set
  writeReg(PCA, 0xFE, 121);                   // 25 MHz / (4096 * 50 Hz) - 1 -> 50 Hz servo pulses
  writeReg(PCA, 0x00, 0x20);                  // wake, register auto-increment
  delay(2);
  writeReg(PCA, 0x00, 0xA0);                  // restart
}
void servoOff(uint8_t ch) {                   // no pulses at all: the servo goes limp and quiet
  Wire.beginTransmission(PCA);
  Wire.write(0x06 + 4 * ch);
  Wire.write(0); Wire.write(0); Wire.write(0); Wire.write(0x10);   // FULL_OFF bit
  Wire.endTransmission();
}
void servoUs(uint8_t ch, int us) {            // pulse width in microseconds (1500 = center)
  uint16_t off = (uint32_t)us * 4096 / 20000;
  Wire.beginTransmission(PCA);
  Wire.write(0x06 + 4 * ch);
  Wire.write(0); Wire.write(0); Wire.write(off & 0xFF); Wire.write(off >> 8);
  Wire.endTransmission();
}

// -------------------------------------------------------------- MPU-6050 ----
uint8_t mpuAddr = 0x68;
int whoAmI = -1;
float ax, ay, az, gx, gy, gz, gzBias = 0;
int mpuReads = 0, mpuFails = 0;
bool mpuRead() {
  mpuReads++;
  MPU_BUS.beginTransmission(mpuAddr); MPU_BUS.write(0x3B);
  if (MPU_BUS.endTransmission(false) != 0) { mpuFails++; return false; }
  if (MPU_BUS.requestFrom((int)mpuAddr, 14) != 14) { mpuFails++; while (MPU_BUS.available()) MPU_BUS.read(); return false; }
  int16_t v[7];
  for (int i = 0; i < 7; i++) { uint8_t hi = MPU_BUS.read(), lo = MPU_BUS.read(); v[i] = (int16_t)((hi << 8) | lo); }
  ax = v[0] / 16384.0; ay = v[1] / 16384.0; az = v[2] / 16384.0;          // g (+-2 g range)
  gx = v[4] / 32.8;    gy = v[5] / 32.8;    gz = v[6] / 32.8 - gzBias;    // deg/s (+-1000 range)
  return true;
}

// Number formatting without printf floats (float printf support varies by core).
const char *fs(float v, int dec) {
  static char bufs[12][14];
  static int i = 0;
  char *o = bufs[i++ % 12];
  if (isnan(v)) { strcpy(o, "--"); return o; }
  long scale = dec == 2 ? 100 : (dec == 1 ? 10 : 1);
  long n = lroundf(v * scale);
  char sign = n < 0 ? '-' : '+';
  n = labs(n);
  if (dec) snprintf(o, 14, "%c%ld.%0*ld", sign, n / scale, dec, n % scale);
  else snprintf(o, 14, "%c%ld", sign, n);
  return o;
}

// ------------------------------------------------------------ test state ----
const char *NAMES[5] = {"HEAD", "L ARM", "R ARM", "L LEG", "R LEG"};
bool hasPca, hasOled, hasMpu, mpuReady = false, sweepDone = false;
int pwrMgmt = -1, mpuWakes = 0;
int idleSda = -1, idleScl = -1;                 // A4/A5 levels before the bus starts: 1 = pulled up
bool mpuBusOk = false;                          // A4/A5 bus started (only if both lines were pulled up)                 // MPU sleep register, and how often it had to be re-woken
int cycle = 0, servoCh = -1, step = 0;
unsigned long stepAt = 0, lastImu = 0;
float yaw = 0, yawPlus = NAN, yawMinus = NAN;   // head yaw measured by the gyro during the head test
char shared[800];                               // last report, handed to the Bridge thread
char others[120] = "";                          // any unexpected I2C addresses
char mpuDiag[120] = "";                         // how the MPU answers, for debugging

bool oledPresent(uint8_t a) {                   // a harmless write: command 0xE3 is a no-op
  for (int tries = 0; tries < 3; tries++) {
    Wire.beginTransmission(a); Wire.write(0x00); Wire.write(0xE3);
    if (Wire.endTransmission() == 0) return true;
  }
  return false;
}

void scan() {
  // the PCA9685: 0x40, or any 0x40-0x7F address it was strapped to (0x70 is its all-call address)
  PCA = 0x40;
  hasPca = present(0x40);
  for (uint8_t a = 0x41; !hasPca && a < 0x80; a++)
    if (a != 0x70 && a != 0x68 && a != 0x69 && present(a) && readReg(a, 0xFE) >= 0) { PCA = a; hasPca = true; }
  // diagnostics for the MPU: raw 1-byte read, then WHO_AM_I both ways
  if (mpuBusOk) {
    int n = MPU_BUS.requestFrom(0x68, 1); int raw = n == 1 ? MPU_BUS.read() : -1;
    int w = readReg(0x68, 0x75, MPU_BUS);
    snprintf(mpuDiag, sizeof(mpuDiag), "raw read %d -> 0x%02X; WHO_AM_I %d (repeated-start err %d, stop err %d)",
             n, raw & 0xFF, w, lastErr1, lastErr2);
  }
  hasMpu = false;
  if (mpuBusOk) for (uint8_t a : {0x68, 0x69})                  // identify it by its WHO_AM_I register, with retries
    for (int tries = 0; !hasMpu && tries < 3; tries++) {
      int w = readReg(a, 0x75, MPU_BUS);
      if (w >= 0) { hasMpu = true; mpuAddr = a; whoAmI = w; }
    }
  // the OLED last, and only ever written to: reading from an SSD1306 can upset the bus
  hasOled = oledPresent(0x3C) || oledPresent(0x3D);
  oled.addr = oledPresent(0x3C) ? 0x3C : 0x3D;
  others[0] = 0;
  for (uint8_t a = 0x08; a < 0x78; a++) {
    if ((hasPca && a == PCA) || a == 0x70 || a == 0x3C || a == 0x3D || (hasMpu && a == mpuAddr)) continue;   // 0x70 = PCA9685 all-call
    if (present(a)) { char t[8]; snprintf(t, sizeof(t), " 0x%02X", a); strncat(others, t, sizeof(others) - strlen(others) - 1); }
  }
}

const char *gravityAxis() {
  float m[6] = {ax, -ax, ay, -ay, az, -az};
  const char *n[6] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  int best = 0;
  for (int i = 1; i < 6; i++) if (m[i] > m[best]) best = i;
  return n[best];
}

void buildReport() {
  char r[800];
  snprintf(r, sizeof(r),
           "== Chris hardware test, cycle %d ==\n"
           "PCA9685 (0x%02X): %s\n"
           "OLED (0x%02X):    %s (writes ok %d, failed %d)\n"
           "MPU-6050 (0x%02X, on A4/A5): %s (WHO_AM_I 0x%02X, expect 0x68)\n"
           "other I2C devices:%s (probes needing a retry so far: %d)\n"
           "MPU diag: %s; data reads %d, failed %d; PWR_MGMT_1 0x%02X; re-woken %d times\n"

           "servo: %s\n"
           "accel g: x %s  y %s  z %s  -> gravity on %s %s\n"
           "gyro deg/s: x %s  y %s  z %s\n"
           "head test: + pulse turned the head %s deg, - pulse %s deg (gyro; +=left, expect about +-36)",
           cycle, PCA, hasPca ? "OK" : "MISSING", oled.addr, hasOled ? "OK" : "MISSING", oled.okWrites, oled.badWrites, mpuAddr,
           hasMpu ? (mpuReady ? "OK" : "found, but setup writes failed") : "MISSING", whoAmI & 0xFF, others[0] ? others : " none", probeFails, mpuDiag, mpuReads, mpuFails, pwrMgmt & 0xFF, mpuWakes,

           sweepDone ? "sweep done, all servos off (restart the app to sweep again)" : servoCh < 0 ? "starting" : NAMES[servoCh],
           fs(ax, 2), fs(ay, 2), fs(az, 2), gravityAxis(), (az > 0.8 ? "(z up: OK)" : "(expected +Z: check mounting)"),
           fs(gx, 1), fs(gy, 1), fs(gz, 1), fs(yawPlus, 0), fs(yawMinus, 0));
  noInterrupts();
  memcpy(shared, r, sizeof(shared));
  interrupts();
}

String report() {
  char copy[800];
  noInterrupts();
  memcpy(copy, shared, sizeof(copy));
  interrupts();
  return String(copy);
}

void drawScreen() {
  if (!hasOled) return;
  char l[32];
  oled.beginDraw();
  oled.background(0, 0, 0);
  oled.clear();
  oled.stroke(0xFFFFFF);
  oled.textFont(Font_5x7);
  oled.line8(0, "CHRIS HARDWARE TEST");
  snprintf(l, sizeof(l), "PCA %s  IMU %s", hasPca ? "OK" : "--", hasMpu ? "OK" : "--");
  oled.line8(1, l);
  snprintf(l, sizeof(l), "SERVO %s", sweepDone ? "DONE, OFF" : servoCh < 0 ? "WAIT" : NAMES[servoCh]);
  oled.line8(2, l);
  snprintf(l, sizeof(l), "AX%s AY%s", fs(ax, 2), fs(ay, 2));
  oled.line8(3, l);
  snprintf(l, sizeof(l), "AZ%s GRAV %s", fs(az, 2), gravityAxis());
  oled.line8(4, l);
  snprintf(l, sizeof(l), "GZ%s YAW%s", fs(gz, 1), fs(yaw, 0));
  oled.line8(5, l);
  snprintf(l, sizeof(l), "HEAD+ %s  HEAD- %s", fs(yawPlus, 0), fs(yawMinus, 0));
  oled.line8(6, l);
  snprintf(l, sizeof(l), "CYCLE %d", cycle);
  oled.line8(7, l);
  oled.endDraw();
  oled.show();
}

// Write a register and read it back, retrying: the bus drops the odd transfer.
bool writeRegChecked(uint8_t a, uint8_t reg, uint8_t v, Bus &b = Wire) {
  for (int tries = 0; tries < 3; tries++) {
    writeReg(a, reg, v, b);
    if (readReg(a, reg, b) == v) return true;
  }
  return false;
}

void mpuInit() {
  bool ok = writeRegChecked(mpuAddr, 0x6B, 0x00, MPU_BUS);   // wake up
  ok &= writeRegChecked(mpuAddr, 0x1B, 0x10, MPU_BUS);       // gyro +-1000 deg/s: a fast servo turn is ~360 deg/s
  ok &= writeRegChecked(mpuAddr, 0x1A, 0x03, MPU_BUS);       // 44 Hz low-pass filter against servo buzz
  if (!ok) return;
  delay(100);
  gzBias = 0;
  float sum = 0; int n = 0;                         // gyro z bias: hold still for 1 s
  for (int i = 0; i < 100; i++) { if (mpuRead()) { sum += gz; n++; } delay(10); }
  gzBias = n ? sum / n : 0;
  mpuReady = true;
}

void setup() {
  Bridge.begin();
  Bridge.provide("report", report);
  Wire.begin();
  Wire.setClock(100000);                      // longer wires through the doll: stay at standard speed
  // (Switching A4/A5 to plain digital pins to test for pull-ups crashed the sketch on
  // this core, so they are only ever used as I2C.)
  MPU_BUS.begin();
  MPU_BUS.setClock(100000);
  mpuBusOk = true;
  delay(200);
  scan();
  if (hasOled) {
    oled.begin();
    // Screen test 1 (3 s): "entire display on" (0xA5) lights every pixel without using
    // the image memory at all. Turns on the booster both ways: SSD1306 (0x8D 0x14) and
    // SH1106 (0xAD 0x8B), full contrast.
    for (uint8_t c : {0xAE, 0x8D, 0x14, 0xAD, 0x8B, 0x81, 0xFF, 0xA5, 0xAF}) oled.cmd(c);
    oled.cmds({0xAE, 0x8D, 0x14, 0xAD, 0x8B, 0x81, 0xFF, 0xA5, 0xAF});   // same, as one message
    delay(3000);
    oled.cmd(0xA4);                           // back to showing the image memory
    // Screen test 2 (2 s): image memory all white.
    memset(oled.buf, 0xFF, sizeof(oled.buf));
    oled.show();
    delay(2000);
  }
  if (hasPca) { pcaBegin(); for (int c = 0; c < 5; c++) servoUs(c, 1500); }
  if (hasMpu) mpuInit();
  buildReport();
  drawScreen();
  stepAt = millis() + 2000;
  lastImu = millis();
}

void loop() {
  unsigned long now = millis();
  if (mpuReady && now - lastImu >= 5) {         // 200 Hz: integrate head yaw from gyro z
    float dt = (now - lastImu) / 1000.0;
    lastImu = now;
    if (mpuRead()) yaw += gz * dt;
  }
  static unsigned long lastScan = 0;
  if (sweepDone && now - lastScan >= 5000) {   // after the sweep: keep re-checking the bus every 5 s
    lastScan = now; scan();
    // A reset MPU-6050 wakes up asleep (PWR_MGMT_1 = 0x40) and reads all zeros: wake it again.
    pwrMgmt = hasMpu ? readReg(mpuAddr, 0x6B, MPU_BUS) : -1;
    if (hasMpu && (!mpuReady || pwrMgmt != 0)) { mpuReady = false; mpuInit(); mpuWakes++; }
  }
  if (!sweepDone && now >= stepAt) {
    // each servo: center -> +400 us -> -400 us -> center, 800 ms apart
    if (servoCh < 0) { servoCh = 0; step = 0; yaw = 0; }
    const int pulse[4] = {1500, 1900, 1100, 1500};
    if (hasPca) servoUs(servoCh, pulse[step]);
    if (servoCh == 0 && step == 2) yawPlus = yaw;    // reading taken just before the next move
    if (servoCh == 0 && step == 3) yawMinus = yaw;
    stepAt = now + 800;
    if (++step == 4) {
      step = 0;
      if (++servoCh == 5) {                      // one sweep only, then let every servo go limp
        servoCh = -1; cycle++;
        sweepDone = true;
        if (hasPca) for (int c = 0; c < 16; c++) servoOff(c);
      }
      if (servoCh == 0) yaw = 0;
    }
  }
  static unsigned long lastDraw = 0;
  // A full screen redraw keeps the I2C bus busy ~100 ms, which would leave gaps in the
  // gyro integration, so the screen pauses while the head test runs.
  if (now - lastDraw >= 500) {
    lastDraw = now;
    buildReport();
    if (servoCh != 0) drawScreen();
  }
  delay(2);
}
