// Chris the Marionette: hardware test.
//
// Wiring under test (all on the header SDA/SCL bus, 3.3 V logic):
//   PCA9685 servo driver  0x40   ch0 head, ch1 left arm, ch2 right arm, ch3 left leg, ch4 right leg
//   OLED chest screen     0x3C   (SSD1306 or SH1106, 128x64)
//   MPU-6050 in the head  0x68   x forward, y left, z up
//
// What it does, over and over:
//   1. scans the I2C bus and says which of the three boards answered
//   2. moves each servo in turn: center, +36 deg, -36 deg, center
//      (while the head moves, the gyro measures how far it really turned)
//   3. shows live accelerometer/gyro readings and checks z points up
// Everything is drawn on the OLED and also returned by report() over the
// Bridge, which python/main.py prints to the app log.
#include <Arduino_RouterBridge.h>
#include <ArduinoGraphics.h>
#include <Wire.h>
#include <math.h>
#include <stdlib.h>

// ------------------------------------------------------------------ OLED ----
// A 128x64 1-bit framebuffer; ArduinoGraphics supplies text and shapes.
class Oled : public ArduinoGraphics {
 public:
  uint8_t addr = 0x3C;
  uint8_t colOffset = 0;            // 2 for an SH1106 (picture shifted / noise on the right edge)
  uint8_t buf[8][128];
  Oled() : ArduinoGraphics(128, 64) {}
  void cmd(uint8_t c) { Wire.beginTransmission(addr); Wire.write(0x00); Wire.write(c); Wire.endTransmission(); }
  int begin() override {
    const uint8_t init[] = {0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0xA1, 0xC8,
                            0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF};
    for (uint8_t c : init) cmd(c);
    memset(buf, 0, sizeof(buf));
    return 1;
  }
  void set(int x, int y, uint8_t r, uint8_t g, uint8_t b) override {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    if (r | g | b) buf[y >> 3][x] |= (1 << (y & 7));
    else buf[y >> 3][x] &= ~(1 << (y & 7));
  }
  void show() {
    for (uint8_t p = 0; p < 8; p++) {
      cmd(0xB0 | p);
      cmd(0x00 | (colOffset & 0x0F));
      cmd(0x10 | (colOffset >> 4));
      for (int x = 0; x < 128; x += 16) {
        Wire.beginTransmission(addr);
        Wire.write(0x40);
        Wire.write(&buf[p][x], 16);
        Wire.endTransmission();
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
bool present(uint8_t a) {
  Wire.beginTransmission(a);
  return Wire.endTransmission() == 0;
}
void writeReg(uint8_t a, uint8_t reg, uint8_t v) {
  Wire.beginTransmission(a); Wire.write(reg); Wire.write(v); Wire.endTransmission();
}
int readReg(uint8_t a, uint8_t reg) {
  Wire.beginTransmission(a); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom((int)a, 1) != 1) return -1;
  return Wire.read();
}

// --------------------------------------------------------------- PCA9685 ----
const uint8_t PCA = 0x40;
void pcaBegin() {
  writeReg(PCA, 0x00, 0x10);                  // sleep so the prescaler can be set
  writeReg(PCA, 0xFE, 121);                   // 25 MHz / (4096 * 50 Hz) - 1 -> 50 Hz servo pulses
  writeReg(PCA, 0x00, 0x20);                  // wake, register auto-increment
  delay(2);
  writeReg(PCA, 0x00, 0xA0);                  // restart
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
bool mpuRead() {
  Wire.beginTransmission(mpuAddr); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)mpuAddr, 14) != 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) { uint8_t hi = Wire.read(), lo = Wire.read(); v[i] = (int16_t)((hi << 8) | lo); }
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
bool hasPca, hasOled, hasMpu;
int cycle = 0, servoCh = -1, step = 0;
unsigned long stepAt = 0, lastImu = 0;
float yaw = 0, yawPlus = NAN, yawMinus = NAN;   // head yaw measured by the gyro during the head test
char shared[600];                               // last report, handed to the Bridge thread
char others[120] = "";                          // any unexpected I2C addresses

void scan() {
  hasPca = present(PCA);
  hasOled = present(0x3C) || present(0x3D);
  oled.addr = present(0x3C) ? 0x3C : 0x3D;
  hasMpu = present(0x68) || present(0x69);
  mpuAddr = present(0x68) ? 0x68 : 0x69;
  others[0] = 0;
  for (uint8_t a = 0x08; a < 0x78; a++) {
    if (a == PCA || a == 0x70 || a == oled.addr || a == mpuAddr) continue;   // 0x70 = PCA9685 all-call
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
  char r[600];
  snprintf(r, sizeof(r),
           "== Chris hardware test, cycle %d ==\n"
           "PCA9685 (0x40): %s\n"
           "OLED (0x%02X):    %s\n"
           "MPU-6050 (0x%02X): %s (WHO_AM_I 0x%02X, expect 0x68)\n"
           "other I2C devices:%s\n"
           "servo: %s\n"
           "accel g: x %s  y %s  z %s  -> gravity on %s %s\n"
           "gyro deg/s: x %s  y %s  z %s\n"
           "head test: + pulse turned the head %s deg, - pulse %s deg (gyro; +=left, expect about +-36)",
           cycle, hasPca ? "OK" : "MISSING", oled.addr, hasOled ? "OK" : "MISSING", mpuAddr,
           hasMpu ? "OK" : "MISSING", whoAmI & 0xFF, others[0] ? others : " none",
           servoCh < 0 ? "resting at center" : NAMES[servoCh],
           fs(ax, 2), fs(ay, 2), fs(az, 2), gravityAxis(), (az > 0.8 ? "(z up: OK)" : "(expected +Z: check mounting)"),
           fs(gx, 1), fs(gy, 1), fs(gz, 1), fs(yawPlus, 0), fs(yawMinus, 0));
  noInterrupts();
  memcpy(shared, r, sizeof(shared));
  interrupts();
}

String report() {
  char copy[600];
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
  snprintf(l, sizeof(l), "SERVO %s", servoCh < 0 ? "REST" : NAMES[servoCh]);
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

void setup() {
  Bridge.begin();
  Bridge.provide("report", report);
  Wire.begin();
  Wire.setClock(100000);                      // longer wires through the doll: stay at standard speed
  delay(200);
  scan();
  if (hasOled) oled.begin();
  if (hasPca) { pcaBegin(); for (int c = 0; c < 5; c++) servoUs(c, 1500); }
  if (hasMpu) {
    writeReg(mpuAddr, 0x6B, 0x00);            // wake up
    writeReg(mpuAddr, 0x1B, 0x10);            // gyro +-1000 deg/s: a fast servo turn is ~360 deg/s
    writeReg(mpuAddr, 0x1A, 0x03);            // 44 Hz low-pass filter against servo buzz
    delay(100);
    whoAmI = readReg(mpuAddr, 0x75);
    float sum = 0; int n = 0;                 // gyro z bias: hold still for 1 s at boot
    for (; n < 100; n++) { mpuRead(); sum += gz; delay(10); }
    gzBias = sum / n;
  }
  buildReport();
  drawScreen();
  stepAt = millis() + 2000;
  lastImu = millis();
}

void loop() {
  unsigned long now = millis();
  if (hasMpu && now - lastImu >= 5) {         // 200 Hz: integrate head yaw from gyro z
    float dt = (now - lastImu) / 1000.0;
    lastImu = now;
    if (mpuRead()) yaw += gz * dt;
  }
  if (now >= stepAt) {
    // each servo: center -> +400 us -> -400 us -> center, 800 ms apart
    if (servoCh < 0) { servoCh = 0; step = 0; yaw = 0; }
    const int pulse[4] = {1500, 1900, 1100, 1500};
    if (hasPca) servoUs(servoCh, pulse[step]);
    if (servoCh == 0 && step == 2) yawPlus = yaw;    // reading taken just before the next move
    if (servoCh == 0 && step == 3) yawMinus = yaw;
    stepAt = now + 800;
    if (++step == 4) {
      step = 0;
      if (++servoCh == 5) { servoCh = -1; cycle++; scan(); stepAt = now + 4000; }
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
