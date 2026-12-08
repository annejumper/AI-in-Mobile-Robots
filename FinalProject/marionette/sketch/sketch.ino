// Microcontroller side of the marionette: the LED matrix is Chris's face.
//
// Linux (python/main.py) calls these over the Bridge:
//   show_text(text) -> scroll text once across the matrix, then go back to the face
//   set_face(n)     -> show face n (0 happy, 1 sad, 2 surprised, 3 thinking,
//                      4 sleepy, 5 love, 6 angry, 7 idle)
//   busy()          -> 1 while text is still scrolling, else 0
//
// Bridge calls arrive on their own thread and only store what was asked;
// loop() does the drawing, so a long scroll never blocks the Bridge.

#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <ArduinoGraphics.h>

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
};
const int NUM_FACES = sizeof(FACES) / sizeof(FACES[0]);

Arduino_LED_Matrix matrix;

char pendingText[128];
volatile bool textPending = false;
volatile bool scrolling = false;
volatile int wantedFace = 7;
int shownFace = -1;

void show_text(String text) {
  noInterrupts();
  text.toCharArray(pendingText, sizeof(pendingText));
  textPending = true;
  scrolling = true;
  interrupts();
}

void set_face(int n) {
  if (n >= 0 && n < NUM_FACES) wantedFace = n;
}

int busy() {
  return scrolling ? 1 : 0;
}

void drawFace(int n) {
  matrix.beginDraw();
  matrix.clear();
  matrix.stroke(0xFFFFFFFF);
  for (int r = 0; r < ROWS; r++)
    for (int c = 0; c < COLS; c++)
      if (FACES[n][r][c] == '#') matrix.point(c, r);
  matrix.endDraw();
}

void scrollText(const char *text) {
  matrix.beginDraw();
  matrix.clear();
  matrix.stroke(0xFFFFFFFF);
  matrix.textScrollSpeed(SCROLL_SPEED_MS);
  matrix.textFont(Font_5x7);
  matrix.beginText(COLS, 1, 0xFFFFFF);   // start just off the right edge
  matrix.println(text);
  matrix.endText(SCROLL_LEFT);
  matrix.endDraw();
}

void setup() {
  matrix.begin();
  Bridge.begin();
  Bridge.provide("show_text", show_text);
  Bridge.provide("set_face", set_face);
  Bridge.provide("busy", busy);
  drawFace(wantedFace);
  shownFace = wantedFace;
}

void loop() {
  if (textPending) {
    char text[128];
    noInterrupts();
    memcpy(text, pendingText, sizeof(text));
    textPending = false;
    interrupts();
    scrollText(text);          // blocks until the text has scrolled off
    if (!textPending) scrolling = false;
    shownFace = -1;            // redraw the face afterwards
  }
  if (wantedFace != shownFace) {
    shownFace = wantedFace;
    drawFace(shownFace);
  }
  delay(20);
}
