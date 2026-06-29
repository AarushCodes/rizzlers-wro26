/* =====================================================================
 *  SANDHI - Robotic Reassembly of Fractured Cultural Artifacts
 *  WRO 2026 Future Innovators (Senior)
 *  ---------------------------------------------------------------------
 *  Firmware  : Arduino Mega 2560 + RAMPS 1.4 (clone)   target: arduino:avr:mega
 *  Author    : The Rizzlers (mechanical / firmware)
 *  Spec ref  : the Sandhi design spec  s5.4, s11, s16
 *
 *  ROLE OF THE ARDUINO (s3.1): hard real-time only. It performs
 *  coordinated stepping, X/Y homing, theta/Z/gripper actuation, the
 *  E-stop and the watchdog. It makes NO planning decisions - the laptop
 *  is the brain and streams the absolute targets of s16 over USB serial.
 *
 *  ACTUATORS (s5.1):
 *    X axis  : NEMA17 + A4988 (RAMPS X driver socket), GT2 belt, 300 mm
 *    Y axis  : NEMA17 + A4988 (RAMPS Y driver socket), GT2 belt, 300 mm
 *    theta   : 28BYJ-48 + ULN2003 on AUX-2  (FULL4WIRE), GT2 belt to a
 *              BOUGHT bearing (not the motor shaft), +/-200 deg
 *    Z lift  : MG996R servo on RAMPS servo header (fail-safe up), 30 mm
 *    gripper : MG90S servo on RAMPS servo header (compliant pinch jaws)
 *    backlight: LED strip via the RAMPS D9 power MOSFET
 *
 *  SENSORS:
 *    X/Y min endstops on the RAMPS endstop headers (homing reference).
 *    theta is vision-referenced and Z is servo-absolute -> no endstops.
 *    A sense line reports the state of the HARDWARE E-stop, which cuts
 *    the motor power rail independently of this firmware (s5.4).
 *
 *  PROTOCOL (s16): USB serial, 115200 baud, line-delimited ASCII.
 *  Strict request -> "ok ..." / "err ..." handshake. The laptop never
 *  sends the next motion command until it receives "ok".
 *
 *  SAFETY (s5.4, s16):
 *    - 1 s watchdog halts motion if the laptop heartbeat is lost.
 *    - Soft limits are enforced HERE regardless of the commanded target.
 *    - Hardware E-stop cuts motor power; software ESTOP latches a halt.
 * ===================================================================== */

#include <AccelStepper.h>
#include <Servo.h>

// --- forward declarations (functions used before their definition) ---
void pumpSerialByte();
void handleLine(char *line);
void engageEstop();
void enableSteppers(bool en);
bool hardwareEstopPressed();

/* =====================================================================
 *  1. PIN MAP  (RAMPS 1.4 standard assignments)
 * ===================================================================== */
// --- X stepper (A4988 in the RAMPS "X" socket) ---
#define X_STEP_PIN      54
#define X_DIR_PIN       55
#define X_ENABLE_PIN    38   // active LOW
// --- Y stepper (A4988 in the RAMPS "Y" socket) ---
#define Y_STEP_PIN      60
#define Y_DIR_PIN       61
#define Y_ENABLE_PIN    56   // active LOW
// --- X/Y min endstops (RAMPS endstop headers) ---
#define X_MIN_PIN        3
#define Y_MIN_PIN       14
// --- theta : 28BYJ-48 via ULN2003 on the AUX-2 header (4-wire) ---
//     AccelStepper FULL4WIRE; the (IN1,IN3,IN2,IN4) order matches the
//     28BYJ-48 coil sequence when wired through a ULN2003 board.
#define TH_IN1          40
#define TH_IN2          42
#define TH_IN3          44
#define TH_IN4          66
// --- servos on the RAMPS servo headers ---
#define Z_SERVO_PIN     11   // MG996R  (Z lift)
#define GRIP_SERVO_PIN   6   // MG90S   (gripper)
// --- backlight LED strip on the RAMPS D9 MOSFET output ---
#define BACKLIGHT_PIN    9
// --- hardware E-stop auxiliary sense (NC contact -> reads LOW when OK,
//     opens HIGH via INPUT_PULLUP when the mushroom button is pressed) ---
#define ESTOP_SENSE_PIN 18

/* =====================================================================
 *  2. MECHANICS / CALIBRATION CONSTANTS
 *  All values are the committed defaults from the spec; the ones marked
 *  [calibrated] are refined by the laptop's auto-calibration (s6) and
 *  flashed in, but the firmware is fully functional on these defaults.
 * ===================================================================== */
// X/Y: NEMA17 (200 full steps/rev) + 20-tooth GT2 pulley (40 mm/rev)
//      at 1/16 microstepping -> 3200 steps / 40 mm = 80 steps/mm.
const float X_STEPS_PER_MM = 80.0f;
const float Y_STEPS_PER_MM = 80.0f;

// theta: 28BYJ-48 ~2038 full-steps/rev * 3.75 belt reduction / 360 deg
//        ~= 21.23 steps/deg   [calibrated]
const float TH_STEPS_PER_DEG = 21.23f;

// --- Soft-limit envelope (s5.1). Enforced regardless of command. ---
const float X_MIN_MM   = 0.0f,   X_MAX_MM = 300.0f;
const float Y_MIN_MM   = 0.0f,   Y_MAX_MM = 300.0f;
const float TH_MIN_DEG = -200.0f, TH_MAX_DEG = 200.0f;
const float Z_MIN_MM   = 0.0f,   Z_MAX_MM = 30.0f;
const float GRIP_MIN_MM = 0.0f,  GRIP_MAX_MM = 100.0f;

// --- Z servo angle map (fail-safe UP: larger H -> lifted) [calibrated] ---
const int   Z_ANGLE_AT_MIN = 35;    // H = 0 mm  (lowest)
const int   Z_ANGLE_AT_MAX = 125;   // H = 30 mm (lifted / safe)

// --- Gripper servo angle map [calibrated] ---
//     larger width -> more open. OPEN drives to the full-open angle.
const int   GRIP_ANGLE_AT_MIN = 18;   // jaws fully closed  (W = 0 mm)
const int   GRIP_ANGLE_AT_MAX = 165;  // jaws fully open    (W = 100 mm)

// --- Motion dynamics ---
const float XY_MAX_SPEED   = 6000.0f; // steps/s ceiling (~75 mm/s)
const float XY_ACCEL       = 3000.0f; // steps/s^2
const float TH_MAX_SPEED   = 600.0f;  // steps/s (28BYJ is slow)
const float TH_ACCEL       = 300.0f;  // steps/s^2
const float HOME_SPEED     = 1600.0f; // steps/s seek speed for homing
const float HOME_SPEED_SLOW = 400.0f; // steps/s precise re-approach
const float TH_BACKLASH_DEG = 4.0f;   // unidirectional take-up (s5.1)

// --- Imaging PARK pose (outside the camera field, s5.5) ---
const float PARK_X_MM = 0.0f;
const float PARK_Y_MM = 300.0f;
const float PARK_Z_MM = 30.0f;        // lifted

// --- Timing ---
const unsigned long WATCHDOG_MS = 1000;  // s16: 1 s heartbeat watchdog
const unsigned long SERVO_SETTLE_MS = 350;
const int  RX_BUF_LEN = 64;

/* =====================================================================
 *  3. GLOBAL STATE
 * ===================================================================== */
AccelStepper stepX(AccelStepper::DRIVER, X_STEP_PIN, X_DIR_PIN);
AccelStepper stepY(AccelStepper::DRIVER, Y_STEP_PIN, Y_DIR_PIN);
AccelStepper stepT(AccelStepper::FULL4WIRE, TH_IN1, TH_IN3, TH_IN2, TH_IN4);
Servo zServo;
Servo gripServo;

float curTheta = 0.0f;     // last commanded theta (deg)
float curZ     = PARK_Z_MM;// last commanded Z height (mm)
float curGrip  = GRIP_MAX_MM; // last commanded jaw width (mm)
bool  backlightOn = false;
bool  homed       = false;
bool  estopLatched = false; // software/hardware E-stop latch

char  rxBuf[RX_BUF_LEN];
int   rxLen = 0;
unsigned long lastRxMs = 0; // heartbeat: time of last byte received

/* =====================================================================
 *  4. LOW-LEVEL HELPERS
 * ===================================================================== */
void enableSteppers(bool en) {
  // A4988 enable is active LOW. The 28BYJ/ULN2003 is released by
  // AccelStepper::disableOutputs() (drops all four coils).
  digitalWrite(X_ENABLE_PIN, en ? LOW : HIGH);
  digitalWrite(Y_ENABLE_PIN, en ? LOW : HIGH);
  if (en) stepT.enableOutputs(); else stepT.disableOutputs();
}

bool hardwareEstopPressed() {
  // NC mushroom switch wired to GND through the pin with INPUT_PULLUP:
  // closed (OK) -> LOW; pressed/opened -> HIGH.
  return digitalRead(ESTOP_SENSE_PIN) == HIGH;
}

int zHeightToAngle(float h) {
  h = constrain(h, Z_MIN_MM, Z_MAX_MM);
  float a = Z_ANGLE_AT_MIN + (Z_ANGLE_AT_MAX - Z_ANGLE_AT_MIN) * (h - Z_MIN_MM) / (Z_MAX_MM - Z_MIN_MM);
  return (int)(a + 0.5f);
}

int gripWidthToAngle(float w) {
  w = constrain(w, GRIP_MIN_MM, GRIP_MAX_MM);
  float a = GRIP_ANGLE_AT_MIN + (GRIP_ANGLE_AT_MAX - GRIP_ANGLE_AT_MIN) * (w - GRIP_MIN_MM) / (GRIP_MAX_MM - GRIP_MIN_MM);
  return (int)(a + 0.5f);
}

// Engage the software E-stop: stop motion now, drop all drivers, latch.
void engageEstop() {
  stepX.stop(); stepY.stop(); stepT.stop();
  stepX.setCurrentPosition(stepX.currentPosition());
  stepY.setCurrentPosition(stepY.currentPosition());
  enableSteppers(false);
  estopLatched = true;
}

/* =====================================================================
 *  5. BLOCKING MOTION DRIVER WITH WATCHDOG + E-STOP
 *  Runs the given steppers to their targets while continuing to service
 *  the serial port (so the heartbeat keeps arriving). Returns:
 *     0 = arrived, 1 = watchdog timeout, 2 = E-stop tripped
 * ===================================================================== */
int runBlocking(AccelStepper *a, AccelStepper *b) {
  for (;;) {
    bool moving = false;
    if (a && a->distanceToGo() != 0) { a->run(); moving = true; }
    if (b && b->distanceToGo() != 0) { b->run(); moving = true; }
    if (!moving) return 0;                 // both axes arrived

    // keep the heartbeat fresh while a long move is in flight
    pumpSerialByte();

    // hardware E-stop has top priority
    if (hardwareEstopPressed()) { engageEstop(); return 2; }

    // 1 s watchdog (s16): halt motion if the laptop went silent
    if (millis() - lastRxMs > WATCHDOG_MS) {
      if (a) a->stop();
      if (b) b->stop();
      enableSteppers(false);
      return 1;
    }
  }
}

/* =====================================================================
 *  6. HOMING  (X/Y to min endstops; s5.4 "X/Y home on startup")
 * ===================================================================== */
bool homeAxis(AccelStepper *st, int endstopPin, float stepsPerMm, float maxTravelMm) {
  // 1) fast seek toward min until the endstop triggers
  st->setMaxSpeed(HOME_SPEED);
  st->setAcceleration(XY_ACCEL);
  st->move(-(long)((maxTravelMm + 20.0f) * stepsPerMm));
  while (digitalRead(endstopPin) == HIGH) {     // endstop reads LOW when hit
    st->run();
    pumpSerialByte();
    if (hardwareEstopPressed()) { engageEstop(); return false; }
    if (millis() - lastRxMs > WATCHDOG_MS) { st->stop(); enableSteppers(false); return false; }
    if (st->distanceToGo() == 0) return false;  // never found endstop
  }
  st->stop();
  // 2) back off 5 mm
  st->setCurrentPosition(0);
  st->runToNewPosition((long)(5.0f * stepsPerMm));
  // 3) slow precise re-approach
  st->setMaxSpeed(HOME_SPEED_SLOW);
  st->move(-(long)(10.0f * stepsPerMm));
  while (digitalRead(endstopPin) == HIGH) {
    st->run();
    if (st->distanceToGo() == 0) break;
  }
  st->stop();
  st->setCurrentPosition(0);                    // this corner is BED origin
  st->setMaxSpeed(XY_MAX_SPEED);
  return true;
}

/* =====================================================================
 *  7. COMMAND IMPLEMENTATIONS (s16)
 *  Each returns true and prints exactly one "ok ..." line on success, or
 *  prints "err ..." and returns false. The dispatcher guarantees a
 *  single ack per command.
 * ===================================================================== */

bool doHome() {
  // Re-homing also clears a latched E-stop once the hardware line is safe.
  if (hardwareEstopPressed()) { Serial.println(F("err ESTOP")); return false; }
  estopLatched = false;
  enableSteppers(true);
  bool okx = homeAxis(&stepX, X_MIN_PIN, X_STEPS_PER_MM, X_MAX_MM);
  bool oky = okx ? homeAxis(&stepY, Y_MIN_PIN, Y_STEPS_PER_MM, Y_MAX_MM) : false;
  if (okx && oky) {
    homed = true;
    Serial.println(F("ok HOMED"));
    return true;
  }
  homed = false;
  Serial.println(F("err HOME"));
  return false;
}

bool doMove(float x, float y, float f) {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  if (!homed)       { Serial.println(F("err NOTHOMED")); return false; }
  // soft limits enforced here regardless of the commanded target (s16)
  if (x < X_MIN_MM || x > X_MAX_MM || y < Y_MIN_MM || y > Y_MAX_MM) {
    Serial.println(F("err RANGE")); return false;
  }
  if (f <= 0) f = 50.0f;                          // sane default mm/s
  enableSteppers(true);
  float sps = constrain(f * X_STEPS_PER_MM, 100.0f, XY_MAX_SPEED);
  stepX.setMaxSpeed(sps); stepY.setMaxSpeed(sps);
  stepX.setAcceleration(XY_ACCEL); stepY.setAcceleration(XY_ACCEL);
  stepX.moveTo((long)(x * X_STEPS_PER_MM));
  stepY.moveTo((long)(y * Y_STEPS_PER_MM));
  int r = runBlocking(&stepX, &stepY);
  if (r == 2) { Serial.println(F("err ESTOP")); return false; }
  if (r == 1) { Serial.println(F("err WATCHDOG")); return false; }
  Serial.println(F("ok"));
  return true;
}

bool doRot(float a) {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  if (a < TH_MIN_DEG || a > TH_MAX_DEG) { Serial.println(F("err RANGE")); return false; }
  enableSteppers(true);
  stepT.setMaxSpeed(TH_MAX_SPEED);
  stepT.setAcceleration(TH_ACCEL);
  // Unidirectional final approach (s5.1) to take up GT2/bearing backlash:
  // if the move would arrive travelling negative, first overshoot below
  // the target by the take-up margin, then approach upward into it.
  long target = (long)(a * TH_STEPS_PER_DEG);
  if (target < stepT.currentPosition()) {
    long pre = (long)((a - TH_BACKLASH_DEG) * TH_STEPS_PER_DEG);
    stepT.moveTo(pre);
    int r1 = runBlocking(&stepT, NULL);
    if (r1 == 2) { Serial.println(F("err ESTOP")); return false; }
    if (r1 == 1) { Serial.println(F("err WATCHDOG")); return false; }
  }
  stepT.moveTo(target);
  int r = runBlocking(&stepT, NULL);
  if (r == 2) { Serial.println(F("err ESTOP")); return false; }
  if (r == 1) { Serial.println(F("err WATCHDOG")); return false; }
  curTheta = a;
  Serial.println(F("ok"));
  return true;
}

bool doZmove(float h) {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  if (h < Z_MIN_MM || h > Z_MAX_MM) { Serial.println(F("err RANGE")); return false; }
  zServo.write(zHeightToAngle(h));
  delay(SERVO_SETTLE_MS);
  curZ = h;
  Serial.println(F("ok"));
  return true;
}

bool doGrip(float w) {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  if (w < GRIP_MIN_MM || w > GRIP_MAX_MM) { Serial.println(F("err RANGE")); return false; }
  gripServo.write(gripWidthToAngle(w));
  delay(SERVO_SETTLE_MS);
  curGrip = w;
  Serial.println(F("ok"));
  return true;
}

bool doOpen() {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  gripServo.write(GRIP_ANGLE_AT_MAX);
  delay(SERVO_SETTLE_MS);
  curGrip = GRIP_MAX_MM;
  Serial.println(F("ok"));
  return true;
}

bool doLight(bool on) {
  backlightOn = on;
  digitalWrite(BACKLIGHT_PIN, on ? HIGH : LOW);
  Serial.println(F("ok"));
  return true;
}

bool doPark() {
  if (estopLatched) { Serial.println(F("err ESTOP")); return false; }
  if (!homed)       { Serial.println(F("err NOTHOMED")); return false; }
  zServo.write(zHeightToAngle(PARK_Z_MM));   // lift first so nothing drags
  delay(SERVO_SETTLE_MS);
  curZ = PARK_Z_MM;
  enableSteppers(true);
  stepX.setMaxSpeed(XY_MAX_SPEED); stepY.setMaxSpeed(XY_MAX_SPEED);
  stepX.setAcceleration(XY_ACCEL); stepY.setAcceleration(XY_ACCEL);
  stepX.moveTo((long)(PARK_X_MM * X_STEPS_PER_MM));
  stepY.moveTo((long)(PARK_Y_MM * Y_STEPS_PER_MM));
  int r = runBlocking(&stepX, &stepY);
  if (r == 2) { Serial.println(F("err ESTOP")); return false; }
  if (r == 1) { Serial.println(F("err WATCHDOG")); return false; }
  Serial.println(F("ok"));
  return true;
}

void doStatus() {
  // s16: "ok S=..." machine-readable single line of positions + flags.
  float xmm = stepX.currentPosition() / X_STEPS_PER_MM;
  float ymm = stepY.currentPosition() / Y_STEPS_PER_MM;
  Serial.print(F("ok S="));
  Serial.print(F("X="));   Serial.print(xmm, 2);
  Serial.print(F(" Y="));  Serial.print(ymm, 2);
  Serial.print(F(" A="));  Serial.print(curTheta, 2);
  Serial.print(F(" Z="));  Serial.print(curZ, 2);
  Serial.print(F(" W="));  Serial.print(curGrip, 2);
  Serial.print(F(" L="));  Serial.print(backlightOn ? 1 : 0);
  Serial.print(F(" HOMED="));  Serial.print(homed ? 1 : 0);
  Serial.print(F(" ESTOP="));  Serial.print((estopLatched || hardwareEstopPressed()) ? 1 : 0);
  Serial.println();
}

bool doEstop() {
  engageEstop();
  Serial.println(F("ok ESTOP"));
  return true;
}

/* =====================================================================
 *  8. PARSER + DISPATCHER
 *  Tokenises a line and reads the labelled numeric fields (X/Y/F/A/H/W).
 * ===================================================================== */
bool readField(const char *s, char key, float *out) {
  // find " <key>" or a leading "<key>" then parse the number after it
  for (const char *p = s; *p; ++p) {
    if (*p == key && (p == s || *(p - 1) == ' ')) {
      char *end;
      float v = strtod(p + 1, &end);
      if (end != p + 1) { *out = v; return true; }
    }
  }
  return false;
}

void handleLine(char *line) {
  // upper-case the verb tokens for case-insensitive matching
  for (char *p = line; *p; ++p) *p = toupper(*p);
  while (*line == ' ') line++;            // trim leading spaces
  if (*line == '\0') return;              // ignore blank lines (no ack)

  if (strncmp(line, "HOME", 4) == 0 && (line[4] == '\0' || line[4] == ' ')) {
    doHome();
  } else if (strncmp(line, "MOVE", 4) == 0) {
    float x, y, f = 0;
    if (readField(line, 'X', &x) && readField(line, 'Y', &y)) {
      readField(line, 'F', &f);
      doMove(x, y, f);
    } else Serial.println(F("err BADARG"));
  } else if (strncmp(line, "ROT", 3) == 0) {
    float a;
    if (readField(line, 'A', &a)) doRot(a);
    else Serial.println(F("err BADARG"));
  } else if (strncmp(line, "ZMOVE", 5) == 0) {
    float h;
    if (readField(line, 'H', &h)) doZmove(h);
    else Serial.println(F("err BADARG"));
  } else if (strncmp(line, "GRIP", 4) == 0) {
    float w;
    if (readField(line, 'W', &w)) doGrip(w);
    else Serial.println(F("err BADARG"));
  } else if (strncmp(line, "OPEN", 4) == 0) {
    doOpen();
  } else if (strncmp(line, "LIGHT", 5) == 0) {
    if (strstr(line, "BACK"))     doLight(true);
    else if (strstr(line, "OFF")) doLight(false);
    else Serial.println(F("err BADARG"));
  } else if (strncmp(line, "PARK", 4) == 0) {
    doPark();
  } else if (strncmp(line, "STATUS", 6) == 0) {
    doStatus();
  } else if (strncmp(line, "ESTOP", 5) == 0) {
    doEstop();
  } else {
    Serial.println(F("err UNKNOWN"));
  }
}

/* =====================================================================
 *  9. SERIAL SERVICE
 *  pumpSerialByte() pulls at most one byte so it can be called from
 *  inside motion loops without blocking the steppers. Every received
 *  byte refreshes the watchdog heartbeat.
 * ===================================================================== */
void pumpSerialByte() {
  if (!Serial.available()) return;
  char c = (char)Serial.read();
  lastRxMs = millis();                    // heartbeat
  if (c == '\r') return;
  if (c == '\n') {
    rxBuf[rxLen] = '\0';
    char tmp[RX_BUF_LEN];
    strncpy(tmp, rxBuf, RX_BUF_LEN);
    rxLen = 0;
    handleLine(tmp);
  } else if (rxLen < RX_BUF_LEN - 1) {
    rxBuf[rxLen++] = c;
  } else {
    rxLen = 0;                            // overflow: drop the line
    Serial.println(F("err OVERFLOW"));
  }
}

/* =====================================================================
 *  10. SETUP / LOOP
 * ===================================================================== */
void setup() {
  pinMode(X_ENABLE_PIN, OUTPUT);
  pinMode(Y_ENABLE_PIN, OUTPUT);
  pinMode(X_MIN_PIN, INPUT_PULLUP);
  pinMode(Y_MIN_PIN, INPUT_PULLUP);
  pinMode(BACKLIGHT_PIN, OUTPUT);
  pinMode(ESTOP_SENSE_PIN, INPUT_PULLUP);
  digitalWrite(BACKLIGHT_PIN, LOW);

  stepX.setMaxSpeed(XY_MAX_SPEED); stepX.setAcceleration(XY_ACCEL);
  stepY.setMaxSpeed(XY_MAX_SPEED); stepY.setAcceleration(XY_ACCEL);
  stepT.setMaxSpeed(TH_MAX_SPEED); stepT.setAcceleration(TH_ACCEL);
  enableSteppers(false);                  // motors released until a command

  zServo.attach(Z_SERVO_PIN);
  gripServo.attach(GRIP_SERVO_PIN);
  zServo.write(zHeightToAngle(PARK_Z_MM));    // fail-safe up
  gripServo.write(GRIP_ANGLE_AT_MAX);         // jaws open

  Serial.begin(115200);
  lastRxMs = millis();
  Serial.println(F("ok SANDHI READY"));   // banner; laptop waits for this
}

void loop() {
  // drain any queued serial bytes (also refreshes the heartbeat)
  while (Serial.available()) pumpSerialByte();

  // standing hardware E-stop guard while idle
  if (hardwareEstopPressed() && !estopLatched) {
    engageEstop();
  }
}
