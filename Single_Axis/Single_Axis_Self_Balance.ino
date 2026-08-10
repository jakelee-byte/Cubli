/*
 * pendulum_angle_motor.ino
 * ESP32-S3 + MPU6050 (GY-521) tilt angle + RioRand/ZS-X11H brushless control
 *
 * Reads the MPU6050 on SDA=6 / SCL=7 and continuously prints how many degrees
 * the sensor is tilted off vertical, using a complementary filter
 * (accelerometer + gyroscope) for a clean, responsive angle.
 *
 * Motor control (over Serial Monitor, 115200 baud) still works:
 *   s=start  x=stop  +/-=speed  0-9=preset  f=full  ?=status
 *
 * WIRING
 *   MPU6050 VCC -> 3V3   GND -> GND   SDA -> GPIO 6   SCL -> GPIO 7
 *   Motor signal: ESP32 GPIO 14 -> board "P",  ESP32 GND -> board "G"
 *   (Tools: enable "USB CDC On Boot" for the Serial Monitor over native USB.)
 *
 * TILT AXIS NOTE:
 *   This computes tilt in ONE plane (rotation about the sensor's X axis).
 *   If the number doesn't move when your pendulum tips, or reads ~90 when
 *   vertical, your board is mounted on a different axis -> see USE_X_AXIS below.
 */

#include <Wire.h>

// ---------- Pins ----------
const int SDA_PIN  = 6;
const int SCL_PIN  = 7;
const int PWM_PIN  = 14;

// ---------- Motor PWM ----------
const int PWM_FREQ = 1000;
const int PWM_RES  = 8;
const int DUTY_MAX = 255;
int  duty    = 40;
bool running = false;

// ---------- MPU6050 ----------
const uint8_t MPU_ADDR = 0x68;
const float ACCEL_SCALE = 16384.0;  // LSB/g   at +/-2g
const float GYRO_SCALE  = 131.0;    // LSB/dps at +/-250 dps

// Set to true to compute tilt about the Y axis instead of X, if your
// pendulum tips in the other plane.
const bool USE_X_AXIS = false;

float angle = 0.0;        // filtered absolute tilt (degrees)
float angleCenter = 0.0;  // orientation that counts as balanced/upright
float gyroBias = 0.0;     // measured gyro zero-rate offset (dps)
unsigned long lastMicros = 0;
unsigned long lastPrint  = 0;
const unsigned long PRINT_MS = 150;

// ---------- I2C helpers ----------
void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

// Reads accel (g) and gyro (dps). Returns the two axes we need.
void readMPU(float &accAngleComponent, float &gyroRate) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);                 // ACCEL_XOUT_H
  Wire.endTransmission(false);
  Wire.requestFrom((int)MPU_ADDR, 14);

  int16_t ax = (Wire.read() << 8) | Wire.read();
  int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();         // temperature (skip)
  int16_t gx = (Wire.read() << 8) | Wire.read();
  int16_t gy = (Wire.read() << 8) | Wire.read();
  int16_t gz = (Wire.read() << 8) | Wire.read();

  float fax = ax / ACCEL_SCALE;
  float fay = ay / ACCEL_SCALE;
  float faz = az / ACCEL_SCALE;

  if (USE_X_AXIS) {
    accAngleComponent = atan2(fax, faz) * RAD_TO_DEG;   // tip about Y
    gyroRate = gy / GYRO_SCALE;
  } else {
    accAngleComponent = atan2(fay, faz) * RAD_TO_DEG;   // tip about X
    gyroRate = gx / GYRO_SCALE;
  }
}

// ---------- Motor ----------
void applyMotor() { ledcWrite(PWM_PIN, running ? duty : 0); }

void status() {
  Serial.print("[");
  Serial.print(running ? "RUNNING" : "stopped");
  Serial.print("] duty=");
  Serial.print(duty);
  Serial.print("/255  tilt=");
  Serial.print(angle - angleCenter, 1);
  Serial.println(" deg");
}

void handleSerial() {
  if (!Serial.available()) return;
  char c = Serial.read();
  switch (c) {
    case 'c': calibrateCenter(); return;
    case 's': running = true;  Serial.println("-> start"); break;
    case 'x': running = false; Serial.println("-> STOP");  break;
    case '+': duty = min(duty + 5, DUTY_MAX); break;
    case '-': duty = max(duty - 5, 0);        break;
    case 'f': duty = DUTY_MAX; break;
    case '?': status(); return;
    default:
      if (c >= '0' && c <= '9') duty = ((c - '0') * DUTY_MAX) / 10;
      else return;
  }
  applyMotor();
}

// Triggered by pressing 'c'. Hold the rig at the balanced/centered position
// while this runs. For 5 seconds it averages the gyro (zero-rate bias) and the
// accelerometer angle; that average angle becomes the new center (zero).
void calibrateCenter() {
  Serial.println("Calibrating - HOLD at center for 5 seconds...");
  unsigned long start = millis();
  long   n        = 0;
  float  gyroSum  = 0;
  float  accelSum = 0;
  while (millis() - start < 5000) {
    float a, g;
    readMPU(a, g);
    gyroSum  += g;
    accelSum += a;
    n++;
    delay(3);
  }
  gyroBias    = gyroSum  / n;   // zero-rate offset
  angleCenter = accelSum / n;   // held position = new center

  // Reset the filter so it starts from the freshly measured center.
  angle      = angleCenter;
  lastMicros = micros();

  Serial.print("Gyro bias = ");
  Serial.print(gyroBias, 3);
  Serial.print(" dps  ->  center set to ");
  Serial.print(angleCenter, 1);
  Serial.println(" deg. Now reads 0 at center.");
}

void setup() {
  Serial.begin(115200);
  delay(500);

  // Motor PWM
  ledcAttach(PWM_PIN, PWM_FREQ, PWM_RES);
  applyMotor();

  // I2C + MPU6050
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  mpuWrite(0x6B, 0x00);             // wake up (clear sleep bit)
  delay(100);

  // Seed the filter with the accelerometer angle so it starts sane. The real
  // center is set later when you press 'c' while holding at the balanced pose.
  float a, g;
  readMPU(a, g);
  angle = a;
  lastMicros = micros();

  Serial.println("Ready. Hold the rig at center and press 'c' to calibrate (5 s).");
  Serial.println("Motor commands: s x + - 0-9 f ?");
}

void loop() {
  handleSerial();

  float accAngle, gyroRate;
  readMPU(accAngle, gyroRate);
  gyroRate -= gyroBias;

  unsigned long now = micros();
  float dt = (now - lastMicros) / 1e6;
  lastMicros = now;

  // Complementary filter: trust gyro short-term, accel long-term.
  angle = 0.98 * (angle + gyroRate * dt) + 0.02 * accAngle;

  if (millis() - lastPrint >= PRINT_MS) {
    lastPrint = millis();
    Serial.print("Tilt: ");
    Serial.print(angle - angleCenter, 1);
    Serial.println(" deg from balanced");
  }
}