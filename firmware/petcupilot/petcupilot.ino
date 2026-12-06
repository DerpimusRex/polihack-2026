#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <math.h>
#include <string.h>
#include <Adafruit_BME280.h>
#include "model_rf.h"

// ============================================================================
// Petcupilot — Autonomous Edge-AI Driver Risk & Rental Fleet Logger (ESP32)
//
// Hardware Stack (Minimal High-Signal Configuration):
//   - ESP32 DevKit
//   - MPU-9250 / MPU-6500 (I2C 0x68/0x69, SDA=21, SCL=22) @ 200 Hz
//     Configured directly over I2C for +-8g, +-500 dps, and 92 Hz DLPF
//   - BME280   (I2C 0x77/0x76, shared bus) @ 1 Hz (temp, humidity, dew spread)
//   - MicroSD  (SPI CS=5, FAT32) — stores 200 Hz ML CSVs & rental trip logs
//   - Button   (GPIO 4, INPUT_PULLUP to GND)
//   - LED      (GPIO 2) — mode/recording/trip indicator + danger strobe
//   - Buzzer   (GPIO 27) — danger alerts + mode/button audio cues
//
// Two Operating Modes (switch via 2.5s button hold or USB command "MODE"):
//   1. MODE_TRAIN (ML Data Collection):
//      - Long press (0.8s): cycle label 0..3 (SMOOTH, COBBLESTONES, ROUGH, HARSH)
//      - Short press: 1.5s hands-off arming delay -> record 200 Hz /ride_XXX.csv
//      - Short press again: stop & flush CSV cleanly
//   2. MODE_FLEET (Real-Life Rental Bike Use Case):
//      - Parked/Docked standby: 0 SD writes while stationary
//      - Undocked: auto-starts trip when motion lasts >= 1.0 s
//      - Riding: 5 Hz real-time Driver Risk alerts + 1 Hz SD telemetry logging
//      - Ended: closes trip & writes adaptive-pricing summary when EITHER:
//          (a) button short-pressed (simulates bike locked into a dock station)
//          (b) bike remains stationary >= AUTO_STOP_IDLE_MS (long parked stop)
//
// Data Transfer:
//   - Strictly offline onto MicroSD during rides (no Wi-Fi / GSM power drain).
//   - Synced over USB Serial (115200 baud) only when connected to laptop/dock:
//     Commands: HELP, STATUS, LIST, GET /ride_001.csv, SYNC, CLEAR_TRIPS,
//               CLEAR_RIDES, MODE, LIVE, LABEL 0..3, REC
// ============================================================================

// ---------------- PIN DEFINITIONS ----------------
#define PIN_SDA     21
#define PIN_SCL     22
#define PIN_SD_CS   5
#define PIN_BUTTON  13
#define PIN_LED     2
#define PIN_BUZZER  27

// Loudity LD-BZPG-2312-1 has a built-in 3.3 kHz DC oscillator (1.5-24 VDC):
// drive via DC HIGH/LOW pulses (do NOT drive with external tone() PWM)
constexpr bool BUZZER_IS_ACTIVE = true;

// ---------------- OPERATING & TIMING CONFIG ----------------
enum OperatingMode : uint8_t {
  MODE_TRAIN = 0,  // Collect labeled 200 Hz CSV clips for ML training
  MODE_FLEET = 1   // Autonomous station-to-station / long-stop rental logger
};

// Trained model is now loaded in model_rf.h -> boot straight into autonomous FLEET mode!
// (Hold button >= 2.5s or type MODE TRAIN anytime if you want to record more CSV clips.)
constexpr OperatingMode DEFAULT_MODE = MODE_FLEET;

constexpr uint32_t SAMPLE_PERIOD_US       = 5000;   // Exact 200 Hz (5 ms)
constexpr uint16_t WINDOW_N               = 200;    // 1.0 s sliding window
constexpr uint16_t HOP_N                  = 40;     // 0.2 s stride (5 Hz inference)
constexpr uint16_t RAW_BUF_SAMPLES        = 200;    // 1.0 s per SD CSV write block

// Training-clip arming delay so finger release shake never enters /ride_XXX.csv
constexpr uint32_t TRAIN_ARM_DELAY_MS     = 1500;

// Rental Fleet Auto-Trip thresholds
// 15000 ms (15 s) for toy-wheel rig testing; use 240000-300000 ms (4-5 min) on a real bike
constexpr uint32_t AUTO_STOP_IDLE_MS      = 15000;
constexpr uint8_t  UNDOCK_ACTIVE_WINDOWS  = 5;      // 5 * 0.2s = 1.0s motion -> start trip

// Motion, Impact & Risk thresholds
constexpr float    STATIONARY_VIB_G       = 0.030f; // High-pass vertical RMS gate
constexpr float    STATIONARY_GYRO_STD    = 3.5f;   // Gyro variation gate (immune to DC offset)
constexpr float    IMPACT_THRESHOLD_G     = 4.5f;   // Severe crash/pothole shock (+-8g range)
constexpr float    RISK_CAUTION_THRESH    = 0.45f;
constexpr float    RISK_CRITICAL_THRESH   = 0.72f;

// Button timing
constexpr uint32_t BTN_DEBOUNCE_MS        = 40;
constexpr uint32_t BTN_LABEL_HOLD_MS      = 800;    // 0.8s: cycle class label in TRAIN
constexpr uint32_t BTN_MODE_HOLD_MS       = 2500;   // 2.5s: toggle TRAIN <-> FLEET

//MPU-9250 / MPU-6500 scales (+-8g = 4096 LSB/g, +-500 dps = 65.5 LSB/(deg/s))
constexpr float    ACCEL_LSB_TO_G         = 1.0f / 4096.0f;
constexpr float    GYRO_LSB_TO_DPS        = 1.0f / 65.5f;

const char* FLEET_TRIPS_PATH   = "/fleet_trips.jsonl";
const char* TRIP_SAMPLES_PATH  = "/trip_samples.jsonl";

static const char* CLASS_NAMES[4] = {
  "SMOOTH_PAVEMENT",
  "COBBLESTONES",
  "ROUGH_LOOSE",
  "HARSH_MANEUVER"
};

static const char* SPEED_TIER_NAMES[3] = {
  "STOPPED",
  "SLOW",
  "FAST"
};

// Base dry tire-surface grip ceiling for classes 0..2
static constexpr float BASE_SURFACE_MU[3] = { 0.85f, 0.55f, 0.40f };

// ---------------- DATA STRUCTURES ----------------
struct RawSample {
  uint32_t ts_ms;
  float    ax, ay, az;        // g (+-8g full scale)
  float    gx, gy, gz;        // deg/s (+-500 dps full scale, bias-corrected)
  float    temp_c;
  float    hum_pct;
  float    press_hpa;
  float    dew_spread_c;
  uint8_t  label;             // 0..3 ground-truth class
};

struct InferenceSnapshot {
  uint32_t ts_ms;
  uint32_t trip_id;
  bool     stationary;
  uint8_t  surface_idx;       // Dominant surface 0..2
  uint8_t  top_class_idx;     // Dominant overall class 0..3
  uint8_t  speed_tier;        // 0=STOPPED, 1=SLOW, 2=FAST
  float    speed_proxy;       // 0.0 .. 1.0 conditioned rolling intensity
  float    mu_est;            // Available grip supply (0.12 .. 0.90)
  float    maneuver_g;        // Sustained horizontal demand (g)
  float    vib_rms_g;         // High-pass vertical vibration RMS (g)
  float    gyro_peak_dps;     // Sustained turn/swerve peak (deg/s)
  float    harsh_prob;        // Model probability of harsh maneuver (0..1)
  float    driver_risk;       // Combined Driver Risk score (0.0 .. 1.0)
  float    temp_c;
  float    hum_pct;
  float    dew_spread_c;
  uint8_t  frost_risk;        // 0=dry, 1=damp/cold, 2=frost/black-ice warning
  uint8_t  impact;            // 1 if peak total G >= IMPACT_THRESHOLD_G
  float    impact_g;          // Peak total G in window
  uint8_t  alert;             // 1 if critical driver risk / impact / frost
  uint32_t infer_us;          // Inference + feature extraction time (us)
};

struct TripSummary {
  uint32_t trip_id;
  char     end_reason[20];
  uint32_t duration_sec;
  uint32_t moving_sec;
  float    avg_risk;
  float    peak_risk;
  uint32_t high_risk_sec;
  uint32_t critical_sec;
  uint32_t harsh_sec;
  uint32_t rough_sec;
  uint16_t impact_count;
  float    min_mu;
  uint8_t  risk_score_100;
  float    pricing_mult;
};

enum SdCmdType : uint8_t {
  CMD_OPEN_RIDE_CSV,
  CMD_WRITE_RAW_CSV,
  CMD_CLOSE_RIDE_CSV,
  CMD_APPEND_TRIP_SAMPLE,
  CMD_WRITE_TRIP_SUMMARY,
  CMD_USB_LIST_FILES,
  CMD_USB_GET_FILE,
  CMD_USB_SYNC_TRIPS,
  CMD_USB_CLEAR_TRIPS,
  CMD_USB_CLEAR_RIDES
};

struct SdCmd {
  SdCmdType         type;
  uint8_t           bufIdx;
  uint16_t          count;
  char              filename[28];
  InferenceSnapshot snap;
  TripSummary       summary;
};

// ---------------- BUFFERS & RTOS HANDLES ----------------
static RawSample rawBuffers[2][RAW_BUF_SAMPLES];
static volatile bool rawBufBusy[2] = { false, false };
static QueueHandle_t sdQueue = nullptr;

// 1.0 s (200-sample) ring buffer on Core 1 + static feature scratchpad
struct ImuPoint { float ax, ay, az, gx, gy, gz; };
static ImuPoint imuRing[WINDOW_N];
static uint16_t ringHead  = 0;
static uint16_t ringCount = 0;

static float fAv[WINDOW_N], fAh[WINDOW_N], fW[WINDOW_N];
static float fAvLp[WINDOW_N], fAhLp[WINDOW_N], fWLp[WINDOW_N];
static float fV[WINDOW_N], fMa3[WINDOW_N], fMa9[WINDOW_N];
static float fPrefix[WINDOW_N + 1];

// ---------------- GLOBAL STATE ----------------
Adafruit_BME280 bme;
uint8_t mpuAddr = 0x68;
bool    mpuOk   = false;
bool    bmeOk   = false;
bool    sdOk    = false;

volatile OperatingMode currentMode     = DEFAULT_MODE;
volatile bool          isRecordingCsv  = false;
volatile bool          isArmingCsv     = false;
uint32_t               armStartMs      = 0;
volatile uint8_t       currentLabel    = 0;
volatile uint32_t      droppedBlocks   = 0;
volatile bool          liveUsbStream   = false; // Quiet until requested over USB
volatile bool          usbTransferBusy = false;

// Validated 1 Hz BME280 readings
bool  bmeHasValid     = false;
float cachedTemp      = 20.0f;
float cachedHum       = 50.0f;
float cachedPress     = 1013.2f;
float cachedDewSpread = 10.0f;

// Adaptive gravity direction & stationary gyro bias trackers
bool  imuTrackInit = false;
float gEmaX = 0.0f, gEmaY = 0.0f, gEmaZ = 1.0f;
float gyroBiasX = 0.0f, gyroBiasY = 0.0f, gyroBiasZ = 0.0f;

// Fleet Auto-Trip state machine (Core 1)
bool     tripActive             = false;
uint32_t nextTripId             = 1;
uint32_t tripStartMs            = 0;
uint32_t stationarySinceMs      = 0;
uint8_t  movingStreak           = 0;
uint32_t lastImpactCountedMs    = 0;

// Per-trip 1 Hz accumulators
uint32_t tripTotalSec           = 0;
uint32_t tripMovingSec          = 0;
float    tripMovingRiskSum      = 0.0f;
float    tripPeakRisk           = 0.0f;
uint32_t tripHighRiskSec        = 0;
uint32_t tripCriticalSec        = 0;
uint32_t tripHarshSec           = 0;
uint32_t tripRoughSec           = 0;
uint16_t tripImpactCount        = 0;
float    tripMinMu              = 1.0f;

// Non-blocking LED & Buzzer pulse-train state
uint8_t  ledBlinkRemaining    = 0;
uint32_t ledBlinkNextMs       = 0;
bool     ledBlinkPhase        = false;
uint8_t  buzzerPulseRemaining = 0;
uint32_t buzzerPulseNextMs    = 0;
bool     buzzerPulsePhase     = false;
uint16_t buzzerPulseOnMs      = 60;
uint16_t buzzerPulseFreqHz    = 2000;
uint32_t buzzerOffAtMs        = 0;
bool     buzzerActive         = false;
uint32_t alertHoldUntilMs     = 0;

InferenceSnapshot latestSnap = {};

// ---------------- BUZZER & LED FEEDBACK ----------------
void startBuzzerTone(uint16_t freqHz, uint32_t durationMs) {
  buzzerPulseRemaining = 0; // Cancel queued multi-pulse train on direct tone
  if (BUZZER_IS_ACTIVE) {
    digitalWrite(PIN_BUZZER, HIGH);
  } else {
    tone(PIN_BUZZER, freqHz);
  }
  buzzerActive = true;
  buzzerOffAtMs = millis() + durationMs;
}

void stopBuzzer() {
  if (BUZZER_IS_ACTIVE) {
    digitalWrite(PIN_BUZZER, LOW);
  } else {
    noTone(PIN_BUZZER);
  }
  buzzerActive = false;
}

void queueStatusBlinks(uint8_t count, uint16_t chirpFreqHz, uint16_t chirpMs = 60) {
  uint32_t now = millis();
  ledBlinkRemaining = count * 2;
  ledBlinkPhase = false;
  ledBlinkNextMs = now;
  if (chirpFreqHz > 0 && count > 0) {
    stopBuzzer();
    buzzerPulseRemaining = count * 2;
    buzzerPulsePhase     = false;
    buzzerPulseNextMs    = now;
    buzzerPulseOnMs      = chirpMs;
    buzzerPulseFreqHz    = chirpFreqHz;
  }
}

void updateAlertsAndFeedback(uint32_t nowMs) {
  if (buzzerActive && (int32_t)(nowMs - buzzerOffAtMs) >= 0) {
    stopBuzzer();
  }

  // Priority 1: Active critical Driver Risk / impact alert (rapid staccato alarm)
  if ((int32_t)(alertHoldUntilMs - nowMs) > 0) {
    buzzerPulseRemaining = 0;
    uint32_t phase = nowMs % 240;
    digitalWrite(PIN_LED, (phase < 120) ? HIGH : LOW);
    if (phase < 95 && !buzzerActive) {
      startBuzzerTone(2500, 90);
    }
    return;
  }

  // Drive multi-pulse buzzer confirmation ticks (essential for active DC buzzers)
  if (buzzerPulseRemaining > 0 && (int32_t)(nowMs - buzzerPulseNextMs) >= 0) {
    buzzerPulsePhase = !buzzerPulsePhase;
    if (buzzerPulsePhase) {
      if (BUZZER_IS_ACTIVE) digitalWrite(PIN_BUZZER, HIGH);
      else                  tone(PIN_BUZZER, buzzerPulseFreqHz);
      buzzerPulseNextMs = nowMs + buzzerPulseOnMs;
    } else {
      stopBuzzer();
      buzzerPulseNextMs = nowMs + 85;
    }
    buzzerPulseRemaining--;
  }

  // Priority 2: 1.5s hands-off arming countdown before TRAIN CSV starts
  if (isArmingCsv) {
    uint32_t phase = (nowMs - armStartMs) % 300;
    digitalWrite(PIN_LED, (phase < 150) ? HIGH : LOW);
    return;
  }

  // Priority 3: Status blink sequence (label / mode / trip event)
  if (ledBlinkRemaining > 0) {
    if ((int32_t)(nowMs - ledBlinkNextMs) >= 0) {
      ledBlinkPhase = !ledBlinkPhase;
      digitalWrite(PIN_LED, ledBlinkPhase ? HIGH : LOW);
      ledBlinkRemaining--;
      ledBlinkNextMs = nowMs + 130;
    }
    return;
  }

  // Priority 4: Steady indicator
  if (currentMode == MODE_TRAIN) {
    digitalWrite(PIN_LED, isRecordingCsv ? HIGH : LOW);
  } else {
    // In FLEET mode: brief heartbeat blink while trip is active, OFF when docked
    if (tripActive) {
      digitalWrite(PIN_LED, ((nowMs % 1200) < 120) ? HIGH : LOW);
    } else {
      digitalWrite(PIN_LED, LOW);
    }
  }
}

// ---------------- DIRECT MPU-9250 / MPU-6500 DRIVER (+-8g, 92 Hz DLPF) ----------------
void mpuWriteReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool probeAndInitMPU() {
  const uint8_t candidates[2] = { 0x68, 0x69 };
  for (uint8_t addr : candidates) {
    Wire.beginTransmission(addr);
    Wire.write(0x75); // WHO_AM_I
    if (Wire.endTransmission(false) != 0) continue;
    if (Wire.requestFrom(addr, (uint8_t)1) != 1) continue;
    uint8_t who = Wire.read();
    // 0x71/0x73 = MPU-9250/9255, 0x70 = MPU-6500, 0x68 = MPU-6050
    if (who == 0x71 || who == 0x73 || who == 0x70 || who == 0x68 || who == 0x75) {
      mpuAddr = addr;
      mpuWriteReg(mpuAddr, 0x6B, 0x01); // Wake up, PLL clock
      delay(40);
      mpuWriteReg(mpuAddr, 0x1A, 0x02); // Gyro DLPF = 92 Hz (anti-alias @ 200 Hz)
      mpuWriteReg(mpuAddr, 0x1B, 0x08); // Gyro full-scale = +-500 dps
      mpuWriteReg(mpuAddr, 0x1C, 0x10); // Accel full-scale = +-8g (no clipping!)
      mpuWriteReg(mpuAddr, 0x1D, 0x02); // Accel DLPF = 92 Hz
      mpuWriteReg(mpuAddr, 0x19, 0x04); // Sample rate = 1000 / (1 + 4) = 200 Hz
      Serial.printf("[OK]   MPU IMU initialized at 0x%02X (WHO_AM_I=0x%02X, +-8g, 92Hz DLPF)\n", mpuAddr, who);
      return true;
    }
  }
  return false;
}

bool readMPU6Axis(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(mpuAddr, (uint8_t)14, (uint8_t)true) != 14) return false;

  int16_t rawAx = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAy = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAz = (int16_t)((Wire.read() << 8) | Wire.read());
  Wire.read(); Wire.read(); // Skip IMU die temperature
  int16_t rawGx = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawGy = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawGz = (int16_t)((Wire.read() << 8) | Wire.read());

  ax = rawAx * ACCEL_LSB_TO_G;
  ay = rawAy * ACCEL_LSB_TO_G;
  az = rawAz * ACCEL_LSB_TO_G;
  gx = rawGx * GYRO_LSB_TO_DPS - gyroBiasX;
  gy = rawGy * GYRO_LSB_TO_DPS - gyroBiasY;
  gz = rawGz * GYRO_LSB_TO_DPS - gyroBiasZ;
  return true;
}

void calibrateGyroOnBoot() {
  // Measure static factory gyro offset (~200 ms) so MPU zero-rate bias (often 5-15 dps)
  // never tricks the stationary gate into thinking the board is moving at rest.
  gyroBiasX = 0.0f;
  gyroBiasY = 0.0f;
  gyroBiasZ = 0.0f;
  float sumGx = 0.0f, sumGy = 0.0f, sumGz = 0.0f;
  float minMag = 99.0f, maxMag = 0.0f;
  int valid = 0;

  for (int i = 0; i < 80; i++) {
    float ax, ay, az, gx, gy, gz;
    if (readMPU6Axis(ax, ay, az, gx, gy, gz)) {
      float mag = sqrtf(ax * ax + ay * ay + az * az);
      if (mag < minMag) minMag = mag;
      if (mag > maxMag) maxMag = mag;
      sumGx += gx;
      sumGy += gy;
      sumGz += gz;
      valid++;
    }
    delay(2);
  }

  if (valid >= 40 && (maxMag - minMag) < 0.25f) {
    gyroBiasX = sumGx / (float)valid;
    gyroBiasY = sumGy / (float)valid;
    gyroBiasZ = sumGz / (float)valid;
    Serial.printf("[CAL]  Gyro zero-bias: X=%.2f Y=%.2f Z=%.2f dps\n", gyroBiasX, gyroBiasY, gyroBiasZ);
  } else {
    Serial.println("[CAL]  Skipped boot gyro bias (board moved during startup; will auto-trim at rest)");
  }
}

// ---------------- BME280 MICROCLIMATE HELPERS ----------------
float calcDewPoint(float tempC, float humPct) {
  if (humPct <= 0.5f) return tempC;
  const float a = 17.625f;
  const float b = 243.04f;
  float gamma = logf(humPct / 100.0f) + (a * tempC) / (b + tempC);
  return (b * gamma) / (a - gamma);
}

void pollBme280() {
  if (!bmeOk) return;
  float t = bme.readTemperature();
  float h = bme.readHumidity();
  float p = bme.readPressure() / 100.0f;

  if (isnan(t) || isnan(h) || isnan(p)) return;
  if (t < -40.0f || t > 85.0f) return;
  if (h < 0.0f   || h > 100.0f) return;
  if (p < 300.0f || p > 1100.0f) return;

  cachedTemp      = t;
  cachedHum       = h;
  cachedPress     = p;
  cachedDewSpread = t - calcDewPoint(t, h);
  bmeHasValid     = true;
}

// ---------------- O(N) SYMMETRIC MOVING AVERAGE & 12-FEATURE EXTRACTOR ----------------
// Identical math to Python training script (zero train-to-ESP32 skew)
static void boxcarSmooth(const float *in, float *out, int n, int halfWin) {
  fPrefix[0] = 0.0f;
  for (int i = 0; i < n; i++) {
    fPrefix[i + 1] = fPrefix[i] + in[i];
  }
  for (int i = 0; i < n; i++) {
    int lo = (i - halfWin < 0) ? 0 : (i - halfWin);
    int hi = (i + halfWin >= n) ? (n - 1) : (i + halfWin);
    out[i] = (fPrefix[hi + 1] - fPrefix[lo]) / (float)(hi - lo + 1);
  }
}

void runEdgeInference(InferenceSnapshot &out) {
  uint32_t t0Us = micros();

  // Normalize slow-EMA gravity unit vector for mounting-angle invariance
  float gNorm = sqrtf(gEmaX * gEmaX + gEmaY * gEmaY + gEmaZ * gEmaZ);
  if (gNorm < 0.1f) gNorm = 1.0f;
  const float gxHat = gEmaX / gNorm;
  const float gyHat = gEmaY / gNorm;
  const float gzHat = gEmaZ / gNorm;

  float peakTotalG = 0.0f;
  float jerkSqSum  = 0.0f;
  float wSum       = 0.0f;
  float wSqSum     = 0.0f;

  uint16_t oldestIdx = (ringHead + WINDOW_N - ringCount) % WINDOW_N;
  ImuPoint prevPt = imuRing[oldestIdx];

  for (uint16_t i = 0; i < WINDOW_N; i++) {
    const ImuPoint &pt = imuRing[(oldestIdx + i) % WINDOW_N];

    float aMag = sqrtf(pt.ax * pt.ax + pt.ay * pt.ay + pt.az * pt.az);
    if (aMag > peakTotalG) peakTotalG = aMag;

    // Project onto gravity axis (vertical) and ground plane (horizontal)
    float projV = pt.ax * gxHat + pt.ay * gyHat + pt.az * gzHat;
    fAv[i] = projV - gNorm;

    float hx = pt.ax - projV * gxHat;
    float hy = pt.ay - projV * gyHat;
    float hz = pt.az - projV * gzHat;
    fAh[i] = sqrtf(hx * hx + hy * hy + hz * hz);

    float wMag = sqrtf(pt.gx * pt.gx + pt.gy * pt.gy + pt.gz * pt.gz);
    fW[i] = wMag;
    wSum += wMag;
    wSqSum += wMag * wMag;

    if (i > 0) {
      float dax = (pt.ax - prevPt.ax) * 200.0f;
      float day = (pt.ay - prevPt.ay) * 200.0f;
      float daz = (pt.az - prevPt.az) * 200.0f;
      jerkSqSum += (dax * dax + day * day + daz * daz);
    }
    prevPt = pt;
  }

  // Decompose low-pass maneuver (< ~3.5 Hz, 25-sample = 125 ms) vs high-pass texture
  boxcarSmooth(fAv, fAvLp, WINDOW_N, 12);
  boxcarSmooth(fAh, fAhLp, WINDOW_N, 12);
  boxcarSmooth(fW,  fWLp,  WINDOW_N, 12);

  for (uint16_t i = 0; i < WINDOW_N; i++) {
    fV[i] = fAv[i] - fAvLp[i];
  }

  // Dyadic filter bank on vertical high-pass vibration:
  //   High (~35-100 Hz) = v - MA3(v)
  //   Mid  (~12-35 Hz)  = MA3(v) - MA9(v)
  //   Low  (~4-12 Hz)   = MA9(v)
  boxcarSmooth(fV, fMa3, WINDOW_N, 1);
  boxcarSmooth(fV, fMa9, WINDOW_N, 4);

  constexpr int iStart = 12;
  constexpr int iEnd   = WINDOW_N - 12;
  constexpr float invM = 1.0f / (float)(iEnd - iStart);

  float eLow = 0.0f, eMid = 0.0f, eHigh = 0.0f;
  float vSqSum = 0.0f, vPeak = 0.0f;
  float hHpSqSum = 0.0f, wHpSqSum = 0.0f;
  float manPeakG = 0.0f, steerPeakDps = 0.0f;
  uint16_t zcrCount = 0;

  for (int i = iStart; i < iEnd; i++) {
    float vi = fV[i];
    float bH = vi - fMa3[i];
    float bM = fMa3[i] - fMa9[i];
    float bL = fMa9[i];

    eHigh += bH * bH;
    eMid  += bM * bM;
    eLow  += bL * bL;

    vSqSum += vi * vi;
    float absV = fabsf(vi);
    if (absV > vPeak) vPeak = absV;

    if (i > iStart && ((vi >= 0.0f && fV[i - 1] < 0.0f) || (vi < 0.0f && fV[i - 1] >= 0.0f))) {
      zcrCount++;
    }

    float hHp = fAh[i] - fAhLp[i];
    float wHp = fW[i]  - fWLp[i];
    hHpSqSum += hHp * hHp;
    wHpSqSum += wHp * wHp;

    if (fAhLp[i] > manPeakG)     manPeakG = fAhLp[i];
    if (fWLp[i]  > steerPeakDps) steerPeakDps = fWLp[i];
  }

  float vRms   = sqrtf(vSqSum * invM);
  float hHpRms = sqrtf(hHpSqSum * invM);
  float wHpRms = sqrtf(wHpSqSum * invM);
  float wMean  = wSum / (float)WINDOW_N;
  float wVar   = fmaxf(0.0f, (wSqSum / (float)WINDOW_N) - (wMean * wMean));
  float wStd   = sqrtf(wVar);
  float wRms   = sqrtf(wSqSum / (float)WINDOW_N);

  // Fourth standardized moment (excess kurtosis) for scale-invariant impulsiveness
  float kurtSum = 0.0f;
  float invDenom = 1.0f / (vRms + 1e-4f);
  for (int i = iStart; i < iEnd; i++) {
    float z = fV[i] * invDenom;
    float z2 = z * z;
    kurtSum += z2 * z2;
  }
  float kurt = kurtSum * invM - 3.0f;
  if (kurt < -2.0f) kurt = -2.0f;
  if (kurt > 20.0f) kurt = 20.0f;

  float eTot = eLow + eMid + eHigh + 1e-6f;
  float feat[12];
  feat[0]  = eLow / eTot;
  feat[1]  = eMid / eTot;
  feat[2]  = eHigh / eTot;
  feat[3]  = (float)zcrCount * invM;
  feat[4]  = fminf(15.0f, vPeak * invDenom);
  feat[5]  = kurt;
  feat[6]  = fminf(5.0f, hHpRms * invDenom);
  feat[7]  = fminf(5.0f, wHpRms / (100.0f * vRms + 1e-2f));
  feat[8]  = manPeakG;
  feat[9]  = sqrtf(jerkSqSum / (float)(WINDOW_N - 1));
  feat[10] = steerPeakDps;
  feat[11] = wStd;

  // Gate stationary state on vibration + gyro VARIATION (wStd) so factory DC offset
  // never locks out stationary detection; smoothly trim residual gyro bias whenever still.
  bool stillByNoise = (vRms < STATIONARY_VIB_G) && (wStd < STATIONARY_GYRO_STD) && (manPeakG < 0.08f);
  if (stillByNoise) {
    const ImuPoint &lastPt = imuRing[(ringHead + WINDOW_N - 1) % WINDOW_N];
    gyroBiasX += 0.05f * lastPt.gx;
    gyroBiasY += 0.05f * lastPt.gy;
    gyroBiasZ += 0.05f * lastPt.gz;
  }
  bool stationary = stillByNoise && (wRms < 12.0f);

  // Stage 1: TinyML Class Probabilities (model_rf.h)
  float probs[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
  if (!stationary) {
    predictModelProbs(feat, probs);
  }

  uint8_t topClass = 0;
  for (uint8_t k = 1; k < 4; k++) {
    if (probs[k] > probs[topClass]) topClass = k;
  }

  uint8_t domSurf = 0;
  if (probs[1] >= probs[0] && probs[1] >= probs[2]) domSurf = 1;
  else if (probs[2] >= probs[0] && probs[2] >= probs[1]) domSurf = 2;

  // Stage 2: BME280 Thermodynamic Microclimate Grip Modifier
  float climateFactor = 1.0f;
  uint8_t frostRisk = 0;
  if (bmeHasValid) {
    if (cachedTemp <= 2.5f && cachedHum >= 80.0f && cachedDewSpread <= 2.5f) {
      climateFactor = 0.35f; // Frost / black-ice thermodynamic warning
      frostRisk = 2;
    } else if (cachedTemp <= 7.0f && (cachedHum >= 78.0f || cachedDewSpread <= 3.0f)) {
      climateFactor = 0.78f; // Cold damp pavement
      frostRisk = 1;
    }
  }

  float surfProbSum = probs[0] + probs[1] + probs[2] + 1e-5f;
  float baseMu = (probs[0] * BASE_SURFACE_MU[0] +
                  probs[1] * BASE_SURFACE_MU[1] +
                  probs[2] * BASE_SURFACE_MU[2]) / surfProbSum;
  // Dynamic effective-grip degradation from wheel-hop impulsiveness (kurtosis),
  // lateral chatter (horiz/vert ratio), and ML slip/harsh probability (probs[3]).
  float hopLoss  = 0.08f * fminf(1.0f, fmaxf(0.0f, (kurt - 1.5f) / 4.5f));
  float latLoss  = 0.08f * fminf(1.0f, fmaxf(0.0f, (feat[6] - 0.35f) / 0.50f));
  float slipLoss = 0.28f * fmaxf(0.0f, probs[3] - 0.15f);
  float muEst = fminf(0.90f, fmaxf(0.12f, (baseMu - hopLoss - latLoss - slipLoss) * climateFactor));

  // Conditioned within-surface rolling speed proxy (0..1)
  float speedProxy = 0.0f;
  uint8_t speedTier = 0;
  if (!stationary) {
    float fastRef = SURFACE_FAST_VIB_G[domSurf];
    speedProxy = fminf(1.0f, fmaxf(0.05f, (vRms - STATIONARY_VIB_G) / (fastRef - STATIONARY_VIB_G + 1e-4f)));
    speedTier = (speedProxy >= 0.55f) ? 2 : 1;
  }

  // Stage 3: Combined 3-Pillar Driver Risk Score (0.0 .. 1.0)
  // Combines: (1) Maneuver friction demand + yaw instability, (2) Conditioned speed
  // exposure on degraded surfaces, and (3) Available surface/climate grip ceiling.
  uint8_t impactFlag = (peakTotalG >= IMPACT_THRESHOLD_G) ? 1 : 0;
  float driverRisk = 0.0f;
  if (!stationary) {
    // 1. Safe-riding deadzones calibrated to real RC car normal cruise (0.18-0.22g, 35-47 dps)
    //    so normal driving stays calmly green (0-18%).
    float excessG     = fmaxf(0.0f, manPeakG - 0.22f);
    float excessSteer = fmaxf(0.0f, steerPeakDps - 48.0f);

    // 2. Nonlinear (convex) demand + tight-turn coupling + trained TinyML Harsh probability:
    //    spikes sharply on hard braking, sharp swerves, or tight high-g turns.
    float brakeTurnG  = 1.25f * excessG + 0.85f * excessG * excessG;
    float tightTurn   = 0.0030f * excessSteer + 0.0045f * excessG * excessSteer;
    float mlHarsh     = MODEL_IS_TRAINED ? (0.55f * fmaxf(0.0f, probs[3] - 0.35f))
                                         : (0.12f * fmaxf(0.0f, probs[3] - 0.45f));
    float maneuverDemand = brakeTurnG + tightTurn + mlHarsh;

    // 3. Speed exposure on degraded/slippery surfaces (negligible on dry smooth)
    float speedExposure = 0.30f * speedProxy * fmaxf(0.0f, 0.92f - muEst);

    driverRisk = (maneuverDemand + speedExposure) / (muEst + 0.08f);
    if (impactFlag) driverRisk = 1.0f;
    driverRisk = fminf(1.0f, fmaxf(0.0f, driverRisk));
  }

  uint8_t alertFlag = (driverRisk >= RISK_CRITICAL_THRESH ||
                       (!stationary && impactFlag == 1) ||
                       (!stationary && frostRisk == 2)) ? 1 : 0;

  out.ts_ms         = millis();
  out.trip_id       = tripActive ? nextTripId : 0;
  out.stationary    = stationary;
  out.surface_idx   = domSurf;
  out.top_class_idx = topClass;
  out.speed_tier    = speedTier;
  out.speed_proxy   = speedProxy;
  out.mu_est        = muEst;
  out.maneuver_g    = manPeakG;
  out.vib_rms_g     = vRms;
  out.gyro_peak_dps = steerPeakDps;
  out.harsh_prob    = probs[3];
  out.driver_risk   = driverRisk;
  out.temp_c        = cachedTemp;
  out.hum_pct       = cachedHum;
  out.dew_spread_c  = cachedDewSpread;
  out.frost_risk    = frostRisk;
  out.impact        = impactFlag;
  out.impact_g      = peakTotalG;
  out.alert         = alertFlag;
  out.infer_us      = micros() - t0Us;
}

// ---------------- JSON SERIALIZATION ----------------
size_t formatTelemetryJson(const InferenceSnapshot &s, char *out, size_t outSize) {
  const char *surfStr = s.stationary ? "STATIONARY" : CLASS_NAMES[s.surface_idx];
  const char *clsStr  = s.stationary ? "STATIONARY" : CLASS_NAMES[s.top_class_idx];
  int n = snprintf(
    out, outSize,
    "{\"ts\":%lu,\"mode\":\"%s\",\"trip\":%lu,\"stationary\":%s,"
    "\"surface\":\"%s\",\"topClass\":\"%s\",\"speedTier\":\"%s\",\"speedProxy\":%.2f,"
    "\"risk\":%.2f,\"mu\":%.2f,\"maneuverG\":%.2f,\"vib\":%.3f,\"gyro\":%.1f,"
    "\"harshProb\":%.2f,\"temp\":%.1f,\"hum\":%.1f,\"dewSpread\":%.1f,\"frost\":%u,"
    "\"impact\":%u,\"impactG\":%.2f,\"alert\":%u,\"us\":%lu,\"rec\":%u,\"label\":%u}",
    (unsigned long)s.ts_ms,
    (currentMode == MODE_FLEET) ? "FLEET" : "TRAIN",
    (unsigned long)s.trip_id,
    s.stationary ? "true" : "false",
    surfStr,
    clsStr,
    SPEED_TIER_NAMES[s.speed_tier],
    s.speed_proxy,
    s.driver_risk,
    s.mu_est,
    s.maneuver_g,
    s.vib_rms_g,
    s.gyro_peak_dps,
    s.harsh_prob,
    s.temp_c,
    s.hum_pct,
    s.dew_spread_c,
    s.frost_risk,
    s.impact,
    s.impact_g,
    s.alert,
    (unsigned long)s.infer_us,
    isRecordingCsv ? 1 : 0,
    currentLabel
  );
  return (n > 0 && (size_t)n < outSize) ? (size_t)n : 0;
}

// ---------------- MICROSD & USB TRANSFER TASK (CORE 0) ----------------
uint32_t findHighestTripId() {
  if (!sdOk || !SD.exists(FLEET_TRIPS_PATH)) return 1;
  File f = SD.open(FLEET_TRIPS_PATH, FILE_READ);
  if (!f) return 1;
  uint32_t lines = 0;
  uint8_t buf[256];
  while (f.available()) {
    size_t n = f.read(buf, sizeof(buf));
    for (size_t i = 0; i < n; i++) {
      if (buf[i] == '\n') lines++;
    }
  }
  f.close();
  return lines + 1;
}

void streamFileOverUsb(const char *path) {
  if (!sdOk || !SD.exists(path)) {
    Serial.printf("===ERROR file_not_found %s===\n", path);
    return;
  }
  File f = SD.open(path, FILE_READ);
  if (!f) {
    Serial.printf("===ERROR open_failed %s===\n", path);
    return;
  }
  Serial.printf("===BEGIN_FILE %s %lu===\n", path, (unsigned long)f.size());
  uint8_t buf[512];
  while (f.available()) {
    size_t n = f.read(buf, sizeof(buf));
    if (n > 0) Serial.write(buf, n);
  }
  f.close();
  Serial.println("\n===END_FILE===");
}

void sdWorkerTask(void *param) {
  static char csvChunk[2048];
  static char jsonBuf[448];
  File rideFile;
  uint32_t blocksWritten = 0;
  SdCmd cmd;

  for (;;) {
    if (xQueueReceive(sdQueue, &cmd, portMAX_DELAY) != pdTRUE) continue;

    switch (cmd.type) {
      case CMD_OPEN_RIDE_CSV: {
        if (!sdOk) break;
        char path[24];
        for (int i = 1; i <= 999; i++) {
          snprintf(path, sizeof(path), "/ride_%03d.csv", i);
          if (!SD.exists(path)) break;
        }
        rideFile = SD.open(path, FILE_WRITE);
        if (rideFile) {
          rideFile.println("timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,temp_c,hum_pct,press_hpa,dew_spread_c,label");
          rideFile.flush();
          blocksWritten = 0;
          Serial.printf("[SD] Recording 200Hz ML clip -> %s (label=%u %s)\n",
                        path, currentLabel, CLASS_NAMES[currentLabel]);
        } else {
          Serial.println("[SD] ERROR: Could not create CSV file!");
          isRecordingCsv = false;
        }
        break;
      }

      case CMD_WRITE_RAW_CSV: {
        if (rideFile) {
          RawSample *buf = rawBuffers[cmd.bufIdx];
          size_t pos = 0;
          for (uint16_t i = 0; i < cmd.count; i++) {
            const RawSample &s = buf[i];
            int n = snprintf(
              csvChunk + pos, sizeof(csvChunk) - pos,
              "%lu,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.2f,%u\n",
              (unsigned long)s.ts_ms,
              s.ax, s.ay, s.az,
              s.gx, s.gy, s.gz,
              s.temp_c, s.hum_pct, s.press_hpa, s.dew_spread_c,
              s.label
            );
            if (n > 0) pos += (size_t)n;
            if (pos > sizeof(csvChunk) - 128) {
              rideFile.write((const uint8_t *)csvChunk, pos);
              pos = 0;
            }
          }
          if (pos > 0) rideFile.write((const uint8_t *)csvChunk, pos);
          blocksWritten++;
          if (blocksWritten % 5 == 0) rideFile.flush();
        }
        rawBufBusy[cmd.bufIdx] = false;
        break;
      }

      case CMD_CLOSE_RIDE_CSV: {
        if (rideFile) {
          rideFile.flush();
          rideFile.close();
          Serial.printf("[SD] Saved ML clip (%lu blocks, %lu dropped)\n",
                        (unsigned long)blocksWritten, (unsigned long)droppedBlocks);
        }
        break;
      }

      case CMD_APPEND_TRIP_SAMPLE: {
        if (!sdOk) break;
        File tf = SD.open(TRIP_SAMPLES_PATH, FILE_APPEND);
        if (tf) {
          size_t len = formatTelemetryJson(cmd.snap, jsonBuf, sizeof(jsonBuf));
          if (len > 0) {
            tf.write((const uint8_t *)jsonBuf, len);
            tf.write('\n');
          }
          tf.close();
        }
        break;
      }

      case CMD_WRITE_TRIP_SUMMARY: {
        if (!sdOk) break;
        const TripSummary &t = cmd.summary;
        int n = snprintf(
          jsonBuf, sizeof(jsonBuf),
          "{\"type\":\"trip_summary\",\"trip\":%lu,\"endReason\":\"%s\","
          "\"durationSec\":%lu,\"movingSec\":%lu,\"avgRisk\":%.3f,\"peakRisk\":%.3f,"
          "\"highRiskSec\":%lu,\"criticalSec\":%lu,\"harshSec\":%lu,\"roughSec\":%lu,"
          "\"impacts\":%u,\"minMu\":%.2f,\"riskScore100\":%u,\"nextUnlockMultiplier\":%.2f}\n",
          (unsigned long)t.trip_id,
          t.end_reason,
          (unsigned long)t.duration_sec,
          (unsigned long)t.moving_sec,
          t.avg_risk,
          t.peak_risk,
          (unsigned long)t.high_risk_sec,
          (unsigned long)t.critical_sec,
          (unsigned long)t.harsh_sec,
          (unsigned long)t.rough_sec,
          t.impact_count,
          t.min_mu,
          t.risk_score_100,
          t.pricing_mult
        );
        File sf = SD.open(FLEET_TRIPS_PATH, FILE_APPEND);
        if (sf && n > 0) {
          sf.write((const uint8_t *)jsonBuf, (size_t)n);
          sf.flush();
          sf.close();
        }
        if (!usbTransferBusy) {
          Serial.printf("[FLEET] Trip #%lu closed (%s): riskScore=%u/100, nextUnlockMult=%.2fx\n",
                        (unsigned long)t.trip_id, t.end_reason, t.risk_score_100, t.pricing_mult);
        }
        break;
      }

      case CMD_USB_LIST_FILES: {
        Serial.println("===BEGIN_LIST===");
        if (sdOk) {
          File root = SD.open("/");
          if (root) {
            File entry = root.openNextFile();
            while (entry) {
              if (!entry.isDirectory()) {
                String name = entry.name();
                if (!name.startsWith("/")) name = "/" + name;
                Serial.printf("{\"name\":\"%s\",\"bytes\":%lu}\n",
                              name.c_str(), (unsigned long)entry.size());
              }
              entry.close();
              entry = root.openNextFile();
            }
            root.close();
          }
        }
        Serial.println("===END_LIST===");
        usbTransferBusy = false;
        break;
      }

      case CMD_USB_GET_FILE: {
        streamFileOverUsb(cmd.filename);
        usbTransferBusy = false;
        break;
      }

      case CMD_USB_SYNC_TRIPS: {
        // Stream compact trip summaries only (<2 KB -> ~0.2 s over 115200 USB).
        // Raw 1 Hz /trip_samples.jsonl remains downloadable via `GET /trip_samples.jsonl`.
        Serial.println("===BEGIN_FLEET_SYNC===");
        if (sdOk && SD.exists(FLEET_TRIPS_PATH)) {
          streamFileOverUsb(FLEET_TRIPS_PATH);
        }
        Serial.println("===END_FLEET_SYNC===");
        usbTransferBusy = false;
        break;
      }

      case CMD_USB_CLEAR_TRIPS: {
        if (sdOk) {
          if (SD.exists(FLEET_TRIPS_PATH))  SD.remove(FLEET_TRIPS_PATH);
          if (SD.exists(TRIP_SAMPLES_PATH)) SD.remove(TRIP_SAMPLES_PATH);
        }
        nextTripId = 1;
        Serial.println("{\"clearedTrips\":true}");
        usbTransferBusy = false;
        break;
      }

      case CMD_USB_CLEAR_RIDES: {
        uint16_t deleted = 0;
        if (sdOk) {
          for (int i = 1; i <= 999; i++) {
            char p[24];
            snprintf(p, sizeof(p), "/ride_%03d.csv", i);
            if (SD.exists(p)) {
              SD.remove(p);
              deleted++;
            }
          }
        }
        Serial.printf("{\"clearedRides\":%u}\n", deleted);
        usbTransferBusy = false;
        break;
      }
    }
  }
}

// ---------------- TRAIN RECORDING & FLEET AUTO-TRIP HELPERS ----------------
void armTrainRecording() {
  if (!sdOk || isRecordingCsv || isArmingCsv) return;
  isArmingCsv = true;
  armStartMs  = millis();
  startBuzzerTone(1200, 60);
  Serial.printf("[TRAIN] Arming clip for label %u (%s) — hands off in 1.5s...\n",
                currentLabel, CLASS_NAMES[currentLabel]);
}

void beginTrainRecordingNow(uint16_t &sampleIdx) {
  isArmingCsv    = false;
  droppedBlocks  = 0;
  sampleIdx      = 0;
  SdCmd cmd      = {};
  cmd.type       = CMD_OPEN_RIDE_CSV;
  xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  isRecordingCsv = true;
  startBuzzerTone(1800, 90);
}

void stopTrainRecording(uint8_t &activeBuf, uint16_t &sampleIdx) {
  if (isArmingCsv) {
    isArmingCsv = false;
    queueStatusBlinks(1, 700);
    return;
  }
  if (!isRecordingCsv) return;
  isRecordingCsv = false;
  if (sampleIdx > 0) {
    rawBufBusy[activeBuf] = true;
    SdCmd wCmd  = {};
    wCmd.type   = CMD_WRITE_RAW_CSV;
    wCmd.bufIdx = activeBuf;
    wCmd.count  = sampleIdx;
    xQueueSend(sdQueue, &wCmd, portMAX_DELAY);
    activeBuf ^= 1;
    sampleIdx = 0;
  }
  SdCmd cCmd = {};
  cCmd.type  = CMD_CLOSE_RIDE_CSV;
  xQueueSend(sdQueue, &cCmd, portMAX_DELAY);
  queueStatusBlinks(1, 850, 90);
}

void startFleetTrip(uint32_t nowMs) {
  tripActive          = true;
  tripStartMs         = nowMs;
  stationarySinceMs   = 0;
  tripTotalSec        = 0;
  tripMovingSec       = 0;
  tripMovingRiskSum   = 0.0f;
  tripPeakRisk        = 0.0f;
  tripHighRiskSec     = 0;
  tripCriticalSec     = 0;
  tripHarshSec        = 0;
  tripRoughSec        = 0;
  tripImpactCount     = 0;
  tripMinMu           = 1.0f;
  queueStatusBlinks(2, 1550, 70);
  if (!usbTransferBusy) {
    Serial.printf("[FLEET] Bike undocked -> Trip #%lu started\n", (unsigned long)nextTripId);
  }
}

void closeFleetTrip(const char *reason) {
  if (!tripActive) return;
  tripActive = false;
  movingStreak = 0;

  float avgMovingRisk = (tripMovingSec > 0)
                        ? (tripMovingRiskSum / (float)tripMovingSec)
                        : 0.0f;
  float critRatio  = (tripMovingSec > 0) ? ((float)tripCriticalSec / (float)tripMovingSec) : 0.0f;
  float harshRatio = (tripMovingSec > 0) ? ((float)tripHarshSec / (float)tripMovingSec) : 0.0f;

  // Composite 0..100 risk score for NEXT-UNLOCK adaptive pricing:
  //   score <= 22 : Safe rider discount (down to 0.85x on next bike unlock)
  //   score 23..42: Standard base unlock fee (1.00x)
  //   score > 42  : Elevated wear/crash risk surcharge (up to 1.50x on next unlock)
  float rawScore = 100.0f * (0.55f * avgMovingRisk + 0.25f * critRatio + 0.20f * harshRatio)
                 + 8.0f * (float)tripImpactCount;
  uint8_t score100 = (uint8_t)fminf(100.0f, fmaxf(0.0f, rawScore + 0.5f));
  float priceMult = 1.00f;
  if (score100 <= 22) {
    priceMult = 0.85f + 0.15f * ((float)score100 / 22.0f);
  } else if (score100 > 42) {
    priceMult = fminf(1.50f, 1.00f + 0.50f * ((float)(score100 - 42) / 58.0f));
  }

  uint32_t adjDurationSec = tripTotalSec;
  if (strcmp(reason, "LONG_STOP_TIMEOUT") == 0) {
    uint32_t idleSec = AUTO_STOP_IDLE_MS / 1000;
    if (adjDurationSec > idleSec) adjDurationSec -= idleSec;
    if (adjDurationSec < tripMovingSec) adjDurationSec = tripMovingSec;
  }

  SdCmd cmd = {};
  cmd.type = CMD_WRITE_TRIP_SUMMARY;
  cmd.summary.trip_id        = nextTripId++;
  strncpy(cmd.summary.end_reason, reason, sizeof(cmd.summary.end_reason) - 1);
  cmd.summary.duration_sec   = adjDurationSec;
  cmd.summary.moving_sec     = tripMovingSec;
  cmd.summary.avg_risk       = avgMovingRisk;
  cmd.summary.peak_risk      = tripPeakRisk;
  cmd.summary.high_risk_sec  = tripHighRiskSec;
  cmd.summary.critical_sec   = tripCriticalSec;
  cmd.summary.harsh_sec      = tripHarshSec;
  cmd.summary.rough_sec      = tripRoughSec;
  cmd.summary.impact_count   = tripImpactCount;
  cmd.summary.min_mu         = (tripMinMu <= 0.95f) ? tripMinMu : 0.85f;
  cmd.summary.risk_score_100 = score100;
  cmd.summary.pricing_mult   = priceMult;
  xQueueSend(sdQueue, &cmd, portMAX_DELAY);

  queueStatusBlinks(1, 950, 100);
}

void switchOperatingMode(OperatingMode target, uint8_t &activeBuf, uint16_t &sampleIdx) {
  if (currentMode == target) return;
  if (isRecordingCsv || isArmingCsv) stopTrainRecording(activeBuf, sampleIdx);
  if (tripActive) closeFleetTrip("MODE_SWITCH");
  currentMode = target;
  queueStatusBlinks((currentMode == MODE_FLEET) ? 3 : 2, (currentMode == MODE_FLEET) ? 2000 : 1200, 90);
  Serial.printf("[MODE] Switched to %s\n", (currentMode == MODE_FLEET) ? "FLEET (Auto Rental Trip)" : "TRAIN (200Hz Labeled CSV)");
}

// ---------------- PHYSICAL BUTTON HANDLER ----------------
void pollButton(uint32_t nowMs, uint8_t &activeBuf, uint16_t &sampleIdx) {
  static bool     lastRaw       = HIGH;
  static bool     stable        = HIGH;
  static uint32_t debounceMs    = 0;
  static uint32_t pressStartMs  = 0;
  static bool     modeSwitched  = false;
  static bool     labelAdvanced = false;

  bool raw = digitalRead(PIN_BUTTON);
  if (raw != lastRaw) {
    debounceMs = nowMs;
    lastRaw = raw;
  }

  if ((nowMs - debounceMs) < BTN_DEBOUNCE_MS) return;

  if (raw != stable) {
    stable = raw;
    if (stable == LOW) {
      pressStartMs  = nowMs;
      modeSwitched  = false;
      labelAdvanced = false;
    } else {
      // Button released: handle short press or 0.8s label hold
      uint32_t heldMs = nowMs - pressStartMs;
      if (!modeSwitched) {
        if (currentMode == MODE_TRAIN) {
          if (heldMs >= BTN_LABEL_HOLD_MS && !isRecordingCsv && !isArmingCsv) {
            currentLabel = (currentLabel + 1) % 4;
            queueStatusBlinks(currentLabel + 1, 1750, 65);
            Serial.printf("[LABEL] Class -> %u (%s)\n", currentLabel, CLASS_NAMES[currentLabel]);
          } else if (heldMs < BTN_LABEL_HOLD_MS) {
            if (isRecordingCsv || isArmingCsv) stopTrainRecording(activeBuf, sampleIdx);
            else                               armTrainRecording();
          }
        } else {
          // MODE_FLEET short press: simulates station dock lock switch!
          if (heldMs < BTN_LABEL_HOLD_MS) {
            if (tripActive) closeFleetTrip("STATION_DOCKED");
            else            startFleetTrip(nowMs);
          }
        }
      }
    }
  } else if (stable == LOW && !modeSwitched) {
    uint32_t heldMs = nowMs - pressStartMs;
    // Give brief audio tick at 0.8s so user knows label hold threshold passed
    if (currentMode == MODE_TRAIN && !labelAdvanced && heldMs >= BTN_LABEL_HOLD_MS && !isRecordingCsv) {
      labelAdvanced = true;
      startBuzzerTone(1500, 35);
    }
    // Held >= 2.5s: toggle between TRAIN and FLEET modes
    if (heldMs >= BTN_MODE_HOLD_MS) {
      modeSwitched = true;
      switchOperatingMode((currentMode == MODE_TRAIN) ? MODE_FLEET : MODE_TRAIN, activeBuf, sampleIdx);
    }
  }
}

// ---------------- USB SERIAL COMMAND INTERFACE ----------------
void handleUsbCommandLine(String line, uint8_t &activeBuf, uint16_t &sampleIdx) {
  line.trim();
  if (line.length() == 0) return;

  String upper = line;
  upper.toUpperCase();

  if (upper == "HELP" || upper == "H" || upper == "?") {
    Serial.println("Commands: STATUS | LIST | GET /ride_001.csv | SYNC | CLEAR_TRIPS | CLEAR_RIDES | MODE [TRAIN|FLEET] | LIVE [ON|OFF] | CALIB_MU | LABEL 0..3 | REC");
  } else if (upper == "STATUS") {
    Serial.printf("{\"mode\":\"%s\",\"modelTrained\":%d,\"mpuOk\":%s,\"bmeOk\":%s,\"sdOk\":%s,"
                  "\"recCsv\":%s,\"tripActive\":%s,\"nextTripId\":%lu,\"label\":%u,\"labelName\":\"%s\",\"liveUsb\":%s}\n",
                  (currentMode == MODE_FLEET) ? "FLEET" : "TRAIN",
                  MODEL_IS_TRAINED,
                  mpuOk ? "true" : "false",
                  bmeOk ? "true" : "false",
                  sdOk  ? "true" : "false",
                  isRecordingCsv ? "true" : "false",
                  tripActive ? "true" : "false",
                  (unsigned long)nextTripId,
                  currentLabel,
                  CLASS_NAMES[currentLabel],
                  liveUsbStream ? "true" : "false");
  } else if (upper == "LIST" || upper == "L") {
    usbTransferBusy = true;
    SdCmd cmd = {};
    cmd.type = CMD_USB_LIST_FILES;
    xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  } else if (upper.startsWith("GET ")) {
    String fname = line.substring(4);
    fname.trim();
    if (!fname.startsWith("/")) fname = "/" + fname;
    usbTransferBusy = true;
    SdCmd cmd = {};
    cmd.type = CMD_USB_GET_FILE;
    strncpy(cmd.filename, fname.c_str(), sizeof(cmd.filename) - 1);
    xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  } else if (upper == "SYNC") {
    if (tripActive) closeFleetTrip("USB_DOCK_SYNC");
    usbTransferBusy = true;
    SdCmd cmd = {};
    cmd.type = CMD_USB_SYNC_TRIPS;
    xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  } else if (upper == "CLEAR_TRIPS") {
    usbTransferBusy = true;
    SdCmd cmd = {};
    cmd.type = CMD_USB_CLEAR_TRIPS;
    xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  } else if (upper == "CLEAR_RIDES") {
    usbTransferBusy = true;
    SdCmd cmd = {};
    cmd.type = CMD_USB_CLEAR_RIDES;
    xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  } else if (upper == "MODE") {
    switchOperatingMode((currentMode == MODE_TRAIN) ? MODE_FLEET : MODE_TRAIN, activeBuf, sampleIdx);
  } else if (upper == "MODE TRAIN") {
    switchOperatingMode(MODE_TRAIN, activeBuf, sampleIdx);
  } else if (upper == "MODE FLEET") {
    switchOperatingMode(MODE_FLEET, activeBuf, sampleIdx);
  } else if (upper == "CALIB_MU") {
    float ax = 0.0f, ay = 0.0f, az = 1.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (mpuOk && readMPU6Axis(ax, ay, az, gx, gy, gz)) {
      float horiz = sqrtf(ax * ax + ay * ay);
      float vert  = fabsf(az) + 1e-4f;
      float muVal = horiz / vert;
      float tiltDeg = atan2f(horiz, vert) * (180.0f / 3.14159265f);
      Serial.printf("{\"calibTiltDeg\":%.2f,\"calibMu\":%.3f}\n", tiltDeg, muVal);
    }
  } else if (upper == "LIVE ON") {
    liveUsbStream = true;
    Serial.println("{\"liveUsb\":true}");
  } else if (upper == "LIVE OFF") {
    liveUsbStream = false;
    Serial.println("{\"liveUsb\":false}");
  } else if (upper == "LIVE" || upper == "V") {
    liveUsbStream = !liveUsbStream;
    Serial.printf("{\"liveUsb\":%s}\n", liveUsbStream ? "true" : "false");
  } else if (upper == "REC" || upper == "S") {
    if (currentMode == MODE_TRAIN) {
      if (isRecordingCsv || isArmingCsv) stopTrainRecording(activeBuf, sampleIdx);
      else                               armTrainRecording();
    } else {
      if (tripActive) closeFleetTrip("STATION_DOCKED");
      else            startFleetTrip(millis());
    }
  } else if (upper.startsWith("LABEL ") || (upper.length() == 1 && upper[0] >= '0' && upper[0] <= '3')) {
    int lbl = (upper.length() == 1) ? (upper[0] - '0') : line.substring(6).toInt();
    if (lbl >= 0 && lbl <= 3) {
      currentLabel = (uint8_t)lbl;
      queueStatusBlinks(currentLabel + 1, 1750, 65);
      Serial.printf("[LABEL] Class -> %u (%s)\n", currentLabel, CLASS_NAMES[currentLabel]);
    }
  }
}

// ---------------- SETUP ----------------
void setup() {
  Serial.begin(115200);
  delay(350);
  Serial.println("\n=== Petcupilot ESP32 — Edge-AI Driver Risk & Rental Logger ===");

  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_LED, LOW);
  stopBuzzer();

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000); // 100 kHz Standard Mode for breadboard jumper stability
  Wire.setTimeOut(50);   // 50 ms I2C timeout so a loose jumper wire never hangs boot/loop

  // 1. Initialize MPU-9250 / MPU-6500 & zero out factory gyro bias
  mpuOk = probeAndInitMPU();
  if (mpuOk) {
    calibrateGyroOnBoot();
  } else {
    Serial.println("[FAIL] MPU IMU not found at 0x68/0x69! Check SDA(21)/SCL(22) & 3.3V.");
  }

  // 2. Initialize BME280 (try 0x77 then 0x76)
  if (bme.begin(0x77, &Wire)) {
    bmeOk = true;
    Serial.println("[OK]   BME280 initialized (0x77)");
  } else if (bme.begin(0x76, &Wire)) {
    bmeOk = true;
    Serial.println("[OK]   BME280 initialized (0x76)");
  } else {
    Serial.println("[WARN] BME280 not found (using dry-climate defaults).");
  }
  Wire.setClock(100000); // 100 kHz Standard Mode for breadboard jumper reliability
  pollBme280();

  // 3. Initialize MicroSD & launch Core 0 SD/USB worker
  sdOk = SD.begin(PIN_SD_CS);
  if (sdOk) {
    uint64_t sizeMB = SD.cardSize() / (1024ULL * 1024ULL);
    Serial.printf("[OK]   MicroSD ready (%llu MB)\n", sizeMB);
    nextTripId = findHighestTripId();
  } else {
    Serial.println("[FAIL] MicroSD mount failed! Check CS(5), SPI pins, 5V VIN & FAT32.");
  }

  sdQueue = xQueueCreate(16, sizeof(SdCmd));
  xTaskCreatePinnedToCore(sdWorkerTask, "SDWorker", 8192, nullptr, 1, nullptr, 0);

  queueStatusBlinks(2, 1600, 60);
  Serial.printf("[READY] Mode=%s | Type HELP over USB when docked to laptop.\n",
                (currentMode == MODE_FLEET) ? "FLEET" : "TRAIN");
}

// ---------------- CORE 1: EXACT 200 HZ REAL-TIME LOOP ----------------
void loop() {
  static uint8_t  activeBuf       = 0;
  static uint16_t sampleIdx       = 0;
  static uint32_t sampleCount     = 0;
  static uint16_t hopCounter      = 0;
  static uint8_t  fleetSecDivider = 0;
  static uint32_t nextSampleUs    = micros() + SAMPLE_PERIOD_US;
  static String   serialCmdBuf;
  static char     liveJsonBuf[448];

  uint32_t nowMs = millis();

  // 1. Poll button & arming timer
  pollButton(nowMs, activeBuf, sampleIdx);
  if (isArmingCsv && (nowMs - armStartMs >= TRAIN_ARM_DELAY_MS)) {
    beginTrainRecordingNow(sampleIdx);
  }

  // 2. Poll USB Serial line commands (only active when connected to laptop)
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialCmdBuf.length() > 0) {
        handleUsbCommandLine(serialCmdBuf, activeBuf, sampleIdx);
        serialCmdBuf = "";
      }
    } else if (serialCmdBuf.length() < 64) {
      serialCmdBuf += c;
    }
  }

  updateAlertsAndFeedback(nowMs);

  // 3. Exact 200 Hz (5000 us) sampling gate
  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) < 0) return;
  if ((int32_t)(nowUs - nextSampleUs) > 20000) {
    nextSampleUs = nowUs + SAMPLE_PERIOD_US;
  } else {
    nextSampleUs += SAMPLE_PERIOD_US;
  }

  // 4. Read 6-axis IMU with I2C glitch recovery & update slow-EMA gravity vector
  static uint8_t mpuFailStreak = 0;
  float ax = 0.0f, ay = 0.0f, az = 1.0f;
  float gx = 0.0f, gy = 0.0f, gz = 0.0f;
  if (mpuOk) {
    if (readMPU6Axis(ax, ay, az, gx, gy, gz)) {
      mpuFailStreak = 0;
      float mag = sqrtf(ax * ax + ay * ay + az * az);
      if (!imuTrackInit) {
        gEmaX = ax; gEmaY = ay; gEmaZ = az;
        imuTrackInit = true;
      } else if (fabsf(mag - 1.0f) < 0.25f) {
        // Only update mounting-gravity reference when not in a heavy shock/brake
        gEmaX = 0.995f * gEmaX + 0.005f * ax;
        gEmaY = 0.995f * gEmaY + 0.005f * ay;
        gEmaZ = 0.995f * gEmaZ + 0.005f * az;
      }
    } else {
      mpuFailStreak++;
      if (mpuFailStreak >= 10) {
        mpuFailStreak = 0;
        Wire.end();
        delay(2);
        Wire.begin(PIN_SDA, PIN_SCL);
        Wire.setClock(100000);
        mpuOk = probeAndInitMPU();
      }
    }
  }

  // 5. 1 Hz BME280 microclimate update (staggered)
  if (sampleCount % 200 == 10) {
    pollBme280();
  }

  // 6. Push into 1.0s (200-sample) ring buffer
  imuRing[ringHead] = { ax, ay, az, gx, gy, gz };
  ringHead = (ringHead + 1) % WINDOW_N;
  if (ringCount < WINDOW_N) ringCount++;

  // 7. MODE_TRAIN: Buffer 200 Hz raw sample for MicroSD /ride_XXX.csv
  if (currentMode == MODE_TRAIN && isRecordingCsv) {
    RawSample &s   = rawBuffers[activeBuf][sampleIdx];
    s.ts_ms        = nowMs;
    s.ax           = ax;
    s.ay           = ay;
    s.az           = az;
    s.gx           = gx;
    s.gy           = gy;
    s.gz           = gz;
    s.temp_c       = cachedTemp;
    s.hum_pct      = cachedHum;
    s.press_hpa    = cachedPress;
    s.dew_spread_c = cachedDewSpread;
    s.label        = currentLabel;
    sampleIdx++;

    if (sampleIdx >= RAW_BUF_SAMPLES) {
      uint8_t nextBuf = activeBuf ^ 1;
      if (!rawBufBusy[nextBuf]) {
        rawBufBusy[activeBuf] = true;
        SdCmd cmd  = {};
        cmd.type   = CMD_WRITE_RAW_CSV;
        cmd.bufIdx = activeBuf;
        cmd.count  = sampleIdx;
        xQueueSend(sdQueue, &cmd, 0);
        activeBuf = nextBuf;
      } else {
        droppedBlocks++;
      }
      sampleIdx = 0;
    }
  }

  // 8. Every 200 ms (5 Hz) once 1.0 s window is full: run Edge-AI & Fleet Trip FSM
  hopCounter++;
  if (ringCount >= WINDOW_N && hopCounter >= HOP_N) {
    hopCounter = 0;

    runEdgeInference(latestSnap);

    // Trigger real-time LED strobe & buzzer alert on critical risk
    if (latestSnap.alert == 1 && (currentMode == MODE_FLEET || liveUsbStream)) {
      alertHoldUntilMs = nowMs + 1100;
    }

    // MODE_FLEET: Station Undock -> Ride -> Station Dock / Long-Stop FSM
    if (currentMode == MODE_FLEET) {
      if (!tripActive) {
        if (!latestSnap.stationary) {
          movingStreak++;
          if (movingStreak >= UNDOCK_ACTIVE_WINDOWS) {
            startFleetTrip(nowMs);
          }
        } else {
          movingStreak = 0;
        }
      } else {
        // Track continuous stillness for dockless long-stop auto-closure
        if (latestSnap.stationary) {
          if (stationarySinceMs == 0) stationarySinceMs = nowMs;
          else if ((nowMs - stationarySinceMs) >= AUTO_STOP_IDLE_MS) {
            closeFleetTrip("LONG_STOP_TIMEOUT");
          }
        } else {
          stationarySinceMs = 0;
        }

        // Count distinct impact shocks (3 s cooldown)
        if (latestSnap.impact == 1 && (nowMs - lastImpactCountedMs >= 3000)) {
          tripImpactCount++;
          lastImpactCountedMs = nowMs;
        }

        // 1 Hz fleet telemetry logging & per-trip risk accumulation
        fleetSecDivider++;
        if (tripActive && fleetSecDivider >= 5) {
          fleetSecDivider = 0;
          tripTotalSec++;
          if (!latestSnap.stationary) {
            tripMovingSec++;
            tripMovingRiskSum += latestSnap.driver_risk;
            if (latestSnap.driver_risk > tripPeakRisk) tripPeakRisk = latestSnap.driver_risk;
            if (latestSnap.driver_risk >= RISK_CAUTION_THRESH)  tripHighRiskSec++;
            if (latestSnap.driver_risk >= RISK_CRITICAL_THRESH) tripCriticalSec++;
            if (latestSnap.top_class_idx == 3 || latestSnap.harsh_prob >= 0.45f) tripHarshSec++;
            if (latestSnap.surface_idx == 1 || latestSnap.surface_idx == 2)      tripRoughSec++;
            if (latestSnap.mu_est < tripMinMu) tripMinMu = latestSnap.mu_est;
          }

          if (sdOk) {
            SdCmd sCmd = {};
            sCmd.type = CMD_APPEND_TRIP_SAMPLE;
            sCmd.snap = latestSnap;
            xQueueSend(sdQueue, &sCmd, 0);
          }
        }
      }
    }

    // Optional live 5 Hz JSON output ONLY when requested on laptop USB ("LIVE")
    if (liveUsbStream && !usbTransferBusy) {
      size_t len = formatTelemetryJson(latestSnap, liveJsonBuf, sizeof(liveJsonBuf));
      if (len > 0) Serial.println(liveJsonBuf);
    }
  }

  sampleCount++;
}
