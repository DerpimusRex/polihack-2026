#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <Adafruit_BME280.h>

// ---------------- PIN DEFINITIONS ----------------
#define PIN_SDA      21
#define PIN_SCL      22
#define PIN_SD_CS    5
#define PIN_BUTTON   4
#define PIN_LED      2
#define PIN_TRIG     25
#define PIN_ECHO     26

// ---------------- MPU-6500 CONFIG ----------------
#define MPU_ADDR     0x68
// +-8g -> 4096 LSB/g, +-500 dps -> 65.5 LSB/(deg/s)
constexpr float ACCEL_SCALE = 9.80665f / 4096.0f; // outputs m/s^2
constexpr float GYRO_SCALE  = 1.0f / 65.5f;       // outputs deg/s

// ---------------- SAMPLING CONFIG ----------------
constexpr uint32_t SAMPLE_PERIOD_US = 5000; // 200 Hz exact
constexpr uint16_t BUF_SAMPLES      = 200;  // 1.0 second per SD write block

struct Sample {
  uint32_t ts_ms;
  int16_t  ax, ay, az;
  int16_t  gx, gy, gz;
  int16_t  temp_x100;   // deg C * 100
  uint16_t hum_x100;    // %RH * 100
  uint16_t press_x10;   // hPa * 10
  int16_t  brake_mm;    // mm (-1 if no echo / unplugged)
  uint8_t  label;       // 0..3
};

enum WriteCmdType : uint8_t { CMD_OPEN, CMD_WRITE, CMD_CLOSE };

struct WriteCmd {
  WriteCmdType type;
  uint8_t      bufIdx;
  uint16_t     count;
};

// Double buffer (Core 1 fills active buffer, Core 0 writes full buffer to SD)
static Sample buffers[2][BUF_SAMPLES];
static volatile bool bufBusy[2] = {false, false};
static QueueHandle_t sdQueue = nullptr;

// Sensors & State
Adafruit_BME280 bme;
bool bmeOk = false;
bool sdOk  = false;

volatile bool     isRecording   = false;
volatile uint8_t  currentLabel  = 0;
volatile uint32_t droppedBlocks = 0;

// Latest slow sensor values
int16_t  cachedTemp  = 0;
uint16_t cachedHum   = 0;
uint16_t cachedPress = 0;

// Non-blocking Ultrasonic ISR state
volatile uint32_t echoStartUs = 0;
volatile int16_t  lastBrakeMm = -1;

// LED blink state
uint8_t  pendingBlinks = 0;
uint32_t lastLedMs     = 0;
bool     ledBlinkState = false;

// ---------------- ULTRASONIC ISR ----------------
void IRAM_ATTR echoISR() {
  if (digitalRead(PIN_ECHO) == HIGH) {
    echoStartUs = micros();
  } else {
    uint32_t dt = micros() - echoStartUs;
    // Valid range: ~1.7 cm (100 us) to ~100 cm (5800 us)
    if (dt >= 100 && dt <= 6000) {
      lastBrakeMm = (int16_t)((dt * 343UL) / 2000UL);
    } else {
      lastBrakeMm = -1;
    }
  }
}

void triggerUltrasonic() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
}

// ---------------- MPU-6500 LOW-LEVEL ----------------
void mpuWriteReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool initMPU6500() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75); // WHO_AM_I
  if (Wire.endTransmission(false) != 0) return false;
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  if (!Wire.available()) return false;
  uint8_t who = Wire.read();
  Serial.printf("[MPU] WHO_AM_I = 0x%02X (expected 0x70 for MPU-6500)\n", who);

  mpuWriteReg(0x6B, 0x01); // Wake up, auto-select clock
  delay(50);
  mpuWriteReg(0x1A, 0x02); // Gyro DLPF = 92 Hz (anti-aliasing for 200 Hz)
  mpuWriteReg(0x1B, 0x08); // Gyro +-500 dps
  mpuWriteReg(0x1C, 0x10); // Accel +-8g (prevents clipping on cobblestones)
  mpuWriteReg(0x1D, 0x02); // Accel DLPF = 92 Hz
  mpuWriteReg(0x19, 0x04); // Sample Rate = 1000 / (1 + 4) = 200 Hz
  return true;
}

inline void readMPURaw(Sample &s) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true);
  if (Wire.available() == 14) {
    s.ax = (Wire.read() << 8) | Wire.read();
    s.ay = (Wire.read() << 8) | Wire.read();
    s.az = (Wire.read() << 8) | Wire.read();
    Wire.read(); Wire.read(); // skip IMU die temp
    s.gx = (Wire.read() << 8) | Wire.read();
    s.gy = (Wire.read() << 8) | Wire.read();
    s.gz = (Wire.read() << 8) | Wire.read();
  }
}

// ---------------- CORE 0: DEDICATED SD WRITER TASK ----------------
void sdWriterTask(void *param) {
  static char chunk[2048];
  File logFile;
  uint32_t blocksWritten = 0;
  WriteCmd cmd;

  for (;;) {
    if (xQueueReceive(sdQueue, &cmd, portMAX_DELAY) != pdTRUE) continue;

    if (cmd.type == CMD_OPEN) {
      char path[24];
      for (int i = 1; i <= 999; i++) {
        snprintf(path, sizeof(path), "/ride_%03d.csv", i);
        if (!SD.exists(path)) break;
      }
      logFile = SD.open(path, FILE_WRITE);
      if (logFile) {
        logFile.println("timestamp_ms,ax,ay,az,gx,gy,gz,temp_c,hum_pct,press_hpa,brake_mm,label");
        logFile.flush();
        blocksWritten = 0;
        Serial.printf("[SD] Recording started: %s\n", path);
      } else {
        Serial.println("[SD] ERROR: Failed to open file!");
        isRecording = false;
      }
    }
    else if (cmd.type == CMD_WRITE) {
      if (logFile) {
        Sample *buf = buffers[cmd.bufIdx];
        size_t pos = 0;

        for (uint16_t i = 0; i < cmd.count; i++) {
          const Sample &s = buf[i];
          int n = snprintf(
            chunk + pos, sizeof(chunk) - pos,
            "%lu,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%d,%u\n",
            (unsigned long)s.ts_ms,
            s.ax * ACCEL_SCALE, s.ay * ACCEL_SCALE, s.az * ACCEL_SCALE,
            s.gx * GYRO_SCALE,  s.gy * GYRO_SCALE,  s.gz * GYRO_SCALE,
            s.temp_x100 / 100.0f, s.hum_x100 / 100.0f, s.press_x10 / 10.0f,
            s.brake_mm, s.label
          );
          if (n > 0) pos += n;
          if (pos > sizeof(chunk) - 128) {
            logFile.write((const uint8_t *)chunk, pos);
            pos = 0;
          }
        }
        if (pos > 0) logFile.write((const uint8_t *)chunk, pos);

        blocksWritten++;
        if (blocksWritten % 5 == 0) {
          logFile.flush(); // Commit to SD every 5 seconds
        }
      }
      bufBusy[cmd.bufIdx] = false;
    }
    else if (cmd.type == CMD_CLOSE) {
      if (logFile) {
        logFile.flush();
        logFile.close();
        Serial.printf("[SD] Recording saved cleanly (%lu sec, %lu dropped blocks).\n",
                      (unsigned long)blocksWritten, (unsigned long)droppedBlocks);
      }
    }
  }
}

// ---------------- HELPERS: CONTROLS & LED ----------------
void startRecording() {
  if (!sdOk || isRecording) return;
  droppedBlocks = 0;
  WriteCmd cmd = { CMD_OPEN, 0, 0 };
  xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  isRecording = true;
}

void stopRecording(uint8_t activeBuf, uint16_t &sampleIdx) {
  if (!isRecording) return;
  isRecording = false;
  if (sampleIdx > 0) {
    bufBusy[activeBuf] = true;
    WriteCmd wCmd = { CMD_WRITE, activeBuf, sampleIdx };
    xQueueSend(sdQueue, &wCmd, portMAX_DELAY);
    sampleIdx = 0;
  }
  WriteCmd cCmd = { CMD_CLOSE, 0, 0 };
  xQueueSend(sdQueue, &cCmd, portMAX_DELAY);
}

void setLabel(uint8_t lbl) {
  currentLabel = lbl % 4;
  pendingBlinks = (currentLabel + 1) * 2; // ON+OFF edges
  Serial.printf("[LABEL] Surface class -> %u\n", currentLabel);
}

void updateLed() {
  uint32_t now = millis();
  if (pendingBlinks > 0) {
    if (now - lastLedMs >= 120) {
      lastLedMs = now;
      ledBlinkState = !ledBlinkState;
      digitalWrite(PIN_LED, ledBlinkState);
      pendingBlinks--;
    }
  } else {
    digitalWrite(PIN_LED, isRecording ? HIGH : LOW);
  }
}

// ---------------- SETUP ----------------
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== Smart Cockpit 200Hz Bike Logger ===");

  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  digitalWrite(PIN_TRIG, LOW);
  attachInterrupt(digitalPinToInterrupt(PIN_ECHO), echoISR, CHANGE);

  // I2C at 400 kHz Fast Mode
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);

  if (!initMPU6500()) {
    Serial.println("[MPU] ERROR: MPU-6500 not found on 0x68! Check SDA/SCL.");
  }

  bmeOk = bme.begin(0x76) || bme.begin(0x77);
  Serial.println(bmeOk ? "[BME] BME280 initialized." : "[BME] WARNING: BME280 not found (logging 0s).");

  sdOk = SD.begin(PIN_SD_CS, SPI, 20000000); // 20 MHz SPI
  Serial.println(sdOk ? "[SD]  MicroSD ready." : "[SD]  ERROR: SD mount failed! Check 5V & FAT32.");

  sdQueue = xQueueCreate(8, sizeof(WriteCmd));
  xTaskCreatePinnedToCore(sdWriterTask, "SDWriter", 4096, nullptr, 1, nullptr, 0);

  Serial.println("Ready! Short press / '0'-'3' = label | Long press / 's' = start/stop");
}

// ---------------- CORE 1: EXACT 200 HZ SAMPLING LOOP ----------------
void loop() {
  static uint8_t  activeBuf    = 0;
  static uint16_t sampleIdx    = 0;
  static uint32_t sampleCount  = 0;
  static uint32_t nextSampleUs = micros() + SAMPLE_PERIOD_US;

  // Button state machine
  static bool     btnPressed  = false;
  static bool     longHandled = false;
  static uint32_t btnDownMs   = 0;

  // 1. Handle Push-Button
  bool rawDown = (digitalRead(PIN_BUTTON) == LOW);
  if (rawDown && !btnPressed) {
    btnPressed  = true;
    longHandled = false;
    btnDownMs   = millis();
  } else if (rawDown && btnPressed && !longHandled && (millis() - btnDownMs >= 1200)) {
    longHandled = true;
    if (isRecording) stopRecording(activeBuf, sampleIdx);
    else             startRecording();
  } else if (!rawDown && btnPressed) {
    if (!longHandled && (millis() - btnDownMs >= 40)) {
      setLabel(currentLabel + 1);
    }
    btnPressed = false;
  }

  // 2. Handle Serial Commands (for desk testing)
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 's' || c == 'S') {
      if (isRecording) stopRecording(activeBuf, sampleIdx);
      else             startRecording();
    } else if (c >= '0' && c <= '3') {
      setLabel(c - '0');
    }
  }

  updateLed();

  // 3. Exact 200 Hz Sampling Gate
  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) < 0) return;

  // Prevent burst catch-up if delayed > 20 ms
  if ((int32_t)(nowUs - nextSampleUs) > 20000) {
    nextSampleUs = nowUs + SAMPLE_PERIOD_US;
  } else {
    nextSampleUs += SAMPLE_PERIOD_US;
  }

  // Poll slow sensors on Core 1 so I2C stays single-threaded
  if (bmeOk && (sampleCount % 200 == 0)) { // 1 Hz
    cachedTemp  = (int16_t)(bme.readTemperature() * 100.0f);
    cachedHum   = (uint16_t)(bme.readHumidity() * 100.0f);
    cachedPress = (uint16_t)((bme.readPressure() / 100.0f) * 10.0f);
  }
  if (sampleCount % 10 == 0) { // 20 Hz ultrasonic ping
    triggerUltrasonic();
  }
  sampleCount++;

  if (!isRecording) return;

  // Fill active RAM buffer
  Sample &s = buffers[activeBuf][sampleIdx];
  s.ts_ms     = millis();
  readMPURaw(s);
  s.temp_x100 = cachedTemp;
  s.hum_x100  = cachedHum;
  s.press_x10 = cachedPress;
  s.brake_mm  = lastBrakeMm;
  s.label     = currentLabel;
  sampleIdx++;

  // Hand full 1-second buffer to Core 0 and swap
  if (sampleIdx >= BUF_SAMPLES) {
    uint8_t nextBuf = activeBuf ^ 1;
    if (!bufBusy[nextBuf]) {
      bufBusy[activeBuf] = true;
      WriteCmd cmd = { CMD_WRITE, activeBuf, sampleIdx };
      xQueueSend(sdQueue, &cmd, 0);
      activeBuf = nextBuf;
    } else {
      droppedBlocks++; // SD card stalled > 1s
    }
    sampleIdx = 0;
  }
}