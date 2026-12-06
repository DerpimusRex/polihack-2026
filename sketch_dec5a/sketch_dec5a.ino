#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <FaBo9Axis_MPU9250.h>
#include <Adafruit_BME280.h>

// ---------------- PIN DEFINITIONS ----------------
#define PIN_SDA   21
#define PIN_SCL   22
#define PIN_SD_CS 5
#define PIN_TRIG  25
#define PIN_ECHO  26

// ---------------- TIMING & BUFFER CONFIG ----------------
constexpr uint32_t SAMPLE_PERIOD_US = 5000; // 200 Hz exact IMU loop
constexpr uint16_t BUF_SAMPLES      = 200;  // 1.0 s per SD write block
constexpr uint8_t  DIST_MEDIAN_N    = 5;    // Median-of-5 HC-SR04 filter
constexpr uint32_t ECHO_STALE_US    = 300000; // 300 ms without echo -> out of range

struct Sample {
  uint32_t ts_ms;
  float    ax, ay, az;        // g
  float    gx, gy, gz;        // dps
  float    temp_c;            // deg C
  float    hum_pct;           // %RH
  float    press_hpa;         // hPa
  float    dew_spread_c;      // T - T_dew (deg C)
  float    dist_cm;           // filtered HC-SR04 distance (-1 if out of range)
  uint8_t  label;             // road surface label (0..3)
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

// ---------------- SENSORS & STATE ----------------
FaBo9Axis fabo_9axis;
Adafruit_BME280 bme;

bool mpuOk = false;
bool bmeOk = false;
bool sdOk  = false;

volatile bool     isRecording   = false;
volatile uint8_t  currentLabel  = 0;
volatile uint32_t droppedBlocks = 0;

// Latest validated BME280 values (polled at 1 Hz)
bool  bmeHasValid = false;
float cachedTemp  = 0.0f;
float cachedHum   = 0.0f;
float cachedPress = 0.0f;
float cachedDewSpread = 0.0f;

// Latest IMU values (for 2 Hz Serial Monitor printout)
float lastAx = 0.0f, lastAy = 0.0f, lastAz = 0.0f;
float lastGx = 0.0f, lastGy = 0.0f, lastGz = 0.0f;

// Non-blocking HC-SR04 ISR & median filter state
volatile uint32_t echoStartUs         = 0;
volatile uint32_t lastEchoDurationUs  = 0;
volatile uint32_t lastEchoTimestampUs = 0;
volatile bool     newEchoReady        = false;

float   distWindow[DIST_MEDIAN_N] = {0};
uint8_t distWindowCount = 0;
uint8_t distWindowIdx   = 0;
float   filteredDistCm  = -1.0f;

// ---------------- HC-SR04 INTERRUPT & MEDIAN FILTER ----------------
void IRAM_ATTR echoISR() {
  uint32_t now = micros();
  if (digitalRead(PIN_ECHO) == HIGH) {
    echoStartUs = now;
  } else if (echoStartUs != 0) {
    uint32_t dt = now - echoStartUs;
    echoStartUs = 0;
    // Valid HC-SR04 echo pulse: ~116 us (2 cm) to ~23500 us (~400 cm)
    if (dt >= 116 && dt <= 23500) {
      lastEchoDurationUs  = dt;
      lastEchoTimestampUs = now;
      newEchoReady        = true;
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

void updateUltrasonicFilter() {
  if (newEchoReady) {
    noInterrupts();
    uint32_t dt = lastEchoDurationUs;
    newEchoReady = false;
    interrupts();

    float distCm = (dt * 0.0343f) / 2.0f;
    distWindow[distWindowIdx] = distCm;
    distWindowIdx = (distWindowIdx + 1) % DIST_MEDIAN_N;
    if (distWindowCount < DIST_MEDIAN_N) distWindowCount++;

    // Copy & insertion-sort up to 5 samples to compute median
    float sorted[DIST_MEDIAN_N];
    for (uint8_t i = 0; i < distWindowCount; i++) {
      sorted[i] = distWindow[i];
    }
    for (uint8_t i = 1; i < distWindowCount; i++) {
      float key = sorted[i];
      int8_t j = i - 1;
      while (j >= 0 && sorted[j] > key) {
        sorted[j + 1] = sorted[j];
        j--;
      }
      sorted[j + 1] = key;
    }
    filteredDistCm = sorted[distWindowCount / 2];
  } else if (distWindowCount > 0 && (int32_t)(micros() - lastEchoTimestampUs) > (int32_t)ECHO_STALE_US) {
    // No valid echo recently -> reset window and mark out of range
    distWindowCount = 0;
    distWindowIdx   = 0;
    filteredDistCm  = -1.0f;
  }
}

// ---------------- BME280 HELPERS ----------------
uint8_t readBmeChipId(uint8_t addr) {
  Wire.beginTransmission(addr);
  Wire.write(0xD0); // Bosch chip ID register
  if (Wire.endTransmission(false) != 0) return 0;
  Wire.requestFrom(addr, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0;
}

float calcDewPoint(float tempC, float humPct) {
  if (humPct <= 0.0f) return tempC;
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

  // Discard out-of-range / glitch reads per breadboard stability spec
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

// ---------------- MICROSD INIT & SELF-TEST ----------------
bool initAndTestSD() {
  if (!SD.begin(PIN_SD_CS)) {
    Serial.println("[FAIL] MicroSD mount failed! Check CS (GPIO 5), SPI wiring, 5V VIN, and FAT32.");
    return false;
  }

  uint8_t type = SD.cardType();
  const char *typeStr = "UNKNOWN";
  if (type == CARD_MMC)       typeStr = "MMC";
  else if (type == CARD_SD)   typeStr = "SDSC";
  else if (type == CARD_SDHC) typeStr = "SDHC";

  uint64_t sizeMB = SD.cardSize() / (1024ULL * 1024ULL);
  Serial.printf("[OK]   MicroSD initialized (%s, %llu MB)\n", typeStr, sizeMB);

  // Quick write + read verification self-test
  const char *testPath = "/sd_test.txt";
  File f = SD.open(testPath, FILE_WRITE);
  if (!f) {
    Serial.println("[FAIL] MicroSD write test failed!");
    return false;
  }
  f.println("Hello SD");
  f.close();

  f = SD.open(testPath, FILE_READ);
  if (!f) {
    Serial.println("[FAIL] MicroSD read test failed!");
    return false;
  }
  String readBack = f.readStringUntil('\n');
  readBack.trim();
  f.close();
  SD.remove(testPath);

  if (readBack == "Hello SD") {
    Serial.println("[OK]   MicroSD write/read self-test passed");
    return true;
  }
  Serial.printf("[FAIL] MicroSD readback mismatch: '%s'\n", readBack.c_str());
  return false;
}

// ---------------- CORE 0: DEDICATED SD CSV WRITER TASK ----------------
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
        logFile.println("timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,temp_c,hum_pct,press_hpa,dew_spread_c,dist_cm,label");
        logFile.flush();
        blocksWritten = 0;
        Serial.printf("\n[SD] Recording started: %s\n", path);
      } else {
        Serial.println("\n[SD] ERROR: Failed to open CSV file!");
        isRecording = false;
      }
    } else if (cmd.type == CMD_WRITE) {
      if (logFile) {
        Sample *buf = buffers[cmd.bufIdx];
        size_t pos = 0;

        for (uint16_t i = 0; i < cmd.count; i++) {
          const Sample &s = buf[i];
          int n = snprintf(
            chunk + pos, sizeof(chunk) - pos,
            "%lu,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.2f,%.1f,%u\n",
            (unsigned long)s.ts_ms,
            s.ax, s.ay, s.az,
            s.gx, s.gy, s.gz,
            s.temp_c, s.hum_pct, s.press_hpa, s.dew_spread_c,
            s.dist_cm, s.label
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
    } else if (cmd.type == CMD_CLOSE) {
      if (logFile) {
        logFile.flush();
        logFile.close();
        Serial.printf("\n[SD] Recording saved cleanly (%lu sec, %lu dropped blocks).\n",
                      (unsigned long)blocksWritten, (unsigned long)droppedBlocks);
      }
    }
  }
}

void startRecording(uint16_t &sampleIdx) {
  if (!sdOk) {
    Serial.println("\n[SD] Cannot record: SD card not initialized.");
    return;
  }
  if (isRecording) return;
  droppedBlocks = 0;
  sampleIdx = 0;
  WriteCmd cmd = { CMD_OPEN, 0, 0 };
  xQueueSend(sdQueue, &cmd, portMAX_DELAY);
  isRecording = true;
}

void stopRecording(uint8_t &activeBuf, uint16_t &sampleIdx) {
  if (!isRecording) return;
  isRecording = false;
  if (sampleIdx > 0) {
    bufBusy[activeBuf] = true;
    WriteCmd wCmd = { CMD_WRITE, activeBuf, sampleIdx };
    xQueueSend(sdQueue, &wCmd, portMAX_DELAY);
    activeBuf ^= 1;
    sampleIdx = 0;
  }
  WriteCmd cCmd = { CMD_CLOSE, 0, 0 };
  xQueueSend(sdQueue, &cCmd, portMAX_DELAY);
}

// ---------------- SETUP ----------------
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== ESP32 Smart Cockpit (MPU-9250 + BME280 + HC-SR04 + SD) ===");

  // Initialize the shared I2C bus once
  Wire.begin(PIN_SDA, PIN_SCL);

  // 1. Initialize MPU-9250 (0x68)
  mpuOk = fabo_9axis.begin();
  if (mpuOk) {
    Serial.println("[OK]   MPU-9250 initialized (0x68)");
  } else {
    Serial.println("[FAIL] MPU-9250 not found! Check SDA/SCL and 3.3V power.");
  }

  // 2. Initialize BME280 (try 0x77 SparkFun Qwiic first, then 0x76)
  if (bme.begin(0x77, &Wire)) {
    bmeOk = true;
    Serial.println("[OK]   BME280 initialized (0x77)");
  } else if (bme.begin(0x76, &Wire)) {
    bmeOk = true;
    Serial.println("[OK]   BME280 initialized (0x76)");
  } else {
    bmeOk = false;
    Serial.println("[FAIL] BME280 not found!");
    for (uint8_t addr : {0x76, 0x77}) {
      uint8_t id = readBmeChipId(addr);
      if (id != 0) {
        Serial.printf("       Detected Bosch chip at 0x%02X -> ID 0x%02X (0x60=BME280, 0x58=BMP280)\n", addr, id);
      }
    }
  }

  // Enforce 100 kHz Standard Mode for breadboard I2C stability
  Wire.setClock(100000);
  pollBme280();

  // 3. Initialize HC-SR04 (non-blocking interrupt + median-of-5 filter)
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  digitalWrite(PIN_TRIG, LOW);
  attachInterrupt(digitalPinToInterrupt(PIN_ECHO), echoISR, CHANGE);

  delay(50);
  triggerUltrasonic();
  delay(40);
  updateUltrasonicFilter();
  if (filteredDistCm >= 0.0f) {
    Serial.printf("[OK]   HC-SR04 initialized (test reading: %.1f cm)\n", filteredDistCm);
  } else {
    Serial.println("[WARN] HC-SR04 no echo on startup (check wiring or target within 2-400 cm)");
  }

  // 4. Initialize & self-test MicroSD card
  sdOk = initAndTestSD();
  if (sdOk) {
    sdQueue = xQueueCreate(8, sizeof(WriteCmd));
    xTaskCreatePinnedToCore(sdWriterTask, "SDWriter", 8192, nullptr, 1, nullptr, 0);
  }

  Serial.println("--------------------------------------------------------------");
  Serial.println("Commands: 's' = start/stop CSV recording | '0'-'3' = set label");
  Serial.println("--------------------------------------------------------------");
}

// ---------------- CORE 1: NON-BLOCKING 200 HZ LOOP ----------------
void loop() {
  static uint8_t  activeBuf    = 0;
  static uint16_t sampleIdx    = 0;
  static uint32_t sampleCount  = 0;
  static uint32_t nextSampleUs = micros() + SAMPLE_PERIOD_US;

  // Handle Serial commands
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 's' || c == 'S') {
      if (isRecording) stopRecording(activeBuf, sampleIdx);
      else             startRecording(sampleIdx);
    } else if (c >= '0' && c <= '3') {
      currentLabel = (uint8_t)(c - '0');
      Serial.printf("\n[LABEL] Road surface class -> %u\n", currentLabel);
    }
  }

  // Process any newly arrived HC-SR04 echo
  updateUltrasonicFilter();

  // Exact 200 Hz sampling gate
  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) < 0) return;

  // Prevent burst catch-up if delayed > 20 ms
  if ((int32_t)(nowUs - nextSampleUs) > 20000) {
    nextSampleUs = nowUs + SAMPLE_PERIOD_US;
  } else {
    nextSampleUs += SAMPLE_PERIOD_US;
  }

  // 200 Hz IMU read
  if (mpuOk) {
    fabo_9axis.readAccelXYZ(&lastAx, &lastAy, &lastAz);
    fabo_9axis.readGyroXYZ(&lastGx, &lastGy, &lastGz);
  }

  // 1 Hz BME280 read (staggered off the Serial print tick)
  if (sampleCount % 200 == 1) {
    pollBme280();
  }

  // 20 Hz non-blocking HC-SR04 trigger (every 50 ms, staggered)
  if (sampleCount % 10 == 2) {
    triggerUltrasonic();
  }

  // Buffer sample for Core 0 MicroSD CSV writer when recording
  if (isRecording) {
    Sample &s = buffers[activeBuf][sampleIdx];
    s.ts_ms        = millis();
    s.ax           = lastAx;
    s.ay           = lastAy;
    s.az           = lastAz;
    s.gx           = lastGx;
    s.gy           = lastGy;
    s.gz           = lastGz;
    s.temp_c       = cachedTemp;
    s.hum_pct      = cachedHum;
    s.press_hpa    = cachedPress;
    s.dew_spread_c = cachedDewSpread;
    s.dist_cm      = filteredDistCm;
    s.label        = currentLabel;
    sampleIdx++;

    if (sampleIdx >= BUF_SAMPLES) {
      uint8_t nextBuf = activeBuf ^ 1;
      if (!bufBusy[nextBuf]) {
        bufBusy[activeBuf] = true;
        WriteCmd cmd = { CMD_WRITE, activeBuf, sampleIdx };
        xQueueSend(sdQueue, &cmd, 0);
        activeBuf = nextBuf;
      } else {
        droppedBlocks++;
      }
      sampleIdx = 0;
    }
  }

  // 2 Hz Serial Monitor telemetry printout (every 100 samples = 500 ms)
  if (sampleCount % 100 == 0) {
    if (mpuOk) {
      Serial.printf("ACC[%5.2f,%5.2f,%5.2f]g GYR[%6.1f,%6.1f,%6.1f]dps",
                    lastAx, lastAy, lastAz, lastGx, lastGy, lastGz);
    } else {
      Serial.print("MPU:OFF");
    }

    Serial.print(" | ");

    if (bmeOk && bmeHasValid) {
      Serial.printf("T:%5.2fC H:%4.1f%% P:%6.1fhPa Dew:%4.1fC",
                    cachedTemp, cachedHum, cachedPress, cachedDewSpread);
    } else {
      Serial.print(bmeOk ? "BME:WAIT" : "BME:OFF");
    }

    Serial.print(" | ");

    if (filteredDistCm >= 0.0f) {
      Serial.printf("D:%5.1fcm", filteredDistCm);
    } else {
      Serial.print("D:OOR");
    }

    Serial.printf(" | SD:%s L:%u",
                  !sdOk ? "OFF" : (isRecording ? "REC" : "IDLE"),
                  currentLabel);
    if (droppedBlocks > 0) {
      Serial.printf(" DROP:%lu", (unsigned long)droppedBlocks);
    }
    Serial.println();
  }

  sampleCount++;
}
