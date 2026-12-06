# pet.q

**Team Petcuembedding — Polihack 2026 (Embedded Category)**

**pet.q** is an autonomous, GDPR-safe Edge-AI driver-risk and fleet-telemetry unit for rental bike & micro-mobility operators. Mounted on the vehicle, it evaluates **surface grip ($\mu$)**, **microclimate frost/wet conditions**, **maneuver demand ($g$-forces & steering rate)**, and **rolling intensity** at 200 Hz to warn the rider in real time before traction is lost—while logging rental trip risk summaries onto a MicroSD card for **adaptive future-unlock pricing** and predictive maintenance when docked.

---

## Repository Structure

- [`firmware/petcupilot/petcupilot.ino`](firmware/petcupilot/petcupilot.ino) — Dual-core ESP32 firmware (200 Hz `MPU-9250`/`6500` `±8g` + `92 Hz` DLPF loop, 1 Hz `BME280`, dual `MODE_TRAIN` / `MODE_FLEET` state machine, active DC buzzer + LED alerts, MicroSD logging, and USB Serial dock protocol).
- [`firmware/petcupilot/model_rf.h`](firmware/petcupilot/model_rf.h) — Pluggable Edge-AI model header (auto-overwritten with trained Shallow Random Forest trees by `ml/train_and_export.py`).
- [`ml/train_and_export.py`](ml/train_and_export.py) — Zero-dependency Python TinyML trainer, `GroupKFold` validator, baseline comparator, and pure-C header generator.
- [`index.html`](index.html) — Live 5 Hz Edge-AI Driver Risk, Grip ($\mu$), & IMU Monitor over **USB Web Serial**.
- [`raport-zilnic.html`](raport-zilnic.html) — **USB Dock Sync, Future-Unlock Adaptive Pricing & ML CSV Downloader** (pure browser Web Serial / `usb_bridge.py`).
- [`usb_bridge.py`](usb_bridge.py) — Zero-dependency Python USB serial bridge (enables Firefox & all browsers without Web Serial).
- [`TRAINING_DATA_GUIDE.md`](TRAINING_DATA_GUIDE.md) — Step-by-step guide for gathering `200 Hz` labeled clips, offloading CSVs, training, and re-flashing.
- [`ml/validation_report.md`](ml/validation_report.md) — `GroupKFold` TinyML validation metrics, confusion matrix, and feature importances.
- [`petq-logo.svg`](petq-logo.svg) — Vector brand logo.

---

## Hardware & Wiring (ESP32)

| Component | Interface | ESP32 Pin(s) | Purpose |
| :--- | :--- | :--- | :--- |
| **MPU-9250 / MPU-6500** | I2C (`0x68`/`0x69`, 100 kHz) | `SDA = GPIO 21`, `SCL = GPIO 22` | 200 Hz 6-axis accel (`±8g`) + gyro (`±500 dps`) for texture, maneuvers & impacts |
| **BME280** | I2C (`0x77` / `0x76`) | Shared `GPIO 21 / 22` | 1 Hz temperature, humidity, pressure & dew-point spread |
| **MicroSD Module** | SPI (FAT32) | `CS = GPIO 5` (+ VSPI) | Offline storage of `/ride_XXX.csv` (200 Hz ML clips) & `/fleet_trips.jsonl` |
| **Push Button** | Digital (`INPUT_PULLUP`) | `GPIO 4` to `GND` | Short press: record / station dock; `0.8 s` hold: label `0..3`; `2.5 s` hold: `TRAIN` ↔ `FLEET` |
| **Alert LED** | Digital Output | `GPIO 2` | Mode/recording indicator, label blink count, danger strobe |
| **Loudity LD-BZPG-2312-1** | Active DC Piezo (`1.5–24V`) | `GPIO 27` | Multi-pulse confirmation ticks & rapid staccato critical-risk alarm |

---

## End-to-End Workflow

### 1. Gather 200 Hz Training Clips (`MODE_TRAIN`)
1. Boot the ESP32 on battery (starts in `MODE_TRAIN`).
2. Hold button `0.8 s` to select class (`0 = SMOOTH_PAVEMENT`, `1 = COBBLESTONES`, `2 = ROUGH_LOOSE`, `3 = HARSH_MANEUVER`). LED + buzzer pulse `label + 1` times.
3. Short-press button → hands off during `1.5 s` countdown → roll rig for `15–20 s` → short-press to stop & save `/ride_XXX.csv`.
4. Plug ESP32 into laptop USB, open `raport-zilnic.html` in Chrome/Edge, click **Conectează ESP32 pe USB** → **Listează Fișiere SD (USB)** → **Descarcă Toate CSV-urile ML**.

### 2. Train TinyML Model & Re-Flash
```bash
python3 ml/train_and_export.py --data-dir ~/Downloads
```
- Evaluates strict `GroupKFold` Macro-F1 (by ride file) against the raw-RMS baseline, writes [`ml/validation_report.md`](ml/validation_report.md), and exports `MODEL_IS_TRAINED = 1` C trees into [`firmware/petcupilot/model_rf.h`](firmware/petcupilot/model_rf.h).
- Set `DEFAULT_MODE = MODE_FLEET` in `petcupilot.ino` (or hold button `2.5 s`) and upload in Arduino IDE.

### 3. Autonomous Rental Trip & Future-Unlock Adaptive Pricing (`MODE_FLEET`)
1. **Undock:** Motion `≥ 1.0 s` auto-starts a trip (`0` SD writes while parked).
2. **Ride:** Real-time LED + buzzer alerts on critical Driver Risk (`≥ 0.72`) or impacts (`≥ 3.5g`), logging `1 Hz` telemetry to SD.
3. **Station Dock or Long Stop:** Short-press button (`STATION_DOCKED`) or leave still for `15 s` (`LONG_STOP_TIMEOUT`, `4–5 min` on a real bike) to close the trip and record `riskScore100` + `nextUnlockMultiplier` on SD.
4. **USB Dock Sync:** Plug into laptop USB, open `raport-zilnic.html`, click **Sincronizează Cursele de pe SD (USB)** to update the rider's **Future Unlock Fee** and export the cloud JSON payload.
