# Petcupilot — Training Data Gathering & TinyML Guide

This guide explains how to collect clean `200 Hz` IMU datasets, offload them from the ESP32 MicroSD card, train the on-device Random Forest classifier, and re-flash the board.

---

## 1. Before You Record (Rig & Hardware Checklist)

1. **Rigid sensor mounting:** Attach the ESP32 + `MPU-9250` rigidly to the wheeled chassis (or bike fork/stem). Never put it loose inside a bag or press your hand firmly on top of the box while rolling—your hand damps high-frequency surface vibrations (`12–90 Hz`) and adds fake braking acceleration.
2. **Toy-wheel testbed tips:**
   - Add **`0.5–1.0 kg` of ballast** (power bank or small water bottle) taped firmly so the wheels stay planted instead of hopping.
   - Wrap **rubber bands or electrical tape** around hard plastic wheels so they grip and damp impacts like real tires.
   - Pull with a loose string or give light rear-bumper pushes so the rig rolls naturally.
   - Leave a small airflow cutout over the `BME280` (away from the warm ESP32 regulator).
3. **Verify SD card & thresholds (1 min):**
   - Start `python3 usb_bridge.py` and open `http://127.0.0.1:8080/index.html` in Firefox.
   - Click **`↻ Listează SD`** and confirm it prints **`SD OK`** (if `sdOk=false`, cold power-cycle USB for 3 s and verify `VCC=5V/VIN`, `CS=5`, `SCK=18`, `MISO=19`, `MOSI=23`).
   - Confirm resting flat on a table shows **`STAȚIONAR (PARCAT)`** and **`0%` Risk**.
4. **Power-bank check (for standalone outdoor runs):** Leave the ESP32 plugged into your power bank for 2 minutes to make sure the power bank doesn't auto-shut off at `~60 mA` draw.

---

## 2. Dataset Design: Diversity Beats Clip Length

The TinyML pipeline extracts `1.0 s` windows (`200 samples @ 200 Hz`, `0.2 s` stride) after automatically trimming `0.3 s` from the start and `0.6 s` from the end of each clip.

- **Do NOT record one long `30 s` file per surface.** Repetitive rolling on one spot creates duplicate windows and makes USB transfer slow.
- **DO record multiple separate short clips (`7–10 seconds` each) across different speeds.** Separate files allow strict **`GroupKFold` validation by ride file** (zero train/test window overlap) and teach the classifier true speed invariance.
- **Avoid indoor/outdoor shortcutting:** Don't record `SMOOTH` *only* indoors and `ROUGH` *only* outdoors—mix environments where possible so the model learns surface texture rather than indoor vs. outdoor noise floor.

### Target Classes & Recommended Clip Budget (`12–16` clips total)

| Label | Class Name | Audio/LED Cue | What to Record | Recommended Clips |
| :---: | :--- | :--- | :--- | :--- |
| **`0`** | `SMOOTH_PAVEMENT` | `1` beep/blink | Smooth indoor floor & smooth outdoor asphalt | 3–4 clips (`7–10 s`): slow, medium, fast |
| **`1`** | `COBBLESTONES` | `2` beeps/blinks | Brick pavers, tiled joints, cobblestones, ribbed stage strip | 3–4 clips (`7–10 s`): slow, medium, fast |
| **`2`** | `ROUGH_LOOSE` | `3` beeps/blinks | Gravel, coarse broken concrete, rough mat, short grass | 3–4 clips (`7–10 s`): slow, medium, fast |
| **`3`** | `HARSH_MANEUVER` | `4` beeps/blinks | Repeated hard braking stops & quick zig-zag swerves | 3–4 clips (`8–12 s`, 2–3 sharp bursts per clip) |

> **Note on Class `3`:** `ml/train_and_export.py` automatically filters out quiet straight push-up gaps between braking/swerving bursts inside `label = 3` files (`manPeakG < 0.16g` and `steerPeak < 30°/s`), so only actual harsh maneuvers are fed into the model.

---

## 3. Recording Clips (`MODE_TRAIN`)

Make sure the board is in **`MODE_TRAIN`** (default on boot; hold button `≥ 2.5 s` or click `Schimbă Mod` in `index.html` to toggle `TRAIN ↔ FLEET`).

### Option A — Standalone on Battery (Physical Button on `GPIO 4`)
1. **Select label (`0..3`):** Hold the button for **`0.8–1.5 s`** until you hear a short tick, then release. The LED and buzzer pulse `label + 1` times to confirm (`1` = Smooth, `2` = Cobbles, `3` = Rough, `4` = Harsh).
2. **Start clip:** Place the rig on the surface → **short-press once** → take your hand off during the **`1.5 s` fast-blink arming delay** → wait for the confirmation beep + **SOLID ON LED** (now recording `/ride_XXX.csv` at `200 Hz`).
3. **Roll & stop:** Roll steadily for `7–10 s` → stop rolling → **short-press once** to close & flush the CSV **before picking the rig up off the ground**.

### Option B — Tethered via Laptop (`usb_bridge.py` + Firefox)
1. Run `python3 usb_bridge.py` and open `http://127.0.0.1:8080/index.html`.
2. Click the desired label button (**`0: Smooth`** … **`3: Harsh`**).
3. Click **`● Start Recording CSV`** → wait `1.5 s` until the red button reads **`■ Stop & Save CSV`** → roll `7–10 s` → click **`■ Stop & Save CSV`**.

---

## 4. Offloading `/ride_XXX.csv` to Your PC

### Fastest — MicroSD Card Reader (~2 seconds)
Unplug power, pop the MicroSD card into your PC's card reader, and copy all `ride_*.csv` files into `ml/rides/`.

### Over USB (No SD Removal Needed)
1. Plug the ESP32 into your PC via USB *(close Arduino Serial Monitor first)* and start:
   ```bash
   python3 usb_bridge.py
   ```
2. Either click **`⬇ Copiază CSV-urile pe PC (ml/rides/)`** in `http://127.0.0.1:8080/index.html` (or in `raport-zilnic.html`), **or** run in another terminal:
   ```bash
   curl -X POST "http://127.0.0.1:8080/api/pull_csv?all=1"
   ```
   All `/ride_*.csv` clips save directly into `ml/rides/` (`~10 s` per `8 s` clip at `115200` baud).

---

## 5. Training, Honest Validation & Re-Flashing

1. **Train & export C header** (uses Python 3 standard library only—no `pip install` needed):
   ```bash
   python3 ml/train_and_export.py --data-dir ml/rides
   ```
   This script:
   - Extracts the exact same 12 mounting- and speed-invariant features computed by `petcupilot.ino`.
   - Evaluates strict **`GroupKFold` by ride file** against the naive raw-`vibRms` baseline and writes `ml/validation_report.md`.
   - Calibrates `SURFACE_FAST_VIB_G[3]` (85th-percentile rolling vibration per surface) for your exact rig.
   - Overwrites `firmware/petcupilot/model_rf.h` (`#define MODEL_IS_TRAINED 1`) with 30 quantized shallow decision trees (`max_depth = 5`).

2. **Optional — Empirically Calibrate Surface Friction `μ` (2 minutes):**
   - Lock/tape the wheels so they cannot rotate, place the rig on a flat board for each surface, and slowly tilt until breakaway slip.
   - Send `CALIB_MU` over Serial (or `curl -X POST "http://127.0.0.1:8080/api/cmd?c=CALIB_MU"`) to read `calibMu` ($\tan \theta_{\text{slip}}$) directly from the MPU-9250, and enter your measured values into `BASE_SURFACE_MU[3]` in `firmware/petcupilot/petcupilot.ino`.

3. **Re-Flash for Autonomous Fleet Operation:**
   - Stop `usb_bridge.py` (`Ctrl+C`) so Arduino IDE can access `/dev/ttyUSB0`.
   - Set `DEFAULT_MODE = MODE_FLEET;` in `firmware/petcupilot/petcupilot.ino` (if you want it to boot straight into autonomous rental trip mode) and click **Upload** in Arduino IDE.
   - Restart `python3 usb_bridge.py` to test live alerts in `index.html` and USB dock sync / future-unlock pricing in `raport-zilnic.html`.

---

## 6. CSV File Format Reference (`/ride_XXX.csv`)

```text
timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,temp_c,hum_pct,press_hpa,dew_spread_c,label
```
- `ax_g, ay_g, az_g`: 3-axis acceleration in $g$ (`±8g` full scale, `92 Hz` DLPF)
- `gx_dps, gy_dps, gz_dps`: 3-axis angular velocity in `deg/s` (`±500 dps`, boot-calibrated zero bias)
- `temp_c, hum_pct, press_hpa, dew_spread_c`: 1 Hz `BME280` microclimate readings
- `label`: Ground-truth integer class (`0..3`)
