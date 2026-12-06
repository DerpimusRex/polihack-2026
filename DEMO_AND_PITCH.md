# Petcupilot — Stage Demo & Pitch Playbook

> Living document for all presentation, stage demo, business positioning, and judge Q&A notes (kept separate from firmware/ML implementation chats).

---

## 1. Stage Demo Setup (Scaled Wheeled Testbed)

Because Polihack judging happens **indoors on a stage**, relying on an outdoor bike ride or live GPS lock during the pitch is high-risk. Using a **weighted wheeled test rig** solves both data-collection consistency and live stage reliability:

### Physical Rig Checklist
- **Weight the chassis (`0.5–1.0 kg`):** Tape your power bank or a small filled water bottle onto the wheeled platform so the wheels maintain continuous downward normal force instead of hopping uncontrollably.
- **Rubberize the plastic toy wheels:** Wrap wide rubber bands or 2–3 layers of electrical tape around hard plastic wheels. Bare plastic skates across boards; rubberized treads create real grip differences and realistic micro-vibrations.
- **Rigid sensor coupling:** Hot-glue or tightly tape the ESP32 + `MPU-9250` breadboard directly to the chassis floor so chassis vibrations Couple 1:1 into the IMU (`BME280` exposed to air via a small cutout).
- **Stage connection:** Use a **2-meter USB data cable** with Web Serial in `index.html` as primary (immune to 2.4 GHz auditorium Wi-Fi congestion from 200+ phones). Keep Wi-Fi ready for the 3-second `raport-zilnic.html` SD card sync.

### The 1-Meter "Multi-Surface & Risk" Stage Track
Build a 1-meter board with three zones to run a **30-second live sequence**:
1. **Zone 0 — Parked (`STATIONARY`):** Rig rests on stage table → Dashboard shows `STATIONARY / SAFE`, `0` false alerts.
2. **Zone 1 — Smooth Asphalt Zone (smooth board/tabletop):**
   - Roll steadily → Predicts `SMOOTH_PAVEMENT` ($\mu \approx 0.85$), **Low Driver Risk (Green)**.
   - Roll fast + execute a **sharp panic stop / swerve** → Friction demand spikes, raising **Driver Risk to Moderate/Caution (Amber)** even on good pavement.
3. **Zone 2 — Cobblestone / Rough Unstable Zone (glued wooden sticks, corrugated ridges, or coarse gravel):**
   - Roll across at *both slow and fast speeds* → Speed-invariant classifier locks onto `COBBLESTONES / ROUGH` ($\mu \approx 0.45$).
   - Execute the **same sharp stop / swerve** (or hold a cold damp pack near `BME280` to trigger frost/wet dew-point drop) → **CRITICAL DRIVER RISK (Red Banner + Strobe LED + Buzzer Alert)** because maneuver demand exceeds reduced surface grip.
4. **End-of-Shift Fleet Sync (`raport-zilnic.html`):**
   - Click **Sincronizează SD (Wi-Fi)** → Show accumulated harsh maneuvers, rough-road wear %, impacts, and the courier's **Safety Discount / Fleet Maintenance Score**.

---

## 2. Business & GDPR Positioning (Polihack Jury Angle)

### Core B2B Value Proposition
Target customer: **Micro-mobility rental & delivery fleet operators** (docked station bike-shares like CitiBike/ClujBike AND dockless/long-term courier bike & scooter rentals).
1. **Autonomous Rental Trip Lifecycle (Zero App Pairing):**
   - **Undock / Start:** Hardware wakes from zero-write standby the moment the bike leaves a station or begins rolling.
   - **Ride:** Alerts the rider in real time (buzzer + LED) on dangerous maneuver-vs-grip risk while logging 1 Hz risk/surface/shock telemetry to MicroSD.
   - **Dock or Long-Stop End:** Closes the trip automatically either when clicked into a station dock OR after remaining parked beyond the idle timeout—emitting a compact `trip_summary` record.
   - **Station / Depot Sync → Cloud Adaptive Pricing:** When docked (USB contact at smart dock or depot sync), trip records upload to the operator's cloud to apply **dynamic risk-based pricing** (`0.90x` safe-rider discount up to `1.40x` reckless/high-wear surcharge) plus predictive maintenance flags.
2. **Real-Time Driver Risk Prevention (Active Safety):** Warns fatigued couriers *before* traction loss by comparing **how aggressively they ride/brake/swerve** against **live road-surface & microclimate grip**.
3. **Predictive Fleet Maintenance (Unit Economics):** Harsh braking jolts, pothole impacts (`>3.5g`), and rough-surface duty cycles directly predict brake-pad, wheel-bearing, and battery-mount wear—catching damaged vehicles before roadside failure.

### GDPR & Privacy Defense
- **Current Hardware (Zero GPS on PCB):** 100% immune to location-tracking concerns by physical design, while saving BOM cost and ~35–45 mA continuous battery draw (and zero monthly GSM SIM fees).
- **v2 Optional GPS Question (if asked by judges):** Storing raw `(lat, lon)` routes—even locally on an operator's depot laptop—still triggers **EU GDPR** because a courier's shift route is pseudonymous personal data. However, if a v2 unit computes **only scalar speed (`km/h`) in volatile RAM** and never writes coordinates to MicroSD (`preciseGpsCoordinatesCollected: false`), it satisfies **GDPR Art. 5(1)(c) Data Minimization** and **Art. 25 Privacy by Design**.

---

## 3. Judge Q&A Technical Defense Notes

- **"Why test on a small wheeled rig instead of a full e-bike?"**
  - In 17 hours overnight, building a repeatable scaled physical testbed lets us collect controlled multi-speed, multi-surface, and harsh-maneuver datasets without train-to-stage domain mismatch, while running the **exact production dual-core 200 Hz ESP32 firmware and pure-C TinyML inference (`<1 ms`)** that mounts onto any bike fork or scooter deck.
- **"How do you assess driver risk without a wheel-speed or GPS sensor?"**
  - Three combined signals: (1) **Grip Supply ($\mu_{\text{est}}$)** from speed-invariant spectral/kurtosis surface features + `BME280` dew-point microclimate; (2) **Maneuver Demand** directly in $g$ and $\text{deg/s}$ from Kamm's friction circle (since centripetal $v^2/R$ and braking $|dv/dt|$ are directly measured by the IMU); and (3) **Within-Surface Rolling Intensity** (conditioned high-pass vibration energy & dominant texture frequency shift, which rise monotonically with speed once surface class is known).
- **"How do you know your ML model isn't overfit?"**
  - Shallow Random Forest (`max_depth=5`), mounting-angle-invariant gravity projection, strict **`GroupKFold` validation split by separate recording files** (zero overlapping window leakage), and cross-speed testing (training on medium speed, evaluating on slow & fast).
