# 🫀 ECG Live Viewer & Logger – 3-Channel ESP32-S3 over Wi-Fi

A 3-lead ECG acquisition and monitoring system. An **ESP32-S3** samples three **Upside Down Labs Heart BioAmp Candy** boards at 500 Hz and streams the data over Wi-Fi (TCP) to a **Python/Flask** backend. The backend shows three live monitors in the browser, records raw and PTB-XL-style CSV files, runs an experimental **TFLite arrhythmia classifier**, and can send **Telegram alerts**.

> ⚠️ **Not a medical device.** This is an educational/research project. Model output is experimental and is **not** a medical diagnosis. Do not use it for clinical decisions.

## Features

- 3 real-time ECG monitors (CH1 = lead II, CH2 = V1, CH3 = V5) with per-channel signal chips: *signal OK / flat – no signal / saturated*
- Exact 500 Hz sampling (FreeRTOS task, 4× oversampling) with frame indexing, so dropped frames are detected and repaired
- Live filters: band-pass, mains notch (50/60 Hz), smoothing, QRS-only view, gain, invert, pause, raw/filtered trace
- Heart-rate display from channel 1
- Automatic ESP32-S3 discovery (subnet scan, mDNS `ecg-esp32.local`, or manual IP) – no PC IP in the firmware, no firewall rule needed
- Recording to CSV:
  - `raw_<time>.csv` – full 500 Hz data of all channels
  - `ecg_ptbxl_<time>.csv` – PTB-XL format (II/V1/V5, 100 Hz, 10 s rows)
- Experimental 12-class arrhythmia model (PTB-XL, INT8 TFLite) with signal-quality gating
- Optional Telegram alerts with confirmation windows, score threshold and cooldown
- Hardware-free testing with a built-in ESP32 simulator

## Architecture

```
 3x Heart BioAmp Candy ──► ESP32-S3 (TCP server :3333) ──Wi-Fi──► Flask backend ──WebSocket──► Browser UI
   GPIO4 / GPIO5 / GPIO6        500 Hz frames                     filters, CSV, TFLite          3 live monitors
                                                                         │
                                                                         └──► Telegram alerts
```

## Hardware

| Part | Qty |
|------|-----|
| ESP32-S3 dev board | 1 |
| Upside Down Labs Heart BioAmp Candy | 3 (1–3 supported) |
| ECG electrodes and cables | as needed |
| Battery power recommended for the sensors (reduces mains noise) | – |

### Wiring

| Candy board | ESP32-S3 pin | Lead |
|-------------|--------------|------|
| #1 OUT | GPIO4 (ADC1_CH3) | II |
| #2 OUT | GPIO5 (ADC1_CH4) | V1 |
| #3 OUT | GPIO6 (ADC1_CH5) | V5 |
| VCC | 3.3 V | – |
| GND | GND | – |

Only ADC1 pins are used because ADC2 conflicts with Wi-Fi.

## Project Structure

```
ECG_ESP32S3_WiFi_3ch/
├── firmware/
│   └── ecg_esp32s3_wifi/
│       ├── ecg_esp32s3_wifi.ino      # ESP32-S3 sketch
│       └── secrets.example.h         # Wi-Fi template (copy to secrets.h)
├── backend/
│   ├── app.py                        # Flask + SocketIO server, recording, model, Telegram
│   ├── wifi_reader.py                # TCP discovery / frame parser
│   ├── qrs_gate.py                   # R-peak detection and QRS-only masking
│   ├── model/                        # TFLite model + label encoder
│   ├── static/ , templates/          # Web UI
│   ├── tools/sim_esp32.py            # Fake ESP32-S3 for testing
│   ├── data/                         # Recordings (git-ignored)
│   ├── requirements.txt
│   └── .env.example                  # Telegram template (copy to .env)
├── docs/protocol_and_data_formats.md
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

### 1. Flash the firmware

1. Install the [Arduino IDE](https://www.arduino.cc/en/software) and the **esp32** board package (Espressif).
2. In `firmware/ecg_esp32s3_wifi/`, copy `secrets.example.h` to `secrets.h` and enter your **2.4 GHz** Wi-Fi name and password.
3. Open `ecg_esp32s3_wifi.ino`, select your ESP32-S3 board and port, and upload.
4. Open the Serial Monitor at **115200 baud**. It prints the board's IP address and `TCP server listening on port 3333`.

### 2. Run the backend

Use Python 3.10 or newer on a PC connected to the **same Wi-Fi** as the ESP32-S3.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # optional, only needed for Telegram alerts
python app.py
```

Open **http://localhost:5000**. The backend finds the ESP32-S3 automatically; if it doesn't, type the IP shown in the Serial Monitor into the IP box and press **Connect**.

### 3. Record

Press **Start Recording** (the ESP32-S3 streams only while recording), then **Stop & Save CSV**. Files appear in `backend/data/` and can be downloaded from the UI.

## Test without hardware

```bash
cd backend
python tools/sim_esp32.py            # options: --channels 3 --bpm 72 --drop 0.01 --noise 0.01
```

Then run `python app.py`, enter `127.0.0.1` in the IP box and press **Connect**.

## Telegram Alerts (optional)

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy the token.
2. Get your chat ID (for example from [@userinfobot](https://t.me/userinfobot)) and send your bot a first message.
3. Put both values in `backend/.env`.

An alert is sent only when the live model predicts the same configured class for several consecutive windows, the score passes a threshold, and the cooldown has elapsed. Tune this in `.env` (see `.env.example`). These rules are demo settings, not clinical criteria.

## Model

`backend/model/ptbxl_3lead_int8_v2.tflite` is an INT8 model trained on 3-lead (II, V1, V5) data from [PTB-XL](https://physionet.org/content/ptb-xl/). Classes:

`atrial_fibrillation`, `complete_lbbb`, `complete_rbbb`, `first_degree_avb`, `incomplete_rbbb`, `intraventricular_conduction_delay`, `normal_sinus`, `paced_rhythm`, `premature_ventricular_contraction`, `sinus_arrhythmia`, `sinus_bradycardia`, `sinus_tachycardia`

Live prediction needs all 3 channels and a clean signal. Windows with clipping or flat leads are skipped. The preprocessing must match the original training pipeline and your physical electrode placement before results can be trusted.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| ESP32-S3 not found | Same Wi-Fi/subnet as the PC? Type the IP manually. Guest or "client isolation" networks block discovery. |
| Wi-Fi won't connect | 2.4 GHz only. The Serial Monitor lists visible networks and the likely cause. |
| "flat – no signal" chip | Check electrode contact and Candy wiring. |
| "saturated" chip | Signal at 0 V or 3.3 V: poor contact or wrong power. |
| 50/60 Hz noise | Enable the mains notch for your region, run from battery, keep cables short. |
| Slow frames printed on STOP | Should be 0. Reduce `OVERSAMPLE` in the sketch if not. |

## Documentation

See [docs/protocol_and_data_formats.md](docs/protocol_and_data_formats.md) for the TCP frame layout, commands, CSV formats and REST API.

## Acknowledgements

- [Upside Down Labs](https://upsidedownlabs.tech/) – Heart BioAmp Candy
- [PTB-XL ECG dataset](https://physionet.org/content/ptb-xl/) (PhysioNet)

## License

Released under the [MIT License](LICENSE).
