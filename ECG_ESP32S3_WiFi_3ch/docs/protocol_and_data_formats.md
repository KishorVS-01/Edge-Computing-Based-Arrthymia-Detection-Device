# Protocol and Data Formats

## TCP frame (ESP32-S3 -> PC, port 3333)

One frame = one sample of every channel, sent at 500 Hz.

| Byte(s)  | Meaning                                         |
|----------|-------------------------------------------------|
| 0        | `0xA5` sync 1                                   |
| 1        | `0x5A` sync 2                                   |
| 2        | `NUM_CH` (1-3)                                  |
| 3..6     | sample index, uint32 big-endian (0 at START)    |
| 7..      | `NUM_CH` x ADC value, uint16 big-endian (12-bit, 4x oversampled) |
| last     | `0x01` end byte                                 |

The sample index lets the backend detect lost frames and repair them by interpolation.

## Text commands (PC -> ESP32-S3, newline terminated)

| Command  | Reply / effect              |
|----------|-----------------------------|
| `WHORU`  | `ECG-ESP32-S3`              |
| `START`  | begins streaming            |
| `STOP`   | stops streaming             |
| `STATUS` | `RUNNING` or `STOPPED`      |

## Raw CSV: `backend/data/raw_<time>.csv`

Full 500 Hz signal of all channels, flushed every second.

```
time_seconds, ch1_volts, ch2_volts, ch3_volts, ch1_adc, ch2_adc, ch3_adc, device_sample_index, repaired
```

`repaired` is `1` for a sample rebuilt by interpolation after a lost frame.

## PTB-XL style CSV: `backend/data/ecg_ptbxl_<time>.csv`

One row per 10-second segment, 100 Hz, three leads interleaved, values in mV:

```
ecg_id, label, II_0, V1_0, V5_0, II_1, V1_1, V5_1, ... , II_999, V1_999, V5_999
```

Channel to lead mapping: **CH1 = II, CH2 = V1, CH3 = V5**.

## REST API (backend)

| Method | Route                | Purpose                              |
|--------|----------------------|--------------------------------------|
| GET    | `/`                  | Web UI                               |
| GET    | `/api/config`        | Current configuration                |
| POST   | `/api/live_filter`   | Change live filter settings          |
| GET    | `/api/status`        | Connection / recording status        |
| POST   | `/api/esp_host`      | Set the ESP32-S3 IP manually         |
| POST   | `/api/start`         | Start recording                      |
| POST   | `/api/stop`          | Stop recording and save CSV files    |
| GET    | `/api/downloads`     | List saved recordings                |
| GET    | `/download/<file>`   | Download a recording                 |
