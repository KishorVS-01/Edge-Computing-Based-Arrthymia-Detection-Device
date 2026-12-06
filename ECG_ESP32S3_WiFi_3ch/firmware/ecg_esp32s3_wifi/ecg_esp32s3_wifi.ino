// ============================================================================
// ECG Acquisition Firmware for ESP32-S3 + Upside Down Labs Heart BioAmp Candy
// ----------------------------------------------------------------------------
// WI-FI (TCP) VERSION v8 (3-channel build, NUM_CH = 3, same link as the working v5.1) - the ESP32-S3 is the TCP SERVER, the PC connects to it
//
// * Joins your Wi-Fi, then listens on TCP port 3333 (and announces itself as
//   "ecg-esp32.local"). The Python backend FINDS the ESP32-S3 by itself and
//   connects to it - no PC IP address has to be put in this sketch and no
//   Windows-firewall rule is needed (the PC makes an outgoing connection).
// * Samples 1-3 Heart BioAmp Candy boards at an exact 500 Hz (FreeRTOS task),
//   tags every frame with a running sample index so the backend can repair
//   dropped frames.
//
// Channel -> PTB-XL lead used by the backend CSV:  CH1 = II, CH2 = V1, CH3 = V5
//
// Wiring (change NUM_CH / ECG_PINS below):
//   Candy #1 OUT -> GPIO4  (ADC1_CH3)     <- always used
//   Candy #2 OUT -> GPIO5  (ADC1_CH4)     <- only if NUM_CH >= 2
//   Candy #3 OUT -> GPIO6  (ADC1_CH5)     <- only if NUM_CH == 3
//   Candy VCC -> 3.3V, GND -> GND  (only ADC1 pins: ADC2 conflicts with Wi-Fi)
//
// Packet format over TCP (one frame = one sample of every channel):
//   [0]      0xA5  sync 1
//   [1]      0x5A  sync 2
//   [2]      NUM_CH
//   [3..6]   sample index, uint32, big-endian (0 at START)
//   [7..]    NUM_CH x ADC value, uint16, big-endian (12-bit, 4x oversampled)
//   [last]   0x01  end byte
//
// Text commands from the backend (newline terminated, case-insensitive):
//   WHORU -> "ECG-ESP32-S3"   START / STOP   STATUS -> "RUNNING" / "STOPPED"
// ============================================================================

#include <WiFi.h>
#include <ESPmDNS.h>
#include "secrets.h"   // Wi-Fi credentials (copy secrets.example.h -> secrets.h)

// ----- Wi-Fi Configuration (set in secrets.h) -----
const char *WIFI_SSID = SECRET_WIFI_SSID;
const char *WIFI_PASSWORD = SECRET_WIFI_PASSWORD;

// ----- Network service -----
const uint16_t TCP_PORT = 3333;            // must match WIFI_PORT in backend/app.py
const char *MDNS_NAME = "ecg-esp32";       // reachable as ecg-esp32.local

// ----- ECG Sampling Configuration -----
#define NUM_CH 3                              // 1..3 Candy boards connected (3 = CH1 GPIO4, CH2 GPIO5, CH3 GPIO6)
const uint8_t ECG_PINS[3] = {4, 5, 6};        // CH1, CH2, CH3 (ADC1 pins)
#define ADC_RESOLUTION_BITS 12
#define SAMPLE_RATE 500                       // Hz, must divide 1000 and match backend SAMPLE_RATE_HZ
#define OVERSAMPLE 4                          // ADC reads averaged per sample (less noise)

#define SYNC_BYTE_1 0xA5
#define SYNC_BYTE_2 0x5A
#define END_BYTE 0x01
#define PACKET_LEN (8 + 2 * NUM_CH)
#define MAX_FRAMES_PER_WRITE 64

static_assert(1000 % SAMPLE_RATE == 0, "SAMPLE_RATE must divide 1000 (1 ms FreeRTOS tick)");
static_assert(NUM_CH >= 1 && NUM_CH <= 3, "NUM_CH must be 1..3");

const unsigned long WIFI_RETRY_INTERVAL = 5000;

struct Frame {
  uint32_t idx;
  uint16_t v[NUM_CH];
};

// ----- Globals -----
WiFiServer server(TCP_PORT);
WiFiClient client;
static QueueHandle_t frameQueue;
static volatile bool acquiring = false;
static volatile uint32_t sampleIndex = 0;
static volatile uint32_t droppedFrames = 0;   // queue overflow (backend repairs these via the index)
static volatile uint32_t slowFrames = 0;      // frames whose ADC reads took longer than one sample period
static uint8_t txBuffer[PACKET_LEN * MAX_FRAMES_PER_WRITE];
static bool serverStarted = false;
static bool mdnsStarted = false;
static bool pcConnected = false;

void startAcquisition() {
  acquiring = false;
  xQueueReset(frameQueue);
  sampleIndex = 0;
  droppedFrames = 0;
  slowFrames = 0;
  acquiring = true;
}

void stopAcquisition() {
  acquiring = false;
  xQueueReset(frameQueue);
}

// Exact-rate sampling task (vTaskDelayUntil compensates for any delay).
void samplerTask(void *) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / SAMPLE_RATE);
  for (;;) {
    vTaskDelayUntil(&last, period);
    if (!acquiring) continue;
    Frame f;
    f.idx = sampleIndex++;
    uint32_t t0 = micros();
    for (int c = 0; c < NUM_CH; c++) {
      uint32_t acc = 0;
      for (int k = 0; k < OVERSAMPLE; k++) acc += analogRead(ECG_PINS[c]);
      f.v[c] = (uint16_t)(acc / OVERSAMPLE);
    }
    if (micros() - t0 > (1000000UL / SAMPLE_RATE)) slowFrames++;   // 3 channels x ADC reads must fit in 2 ms
    if (xQueueSend(frameQueue, &f, 0) != pdTRUE) droppedFrames++;
  }
}

const char *wlStatusText(int st) {
  switch (st) {
    case 0: return "idle";
    case 1: return "network NOT FOUND (wrong name, out of range, or 5 GHz only)";
    case 3: return "connected";
    case 4: return "connect FAILED (wrong password or security type)";
    case 5: return "connection lost";
    case 6: return "disconnected";
    default: return "unknown";
  }
}

// Prints the networks the ESP32 can actually see (helps when the SSID is not found).
void scanAndPrintNetworks() {
  WiFi.disconnect();
  delay(200);
  Serial.println("Scanning for visible 2.4 GHz networks...");
  int n = WiFi.scanNetworks();
  bool found = false;
  for (int i = 0; i < n; i++) {
    bool match = (WiFi.SSID(i) == WIFI_SSID);
    if (match) found = true;
    Serial.printf("  %s\"%s\"  ch %d  %d dBm\n", match ? ">> " : "   ", WiFi.SSID(i).c_str(),
                  WiFi.channel(i), WiFi.RSSI(i));
  }
  if (n <= 0) Serial.println("  (no networks found at all - antenna/power problem?)");
  else if (!found) Serial.printf("  \"%s\" is NOT in this list -> check the name, or switch the hotspot to 2.4 GHz.\n", WIFI_SSID);
  else Serial.println("  Network is visible -> the password or security type is the problem.");
  WiFi.scanDelete();
}

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(WIFI_SSID);

  WiFi.disconnect(true, true);  // cancel any attempt still in progress
  delay(300);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // steady timing, no modem sleep
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    mdnsStarted = false;  // restart mDNS after every (re)connect
    Serial.println("Wi-Fi connected.");
    Serial.printf("  ESP32-S3 IP address : %s   <-- type this into the web page if the PC does not find it\n",
                  WiFi.localIP().toString().c_str());
    Serial.printf("  gateway %s   RSSI %d dBm\n", WiFi.gatewayIP().toString().c_str(), WiFi.RSSI());
  } else {
    Serial.printf("Wi-Fi connection failed: status %d = %s\n", WiFi.status(), wlStatusText(WiFi.status()));
    scanAndPrintNetworks();
  }
}

void startNetworkServices() {
  if (!serverStarted) {
    server.begin();
    server.setNoDelay(true);
    serverStarted = true;
    Serial.printf("TCP server listening on port %u\n", TCP_PORT);
  }
  if (!mdnsStarted) {
    MDNS.end();
    if (MDNS.begin(MDNS_NAME)) {
      MDNS.addService("ecg", "tcp", TCP_PORT);
      Serial.printf("mDNS name: %s.local\n", MDNS_NAME);
    } else {
      Serial.println("mDNS could not start (not a problem, the PC also scans the network).");
    }
    mdnsStarted = true;
  }
}

void handleIncomingCommand(String command) {
  command.trim();
  command.toUpperCase();

  if (command == "WHORU") {
    client.println("ECG-ESP32-S3");
  } else if (command == "START") {
    startAcquisition();
    Serial.println("START received - streaming.");
  } else if (command == "STOP") {
    stopAcquisition();
    Serial.printf("STOP received. Frames dropped on device: %lu, slow frames: %lu\n", (unsigned long)droppedFrames, (unsigned long)slowFrames);
  } else if (command == "STATUS") {
    client.println(acquiring ? "RUNNING" : "STOPPED");
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  analogReadResolution(ADC_RESOLUTION_BITS);
  for (int c = 0; c < NUM_CH; c++) analogSetPinAttenuation(ECG_PINS[c], ADC_11db);

  frameQueue = xQueueCreate(512, sizeof(Frame));  // ~1 s of buffering
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, NULL, 3, NULL, 1);

  connectWiFi();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    stopAcquisition();  // safety: stop sampling if the link drops
    if (client) client.stop();
    pcConnected = false;
    static unsigned long lastWifiAttempt = 0;
    if (millis() - lastWifiAttempt > WIFI_RETRY_INTERVAL) {
      lastWifiAttempt = millis();
      connectWiFi();
    }
    return;
  }

  startNetworkServices();

  // A PC (the Python backend) connects to us. The newest connection wins.
  WiFiClient incoming = server.accept();
  if (incoming) {
    if (client) client.stop();
    client = incoming;
    client.setNoDelay(true);
    client.setTimeout(200);
    stopAcquisition();  // the PC sends START when the user presses Start Recording
    pcConnected = true;
    Serial.printf("PC connected from %s  (UI should now say ESP32-S3 Connected)\n",
                  client.remoteIP().toString().c_str());
  }

  if (!client || !client.connected()) {
    if (pcConnected) {
      pcConnected = false;
      stopAcquisition();
      Serial.println("PC disconnected.");
    }
    static unsigned long lastHint = 0;
    if (millis() - lastHint > 5000) {
      lastHint = millis();
      Serial.printf("Waiting for the PC...  ESP32-S3 IP %s  port %u  (or %s.local)\n",
                    WiFi.localIP().toString().c_str(), TCP_PORT, MDNS_NAME);
      Serial.println("  Start the backend (python app.py) on a PC that is on THIS same Wi-Fi.");
    }
    delay(10);
    return;
  }

  if (client.available()) {
    String command = client.readStringUntil('\n');
    handleIncomingCommand(command);
  }

  // Drain queued frames and send them in one TCP write.
  size_t len = 0;
  Frame f;
  int frames = 0;
  while (frames < MAX_FRAMES_PER_WRITE && xQueueReceive(frameQueue, &f, 0) == pdTRUE) {
    uint8_t *p = &txBuffer[len];
    p[0] = SYNC_BYTE_1;
    p[1] = SYNC_BYTE_2;
    p[2] = NUM_CH;
    p[3] = (f.idx >> 24) & 0xFF;
    p[4] = (f.idx >> 16) & 0xFF;
    p[5] = (f.idx >> 8) & 0xFF;
    p[6] = f.idx & 0xFF;
    for (int c = 0; c < NUM_CH; c++) {
      p[7 + 2 * c] = highByte(f.v[c]);
      p[8 + 2 * c] = lowByte(f.v[c]);
    }
    p[7 + 2 * NUM_CH] = END_BYTE;
    len += PACKET_LEN;
    frames++;
  }
  if (len > 0) client.write(txBuffer, len);
  delay(1);
}
