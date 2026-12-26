#include <Arduino.h>

#include "commands/commands.h"
#include "config.h"
#include "packet_sink.h"
#include "recorder/recorder.h"
#include "storage/local_store.h"
#include "wifi/wifi_udp.h"

namespace {

class SerialSink : public PacketSink {
public:
  bool send(const uint8_t* data, size_t len) override {
    return Serial.write(data, len) == len;
  }
  void flush() override { Serial.flush(); }
};

Recorder recorder;
LocalStore flashStore;
WifiUdp wifi;
SerialSink serialSink;
constexpr size_t kCommandMax = 160;
char lineBuf[kCommandMax];
size_t lineLen = 0;

void rebootNow() {
  Serial.flush();
  // Give a queued UDP reply a moment to leave before WiFi is reset.
  delay(50);
  ESP.restart();
}

void pollSerial() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        lineBuf[lineLen] = '\0';
        lineLen = 0;
        if (handleCommand(lineBuf, recorder, &serialSink, flashStore, Serial)) {
          rebootNow();
        }
      }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
}

void pollWifi() {
  char buf[kCommandMax];
  const int n = wifi.poll(buf, sizeof(buf) - 1);
  if (n <= 0) return;
  buf[n] = '\0';
  // Keep the ~1 KB reply/dump buffer out of loopTask's 8 KB stack.
  static UdpReply reply(wifi);
  reply.reset(wifi.peerIp(), wifi.peerPort());
  const bool reboot = handleCommand(buf, recorder, &wifi, flashStore, reply);
  reply.flush();
  if (reboot) rebootNow();
}

void pollSaveButton() {
  if (config::kLocalSaveButtonPin < 0) return;
  static bool initialized = false;
  static bool pending = false;
  static bool stable = false;
  static uint32_t changedMs = 0;
  if (!initialized) {
    pinMode(config::kLocalSaveButtonPin, INPUT_PULLUP);
    initialized = true;
    pending = stable = digitalRead(config::kLocalSaveButtonPin) == LOW;
  }
  const bool pressed = digitalRead(config::kLocalSaveButtonPin) == LOW;
  const uint32_t now = millis();
  if (pressed != pending) {
    pending = pressed;
    changedMs = now;
    return;
  }
  if (now - changedMs < config::kLocalSaveButtonDebounceMs ||
      pending == stable) {
    return;
  }
  stable = pending;
  if (!stable) return;

  if (flashStore.isSaving()) {
    flashStore.stop(recorder);
    Serial.printf("# save stopped by button: file=%s bytes=%u\n",
                  flashStore.currentFile().c_str(),
                  static_cast<unsigned>(flashStore.currentBytes()));
  } else if (!recorder.isRecording() && recorder.isReady()) {
    if (flashStore.start(recorder, config::kLocalSaveSeconds)) {
      Serial.printf("# save started by button: file=%s seconds=%lu\n",
                    flashStore.currentFile().c_str(),
                    static_cast<unsigned long>(config::kLocalSaveSeconds));
    } else {
      Serial.printf("# save failed: %s\n", flashStore.lastError());
    }
  }
}

}  // namespace

void setup() {
  Serial.setTxBufferSize(config::kSerialTxBuffer);
  Serial.begin(config::kSerialBaud);

  if (recorder.begin(RecorderConfig{})) {
    Serial.print("# ready: ");
    Serial.print(formatSensorConfig(recorder.config()));
    Serial.printf(" active_mask=0x%02X", recorder.activeMask());
    if (recorder.failedMask() != 0) {
      Serial.printf(" failed_mask=0x%02X", recorder.failedMask());
    }
    Serial.println();
  } else {
    // Keep the control loop alive so USB/WiFi monitor and reboot still work.
    Serial.println("# not ready: sensor init failed (recording disabled)");
  }

  if (flashStore.begin()) {
    Serial.printf("# flash: littlefs ready free=%u bytes\n",
                  static_cast<unsigned>(flashStore.freeBytes()));
  } else {
    Serial.println("# flash: littlefs mount failed (local save disabled)");
  }
  if (config::kLocalSaveButtonPin >= 0) {
    pinMode(config::kLocalSaveButtonPin, INPUT_PULLUP);
    Serial.printf("# save button: GPIO%d (%lu s)\n",
                  static_cast<int>(config::kLocalSaveButtonPin),
                  static_cast<unsigned long>(config::kLocalSaveSeconds));
  }

  if (!wifi.begin(config::kWifiSsid, config::kWifiPassword,
                  config::kWifiPort, config::kWifiReconnectIntervalMs)) {
    Serial.println("# wifi disabled: set WIFI_SSID/WIFI_PASSWORD at build time");
  }
  Serial.printf("# heap: free=%u min_free=%u max_alloc=%u\n",
                static_cast<unsigned>(ESP.getFreeHeap()),
                static_cast<unsigned>(ESP.getMinFreeHeap()),
                static_cast<unsigned>(ESP.getMaxAllocHeap()));
}

void loop() {
  pollSerial();
  pollWifi();
  pollSaveButton();
  flashStore.poll(recorder);
  delay(1);
}
