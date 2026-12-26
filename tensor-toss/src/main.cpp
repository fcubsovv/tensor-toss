#include <Arduino.h>

#include "commands/commands.h"
#include "config.h"
#include "packet_sink.h"
#include "recorder/recorder.h"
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
        if (handleCommand(lineBuf, recorder, &serialSink, Serial)) {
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
  UdpReply reply(wifi, wifi.peerIp(), wifi.peerPort());
  const bool reboot = handleCommand(buf, recorder, &wifi, reply);
  reply.flush();
  if (reboot) rebootNow();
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

  if (!wifi.begin(config::kWifiSsid, config::kWifiPassword,
                  config::kWifiPort, config::kWifiReconnectIntervalMs)) {
    Serial.println("# wifi disabled: set WIFI_SSID/WIFI_PASSWORD at build time");
  }
}

void loop() {
  pollSerial();
  pollWifi();
  delay(1);
}
