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
char lineBuf[160];
size_t lineLen = 0;

void pollSerial() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        lineBuf[lineLen] = '\0';
        lineLen = 0;
        handleCommand(lineBuf, recorder, &serialSink, Serial);
      }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
}

void pollWifi() {
  char buf[160];
  const int n = wifi.poll(buf, sizeof(buf) - 1);
  if (n <= 0) return;
  buf[n] = '\0';
  UdpReply reply(wifi, wifi.peerIp(), wifi.peerPort());
  handleCommand(buf, recorder, &wifi, reply);
  reply.flush();
}

}  // namespace

void setup() {
  Serial.setTxBufferSize(config::kSerialTxBuffer);
  Serial.begin(config::kSerialBaud);

  if (!recorder.begin(config::makeRecorderConfig())) {
    Serial.println("ERR init failed");
    while (true) delay(1000);
  }
  Serial.print("# ready: ");
  Serial.println(formatSensorConfig(recorder.config()));

  if (config::kWifiSsid[0] == '\0') {
    Serial.println("# wifi disabled: set kWifiSsid/kWifiPassword in config.h");
  } else if (wifi.begin(config::kWifiSsid, config::kWifiPassword,
                        config::kWifiPort, config::kWifiConnectTimeoutMs)) {
    Serial.print("# wifi ready: ");
    Serial.print(wifi.ip().toString());
    Serial.print(" port ");
    Serial.println(config::kWifiPort);
  } else {
    Serial.println("# wifi connect failed; USB control only");
  }
}

void loop() {
  pollSerial();
  pollWifi();
  delay(1);
}
