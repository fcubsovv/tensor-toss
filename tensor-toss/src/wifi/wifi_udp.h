#pragma once

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "packet_sink.h"
#include "protocol.h"

// WiFi UDP transport: listens for text commands and sends binary packets to
// the peer that sent the last command.
class WifiUdp : public PacketSink {
public:
  // Starts WiFi STA in the background. Returns false only when credentials
  // are empty (WiFi disabled). poll() reports readiness and keeps retrying.
  bool begin(const char* ssid, const char* password, uint16_t port,
             uint32_t reconnectIntervalMs);

  // Reads one command datagram. Returns its length, or 0 if none.
  // Also maintains the connection and re-binds UDP after reconnects.
  int poll(char* buf, size_t maxLen);

  bool send(const uint8_t* data, size_t len) override;
  bool sendTo(IPAddress ip, uint16_t port, const uint8_t* data, size_t len);

  IPAddress peerIp() const { return peerIp_; }
  uint16_t peerPort() const { return peerPort_; }

private:
  bool sendLocked(IPAddress ip, uint16_t port, const uint8_t* data, size_t len);
  bool bindSocketLocked();
  void maintain();

  WiFiUDP udp_;
  SemaphoreHandle_t udpMutex_ = nullptr;
  IPAddress peerIp_;
  IPAddress lastIp_;
  uint16_t peerPort_ = 0;
  uint16_t port_ = 0;
  uint32_t reconnectIntervalMs_ = 5000;
  uint32_t lastReconnectMs_ = 0;
  uint32_t lastBindAttemptMs_ = 0;
  bool hasPeer_ = false;
  bool enabled_ = false;
  bool socketBound_ = false;
  volatile bool ready_ = false;
};

// Print that buffers reply data and sends it in <= one-datagram chunks.
class UdpReply : public Print {
public:
  explicit UdpReply(WifiUdp& wifi) : wifi_(wifi) {}
  void reset(IPAddress ip, uint16_t port) {
    ip_ = ip;
    port_ = port;
    len_ = 0;
  }

  size_t write(uint8_t c) override;
  size_t write(const uint8_t* data, size_t len) override;
  void flush();

private:
  WifiUdp& wifi_;
  IPAddress ip_;
  uint16_t port_;
  // Fits a full binary FILE_DUMP packet (header + offset + chunk + CRC).
  char buf_[sizeof(PacketHeader) + 4 + PKT_DUMP_MAX_CHUNK + PKT_CRC_SIZE];
  size_t len_ = 0;
};
