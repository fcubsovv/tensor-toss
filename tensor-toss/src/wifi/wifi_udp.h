#pragma once

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "packet_sink.h"

// WiFi UDP transport: listens for text commands and sends binary packets to
// the peer that sent the last command.
class WifiUdp : public PacketSink {
public:
  // Starts WiFi STA and waits up to connectTimeoutMs for the first connection.
  // Returns false only when credentials are empty (WiFi disabled). If the AP
  // is not reachable yet, returns true and keeps retrying from poll().
  bool begin(const char* ssid, const char* password, uint16_t port,
             uint32_t connectTimeoutMs, uint32_t reconnectIntervalMs);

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
  volatile bool socketDirty_ = false;
};

// Print that buffers one text reply and sends it as a single UDP datagram.
class UdpReply : public Print {
public:
  UdpReply(WifiUdp& wifi, IPAddress ip, uint16_t port)
      : wifi_(wifi), ip_(ip), port_(port) {}

  size_t write(uint8_t c) override;
  size_t write(const uint8_t* data, size_t len) override;
  void flush();

private:
  WifiUdp& wifi_;
  IPAddress ip_;
  uint16_t port_;
  char buf_[192];
  size_t len_ = 0;
};
