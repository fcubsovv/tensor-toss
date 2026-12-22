#include "wifi_udp.h"

bool WifiUdp::begin(const char* ssid, const char* password, uint16_t port,
                    uint32_t connectTimeoutMs, uint32_t reconnectIntervalMs) {
  if (ssid == nullptr || ssid[0] == '\0') return false;
  udpMutex_ = xSemaphoreCreateMutex();
  if (udpMutex_ == nullptr) return false;

  port_ = port;
  reconnectIntervalMs_ = reconnectIntervalMs;

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);
  enabled_ = true;

  const uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED &&
         (millis() - start) < connectTimeoutMs) {
    delay(50);
  }

  if (WiFi.status() == WL_CONNECTED) {
    xSemaphoreTake(udpMutex_, portMAX_DELAY);
    const bool bound = bindSocketLocked();
    xSemaphoreGive(udpMutex_);
    if (bound) {
      ready_ = true;
      lastIp_ = WiFi.localIP();
      Serial.print("# wifi ready: ");
      Serial.print(lastIp_.toString());
      Serial.print(" port ");
      Serial.println(port_);
    }
  } else {
    lastReconnectMs_ = millis();
    Serial.println("# wifi connecting; will retry");
  }
  return true;
}

bool WifiUdp::bindSocketLocked() {
  if (socketBound_) return true;
  if (udp_.begin(port_) == 0) return false;
  socketBound_ = true;
  socketDirty_ = false;
  return true;
}

void WifiUdp::maintain() {
  if (!enabled_) return;
  const bool connected = (WiFi.status() == WL_CONNECTED);
  const uint32_t now = millis();

  if (!connected) {
    if (ready_) {
      ready_ = false;
      xSemaphoreTake(udpMutex_, portMAX_DELAY);
      udp_.stop();
      socketBound_ = false;
      socketDirty_ = false;
      xSemaphoreGive(udpMutex_);
      lastReconnectMs_ = now;
      Serial.println("# wifi lost; reconnecting");
    }
    if (now - lastReconnectMs_ >= reconnectIntervalMs_) {
      lastReconnectMs_ = now;
      WiFi.reconnect();
    }
    return;
  }

  const bool needBind = !ready_ || socketDirty_;
  if (needBind) {
    if (!ready_ && lastBindAttemptMs_ != 0 &&
        now - lastBindAttemptMs_ < reconnectIntervalMs_) {
      return;
    }
    lastBindAttemptMs_ = now;
    xSemaphoreTake(udpMutex_, portMAX_DELAY);
    if (socketBound_ && (socketDirty_ || !ready_)) {
      udp_.stop();
      socketBound_ = false;
    }
    const bool bound = bindSocketLocked();
    xSemaphoreGive(udpMutex_);
    if (!bound) {
      ready_ = false;
      return;
    }

    const IPAddress ip = WiFi.localIP();
    if (!ready_) {
      ready_ = true;
      lastIp_ = ip;
      Serial.print("# wifi ready: ");
      Serial.print(ip.toString());
      Serial.print(" port ");
      Serial.println(port_);
    } else if (ip != lastIp_) {
      lastIp_ = ip;
      Serial.print("# wifi ip: ");
      Serial.println(ip.toString());
    }
    return;
  }

  const IPAddress ip = WiFi.localIP();
  if (ip != lastIp_) {
    lastIp_ = ip;
    Serial.print("# wifi ip: ");
    Serial.println(ip.toString());
  }
}

int WifiUdp::poll(char* buf, size_t maxLen) {
  if (!enabled_) return 0;
  maintain();
  if (!ready_) return 0;

  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  int n = 0;
  if (socketBound_) {
    n = udp_.parsePacket();
    if (n > 0) {
      const IPAddress fromIp = udp_.remoteIP();
      const uint16_t fromPort = udp_.remotePort();
      n = static_cast<int>(udp_.read(buf, maxLen));
      if (n > 0) {
        peerIp_ = fromIp;
        peerPort_ = fromPort;
        hasPeer_ = true;
      }
    }
  }
  xSemaphoreGive(udpMutex_);
  return n;
}

bool WifiUdp::sendLocked(IPAddress ip, uint16_t port, const uint8_t* data,
                         size_t len) {
  if (!udp_.beginPacket(ip, port)) return false;
  udp_.write(data, len);
  return udp_.endPacket() != 0;
}

bool WifiUdp::send(const uint8_t* data, size_t len) {
  if (!ready_ || WiFi.status() != WL_CONNECTED) return false;
  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  bool ok = false;
  if (ready_ && socketBound_ && hasPeer_) {
    ok = sendLocked(peerIp_, peerPort_, data, len);
    if (!ok) socketDirty_ = true;
  }
  xSemaphoreGive(udpMutex_);
  return ok;
}

bool WifiUdp::sendTo(IPAddress ip, uint16_t port, const uint8_t* data,
                     size_t len) {
  if (!ready_) return false;
  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  const bool ok = socketBound_ && sendLocked(ip, port, data, len);
  xSemaphoreGive(udpMutex_);
  return ok;
}

size_t UdpReply::write(uint8_t c) {
  if (len_ < sizeof(buf_)) buf_[len_++] = static_cast<char>(c);
  return 1;
}

size_t UdpReply::write(const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len && len_ < sizeof(buf_); ++i) {
    buf_[len_++] = static_cast<char>(data[i]);
  }
  return len;
}

void UdpReply::flush() {
  if (len_ == 0) return;
  wifi_.sendTo(ip_, port_, reinterpret_cast<const uint8_t*>(buf_), len_);
  len_ = 0;
}
