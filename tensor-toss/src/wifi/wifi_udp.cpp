#include "wifi_udp.h"

bool WifiUdp::begin(const char* ssid, const char* password, uint16_t port,
                    uint32_t connectTimeoutMs) {
  udpMutex_ = xSemaphoreCreateMutex();
  if (udpMutex_ == nullptr) return false;
  if (ssid == nullptr || ssid[0] == '\0') return false;

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(ssid, password);

  const uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - start >= connectTimeoutMs) return false;
    delay(100);
  }

  if (!udp_.begin(port)) return false;
  ready_ = true;
  return true;
}

int WifiUdp::poll(char* buf, size_t maxLen) {
  if (!ready_) return 0;
  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  int n = udp_.parsePacket();
  if (n <= 0) {
    xSemaphoreGive(udpMutex_);
    return 0;
  }
  const IPAddress fromIp = udp_.remoteIP();
  const uint16_t fromPort = udp_.remotePort();
  n = static_cast<int>(udp_.read(buf, maxLen));
  if (n > 0) {
    peerIp_ = fromIp;
    peerPort_ = fromPort;
    hasPeer_ = true;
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
  if (!ready_) return false;
  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  const bool ok = hasPeer_ && sendLocked(peerIp_, peerPort_, data, len);
  xSemaphoreGive(udpMutex_);
  return ok;
}

bool WifiUdp::sendTo(IPAddress ip, uint16_t port, const uint8_t* data,
                     size_t len) {
  if (!ready_) return false;
  xSemaphoreTake(udpMutex_, portMAX_DELAY);
  const bool ok = sendLocked(ip, port, data, len);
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
