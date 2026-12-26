#include "local_store.h"

#include <stdio.h>
#include <string.h>

#include "bmi160/sensor_config.h"
#include "config.h"
#include "protocol.h"
#include "recorder/recorder.h"

namespace {
constexpr size_t kCombinedFrameBytes = 13;
// FIFO time frame: header 0x44 + 24-bit SENSORTIME.
constexpr size_t kFifoTimeFrameBytes = 4;
// Reserve ~8% for LittleFS metadata and the START/STOP packets.
constexpr float kFlashSafetyFactor = 1.08f;
constexpr size_t kFlashReserveBytes = 8 * 1024;
// VFSFileImpl opens stdio with a 4 KB buffer; don't start near OOM.
constexpr size_t kMinFreeHeapForSave = 16 * 1024;
constexpr size_t kMinLargestBlockForSave = 8 * 1024;
}  // namespace

bool LocalStore::begin() {
  // Default Arduino partition table has a "spiffs" data partition (1.4 MB);
  // LittleFS can use it without a custom partition table.
  mounted_ = LittleFS.begin(true, "/littlefs", 10, "spiffs");
  return mounted_;
}

size_t LocalStore::freeBytes() const {
  if (!mounted_) return 0;
  const size_t total = LittleFS.totalBytes();
  const size_t used = LittleFS.usedBytes();
  return total > used ? total - used : 0;
}

uint32_t LocalStore::elapsedMs() const {
  return saving_ ? millis() - startMs_ : lastDurationMs_;
}

bool LocalStore::validName(const String& name) {
  if (name.length() == 0 || name.length() > 32) return false;
  if (name == "." || name == "..") return false;
  for (size_t i = 0; i < name.length(); ++i) {
    const char c = name[i];
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                    c == '.';
    if (!ok) return false;
  }
  return true;
}

bool LocalStore::nextName(String& name) const {
  unsigned maxIndex = 0;
  File root = LittleFS.open("/");
  if (!root) return false;
  // Имена читаем без openNextFile(): не открываем каждый старый файл и не
  // выделяем под него stdio-буфер 4 КБ.
  while (true) {
    bool isDir = false;
    String path = root.getNextFileName(&isDir);
    if (path.length() == 0) break;
    if (isDir) continue;
    const char* raw = path.c_str();
    const char* base = raw[0] == '/' ? raw + 1 : raw;
    unsigned index = 0;
    char tail[8] = "";
    if (sscanf(base, "rec_%u.bin%7c", &index, tail) == 1 && index > maxIndex) {
      maxIndex = index;
    }
  }
  root.close();
  if (maxIndex >= 999) return false;
  char buf[20];
  snprintf(buf, sizeof(buf), "rec_%03u.bin", maxIndex + 1);
  name = buf;
  return true;
}

bool LocalStore::start(Recorder& recorder, uint32_t seconds) {
  if (!mounted_) {
    error_ = "flash not mounted";
    return false;
  }
  if (saving_ || recorder.isRecording()) {
    error_ = "busy";
    return false;
  }
  if (!recorder.isReady()) {
    error_ = "recorder not ready";
    return false;
  }
  if (seconds == 0) seconds = config::kLocalSaveSeconds;
  if (seconds > config::kLocalMaxSaveSeconds) {
    error_ = "too long";
    return false;
  }
  if (ESP.getFreeHeap() < kMinFreeHeapForSave ||
      ESP.getMaxAllocHeap() < kMinLargestBlockForSave) {
    error_ = "low heap";
    return false;
  }

  const float odr = odrHz(recorder.config().odr);
  uint8_t active = recorder.activeMask();
  uint8_t activeCount = 0;
  while (active) {
    activeCount += active & 1u;
    active >>= 1;
  }
  const size_t frameBytes =
      kCombinedFrameBytes +
      (recorder.config().fifoTime ? kFifoTimeFrameBytes : 0);
  const float packetsPerSec = 1000.0f / config::kPollPeriodMs;
  const float bytesPerSec =
      activeCount * (static_cast<float>(frameBytes) * odr +
                     packetsPerSec * (sizeof(PacketHeader) + PKT_CRC_SIZE));
  const size_t need = static_cast<size_t>(
      bytesPerSec * seconds * kFlashSafetyFactor) + kFlashReserveBytes;
  if (freeBytes() < need) {
    error_ = "flash full";
    return false;
  }

  String name;
  if (!nextName(name)) {
    error_ = "no free file name";
    return false;
  }
  String path = "/";
  path += name;
  file_ = LittleFS.open(path, "w");
  if (!file_) {
    error_ = "cannot create file";
    return false;
  }

  currentName_ = name;
  bytesWritten_ = 0;
  writeBufLen_ = 0;
  const size_t freeAfterOpen = freeBytes();
  maxBytes_ = freeAfterOpen > kFlashReserveBytes
                  ? freeAfterOpen - kFlashReserveBytes
                  : 0;
  failed_ = false;
  error_ = "";
  startMs_ = millis();
  durationMs_ = seconds * 1000u;
  saving_ = true;

  if (!recorder.start(this)) {
    saving_ = false;
    file_.close();
    LittleFS.remove(path);
    error_ = "start failed";
    return false;
  }
  return true;
}

bool LocalStore::stop(Recorder& recorder) {
  if (!saving_) return false;
  // Keep saving_ true while Recorder drains; send() must write STOP too.
  recorder.stop();
  flushWriteBuffer();
  if (file_) {
    file_.flush();
    file_.close();
  }
  lastDurationMs_ = millis() - startMs_;
  saving_ = false;
  return !failed_;
}

void LocalStore::poll(Recorder& recorder) {
  if (!saving_) return;
  const bool limitHit = millis() - startMs_ >= durationMs_;
  if (!limitHit && !failed_) return;

  const String name = currentName_;
  const bool ok = stop(recorder);
  if (!ok) {
    Serial.printf("# save failed: %s file=%s bytes=%u\n", error_,
                  name.c_str(), static_cast<unsigned>(bytesWritten_));
  } else {
    Serial.printf("# save done: file=%s bytes=%u duration_ms=%lu\n",
                  name.c_str(), static_cast<unsigned>(bytesWritten_),
                  static_cast<unsigned long>(lastDurationMs_));
  }
}

String LocalStore::filesReply() const {
  String reply = "OK free=";
  reply += static_cast<unsigned long>(freeBytes());
  reply += " files=";
  if (mounted_) {
    File root = LittleFS.open("/");
    bool first = true;
    if (root) {
      File entry = root.openNextFile();
      while (entry) {
        if (!entry.isDirectory()) {
          const char* raw = entry.name();
          const char* base = raw[0] == '/' ? raw + 1 : raw;
          if (!first) reply += ',';
          reply += base;
          reply += ':';
          reply += static_cast<unsigned long>(entry.size());
          first = false;
        }
        entry = root.openNextFile();
      }
      root.close();
    }
  }
  return reply;
}

bool LocalStore::removeFile(const String& name, String& error) {
  if (!mounted_) {
    error = "flash not mounted";
    return false;
  }
  if (saving_) {
    error = "busy";
    return false;
  }
  if (!validName(name)) {
    error = "bad name";
    return false;
  }
  String path = "/";
  path += name;
  if (!LittleFS.exists(path)) {
    error = "not found";
    return false;
  }
  if (!LittleFS.remove(path)) {
    error = "remove failed";
    return false;
  }
  return true;
}

bool LocalStore::writeDump(const String& name, size_t offset, size_t length,
                           Print& out, String& error) {
  if (!mounted_) {
    error = "flash not mounted";
    return false;
  }
  if (saving_) {
    error = "busy";
    return false;
  }
  if (!validName(name)) {
    error = "bad name";
    return false;
  }
  if (length == 0 || length > PKT_DUMP_MAX_CHUNK) {
    error = "bad length";
    return false;
  }
  String path = "/";
  path += name;
  File file = LittleFS.open(path, "r");
  if (!file) {
    error = "not found";
    return false;
  }
  const size_t size = file.size();
  if (offset >= size) {
    file.close();
    error = "bad offset";
    return false;
  }
  if (length > size - offset) length = size - offset;
  if (!file.seek(offset)) {
    file.close();
    error = "seek failed";
    return false;
  }

  uint8_t* packet = dumpPacket_;
  uint8_t* payload = packet + sizeof(PacketHeader);
  const uint32_t off32 = static_cast<uint32_t>(offset);
  memcpy(payload, &off32, sizeof(off32));
  const size_t got = file.read(payload + 4, length);
  file.close();
  if (got == 0) {
    error = "read failed";
    return false;
  }

  PacketHeader h{};
  h.magic = PKT_MAGIC;
  h.type = PKT_TYPE_FILE_DUMP;
  h.sensor = PKT_SENSOR_NONE;
  h.seq = off32;
  h.payloadLen = static_cast<uint16_t>(4 + got);
  memcpy(packet, &h, sizeof(h));
  const size_t body = sizeof(h) + 4 + got;
  const uint16_t crc = pktCrc16(packet, body);
  memcpy(packet + body, &crc, sizeof(crc));
  const size_t total = body + PKT_CRC_SIZE;
  if (out.write(packet, total) != total) {
    error = "send failed";
    return false;
  }
  return true;
}

bool LocalStore::flushWriteBuffer() {
  if (writeBufLen_ == 0) return !failed_;
  const size_t pending = writeBufLen_;
  writeBufLen_ = 0;
  if (failed_) return false;
  if (bytesWritten_ > maxBytes_ || pending > maxBytes_ - bytesWritten_) {
    error_ = "flash full";
    failed_ = true;
    return false;
  }
  const size_t written = file_.write(writeBuf_, pending);
  bytesWritten_ = bytesWritten_ + written;
  if (written != pending) {
    error_ = "write failed";
    failed_ = true;
    return false;
  }
  return true;
}

bool LocalStore::send(const uint8_t* data, size_t len) {
  if (!saving_) return true;
  if (failed_) return true;
  if (len == 0) return true;
  size_t offset = 0;
  while (offset < len) {
    const size_t space = sizeof(writeBuf_) - writeBufLen_;
    size_t chunk = len - offset;
    if (chunk > space) chunk = space;
    memcpy(writeBuf_ + writeBufLen_, data + offset, chunk);
    writeBufLen_ += chunk;
    offset += chunk;
    if (writeBufLen_ == sizeof(writeBuf_) && !flushWriteBuffer()) break;
  }
  return true;
}

void LocalStore::flush() {
  flushWriteBuffer();
  if (file_) file_.flush();
}
