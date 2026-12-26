#pragma once

#include <Arduino.h>
#include <LittleFS.h>

#include "config.h"
#include "packet_sink.h"
#include "protocol.h"

class Recorder;

// LittleFS-backed recording and chunked export of binary packet streams.
class LocalStore : public PacketSink {
public:
  bool begin();
  bool mounted() const { return mounted_; }
  size_t freeBytes() const;

  bool isSaving() const { return saving_; }
  bool failed() const { return failed_; }
  const String& currentFile() const { return currentName_; }
  size_t currentBytes() const { return bytesWritten_; }
  uint32_t elapsedMs() const;
  uint32_t lastDurationMs() const { return lastDurationMs_; }
  const char* lastError() const { return error_; }

  // Auto-stop is polled from loop(): duration limit, write error or full flash.
  bool start(Recorder& recorder, uint32_t seconds);
  bool stop(Recorder& recorder);
  void poll(Recorder& recorder);

  String filesReply() const;
  bool removeFile(const String& name, String& error);
  bool writeDump(const String& name, size_t offset, size_t length,
                 Print& out, String& error);

  bool send(const uint8_t* data, size_t len) override;
  void flush() override;

private:
  static bool validName(const String& name);
  bool nextName(String& name) const;
  bool flushWriteBuffer();

  bool mounted_ = false;
  volatile bool saving_ = false;
  volatile bool failed_ = false;
  volatile size_t bytesWritten_ = 0;
  size_t maxBytes_ = 0;
  String currentName_;
  File file_;
  uint32_t startMs_ = 0;
  uint32_t durationMs_ = 0;
  uint32_t lastDurationMs_ = 0;
  // Fixed literal message: send() runs in the sender task, commands in loop().
  const char* error_ = "";
  size_t writeBufLen_ = 0;
  uint8_t writeBuf_[config::kLocalWriteBufferBytes] = {};
  uint8_t dumpPacket_[sizeof(PacketHeader) + 4 + PKT_DUMP_MAX_CHUNK + PKT_CRC_SIZE];
};
