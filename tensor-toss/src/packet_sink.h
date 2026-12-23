#pragma once

#include <stddef.h>
#include <stdint.h>

// Destination for framed binary packets produced by Recorder.
class PacketSink {
public:
  virtual ~PacketSink() = default;
  virtual bool send(const uint8_t* data, size_t len) = 0;
  virtual void flush() {}
};
