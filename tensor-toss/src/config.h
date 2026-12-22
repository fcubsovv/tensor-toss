#pragma once

#include "recorder.h"

// Board wiring and firmware defaults. Change here, not in the logic.
namespace config {

constexpr int8_t  kSckPin  = 18;
constexpr int8_t  kMisoPin = 19;
constexpr int8_t  kMosiPin = 23;

constexpr uint8_t kSensorCount = 3;
constexpr uint8_t kCsPins[kSensorCount] = {16, 17, 21};

constexpr uint32_t kSpiClockHz    = 1000000;
constexpr uint32_t kSerialBaud    = 921600;
constexpr uint32_t kSerialTxBuffer = 8192;
constexpr uint32_t kPollPeriodMs  = 20;
constexpr size_t   kQueueBytes    = 64 * 1024;

inline RecorderConfig makeRecorderConfig() {
  RecorderConfig cfg;
  cfg.sckPin = kSckPin;
  cfg.misoPin = kMisoPin;
  cfg.mosiPin = kMosiPin;
  cfg.sensorCount = kSensorCount;
  for (uint8_t i = 0; i < kSensorCount; ++i) cfg.csPins[i] = kCsPins[i];
  cfg.spiClockHz = kSpiClockHz;
  cfg.serialBaud = kSerialBaud;
  cfg.serialTxBuffer = kSerialTxBuffer;
  cfg.pollPeriodMs = kPollPeriodMs;
  cfg.queueBytes = kQueueBytes;
  // cfg.sensor keeps SensorConfig defaults: 800 Hz, 16g, 2000dps, normal, no FIFO time.
  return cfg;
}

}  // namespace config
