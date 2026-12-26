#include "Bmi160.h"

#include <string.h>

namespace {
// Header mode with both accel and gyro at the same ODR stores combined
// 0x8C frames: header + 6 int16 = 13 bytes.
constexpr size_t kCombinedFrameBytes = 13;
constexpr uint32_t kSensorTimeMask = 0xFFFFFF;
constexpr float kSensorTimeHz = 25600.0f;
// Back-to-back SENSORTIME reads are ~3 ticks apart; allow for preemption.
constexpr uint32_t kSensorTimeMaxStepTicks = 16;
constexpr uint8_t kSensorTimeRetries = 4;
constexpr uint8_t kFifoLengthRetries = 4;
// Diagnostic FIFO fill window, ms. At 800 Hz this gives ~48 combined frames.
constexpr uint32_t kDiagFifoFillMs = 60;
}  // namespace

// ============================================================
//  Публичные методы
// ============================================================

void Bmi160::prepareCs(uint8_t csPin) {
  pinMode(csPin, OUTPUT);
  digitalWrite(csPin, HIGH);
}

bool Bmi160::begin(SPIClass& spi, uint8_t csPin, uint32_t spiClockHz,
                   const SensorConfig& cfg) {
  spi_ = &spi;
  csPin_ = csPin;
  spiClockHz_ = spiClockHz;
  cfg_ = cfg;

  prepareCs(csPin_);

  // 1. После включения BMI160 в I2C-режиме: фиктивное чтение переключает в SPI
  readReg(BMI160_REG_SPI_DUMMY);
  delay(BMI160_DELAY_SPI_MODE_MS);

  // 2. Сброс (в SPI-режиме команда уже доходит до датчика)
  writeReg(BMI160_REG_CMD, BMI160_CMD_SOFT_RESET);
  delay(BMI160_DELAY_SOFT_RESET_MS);

  // 3. После сброса интерфейс снова в I2C — повторное фиктивное чтение
  readReg(BMI160_REG_SPI_DUMMY);
  delay(BMI160_DELAY_SPI_MODE_MS);

  // 4. Это точно BMI160?
  if (readChipId() != BMI160_CHIP_ID_VALUE) return false;

  // 5. Включение акселерометра и гироскопа
  writeReg(BMI160_REG_CMD, BMI160_CMD_ACC_NORMAL);
  delay(BMI160_DELAY_ACC_START_MS);
  writeReg(BMI160_REG_CMD, BMI160_CMD_GYR_NORMAL);
  delay(BMI160_DELAY_GYR_START_MS);

  // 6. Диапазоны, частота выдачи, фильтры
  return applyConfig(cfg_);
}

bool Bmi160::applyConfig(const SensorConfig& cfg) {
  cfg_ = cfg;
  const uint8_t odr = static_cast<uint8_t>(cfg.odr);
  const uint8_t accConf =
      (static_cast<uint8_t>(cfg.accFilter) << BMI160_ACC_BWP_SHIFT) | odr;
  const uint8_t gyrConf =
      (static_cast<uint8_t>(cfg.gyrFilter) << BMI160_GYR_BWP_SHIFT) | odr;
  uint8_t fifoCfg = BMI160_FIFO_GYR_EN | BMI160_FIFO_ACC_EN | BMI160_FIFO_HEADER_EN;
  if (cfg.fifoTime) fifoCfg |= BMI160_FIFO_TIME_EN;

  struct RegValue {
    uint8_t reg;
    uint8_t value;
  };
  const RegValue regs[] = {
      {BMI160_REG_ACC_RANGE, static_cast<uint8_t>(cfg.accRange)},
      {BMI160_REG_GYR_RANGE, static_cast<uint8_t>(cfg.gyrRange)},
      {BMI160_REG_ACC_CONF, accConf},
      {BMI160_REG_GYR_CONF, gyrConf},
      {BMI160_REG_FIFO_CONFIG_1, fifoCfg},
  };
  for (const auto& r : regs) writeReg(r.reg, r.value);

  // Readback verifies that every SPI line is alive and the config really stuck.
  bool ok = true;
  for (const auto& r : regs) ok = (readReg(r.reg) == r.value) && ok;

  flushFifo();
  return ok;
}

uint8_t Bmi160::readChipId() {
  return readReg(BMI160_REG_CHIP_ID);
}

uint8_t Bmi160::readChipIdAt(uint32_t clockHz) {
  return readRegEx(BMI160_REG_CHIP_ID, clockHz, BMI160_SPI_MODE);
}

uint8_t Bmi160::probeChipId(SPIClass& spi, uint8_t csPin, uint32_t clockHz,
                            uint8_t mode) {
  Bmi160 probe;
  probe.spi_ = &spi;
  probe.csPin_ = csPin;
  probe.spiClockHz_ = clockHz;
  prepareCs(csPin);
  probe.readRegEx(BMI160_REG_SPI_DUMMY, clockHz, mode);
  delay(BMI160_DELAY_SPI_MODE_MS);
  return probe.readRegEx(BMI160_REG_CHIP_ID, clockHz, mode);
}

void Bmi160::flushFifo() {
  writeReg(BMI160_REG_CMD, BMI160_CMD_FIFO_FLUSH);
  delay(BMI160_DELAY_FIFO_FLUSH_MS);
}

size_t Bmi160::fifoLength() {
  return readFifoLengthStable();
}

size_t Bmi160::readFifoLengthEx(uint32_t clockHz, uint8_t mode) {
  uint8_t b[2] = {0, 0};
  readRegsEx(BMI160_REG_FIFO_LENGTH, b, sizeof(b), clockHz, mode);
  return (static_cast<size_t>(b[0]) | (static_cast<size_t>(b[1]) << 8)) &
         BMI160_FIFO_LENGTH_MASK;
}

size_t Bmi160::readFifoLengthStable() {
  // FIFO_LENGTH is 11 bits across two registers. If the FIFO updates between
  // the two bytes, the value can jump by 256 bytes; require two equal reads.
  uint8_t prev[2] = {0, 0};
  uint8_t cur[2] = {0, 0};
  readRegsEx(BMI160_REG_FIFO_LENGTH, prev, sizeof(prev), spiClockHz_,
             BMI160_SPI_MODE);
  for (uint8_t i = 0; i < kFifoLengthRetries; ++i) {
    readRegsEx(BMI160_REG_FIFO_LENGTH, cur, sizeof(cur), spiClockHz_,
               BMI160_SPI_MODE);
    if (cur[0] == prev[0] && cur[1] == prev[1]) break;
    prev[0] = cur[0];
    prev[1] = cur[1];
  }
  return (static_cast<size_t>(prev[0]) | (static_cast<size_t>(prev[1]) << 8)) &
         BMI160_FIFO_LENGTH_MASK;
}

size_t Bmi160::readFifo(uint8_t* buf, size_t maxLen) {
  size_t n = readFifoLengthStable();
  if (n == 0) return 0;

  if (!cfg_.fifoTime) {
    // Only read complete frames. A frame may be in the middle of being
    // pushed to FIFO; reading a partial frame makes the next read duplicate
    // or corrupt bytes at the packet boundary. Leave the tail for next poll.
    const size_t frames = n / kCombinedFrameBytes;
    const size_t maxFrames = maxLen / kCombinedFrameBytes;
    n = (frames < maxFrames ? frames : maxFrames) * kCombinedFrameBytes;
  } else if (n > maxLen) {
    n = maxLen;
  }
  if (n == 0) return 0;

  // Адрес FIFO_DATA не увеличивается: все байты читаются из него подряд
  readRegs(BMI160_REG_FIFO_DATA, buf, n);
  return n;
}

uint32_t Bmi160::readSensorTimeEx(uint32_t clockHz, uint8_t mode) {
  uint8_t b[3];
  readRegsEx(BMI160_REG_SENSORTIME, b, sizeof(b), clockHz, mode);
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
}

uint32_t Bmi160::readSensorTimeOnce() {
  return readSensorTimeEx(spiClockHz_, BMI160_SPI_MODE);
}

uint32_t Bmi160::readSensorTime() {
  // Reading the 24-bit counter is not atomic: a carry between the bytes yields
  // a value off by 256 or 65536 ticks. Two consecutive reads must advance
  // monotonically by a few ticks; otherwise retry and discard the torn value.
  uint32_t prev = readSensorTimeOnce();
  for (uint8_t i = 0; i < kSensorTimeRetries; ++i) {
    const uint32_t next = readSensorTimeOnce();
    const uint32_t diff = (next - prev) & kSensorTimeMask;
    if (diff <= kSensorTimeMaxStepTicks) return next;
    prev = next;
  }
  return prev;
}

bool Bmi160::diagnose(Print& out, uint32_t slowClockHz, uint32_t fastClockHz,
                      bool full) {
  if (spi_ == nullptr) {
    out.println("#   diagnose: SPI is not bound");
    return false;
  }

  // Probe the same read in both modes BMI160 supports and at slow/fast clocks.
  // Mode3 or slow-only success points to signal integrity rather than a dead bus.
  struct SpiCase {
    uint8_t mode;
    uint32_t clockHz;
  };
  const SpiCase cases[] = {
      {SPI_MODE0, fastClockHz},
      {SPI_MODE0, slowClockHz},
      {SPI_MODE3, fastClockHz},
      {SPI_MODE3, slowClockHz},
  };
  bool first = true;
  uint8_t firstId = 0;
  bool allZero = true;
  bool allFF = true;
  uint8_t workingMode = 0;
  uint32_t workingClock = 0;
  for (const auto& c : cases) {
    const uint8_t id = readRegEx(BMI160_REG_CHIP_ID, c.clockHz, c.mode);
    out.printf("#   spi mode%u @ %lu Hz: chip_id=0x%02X %s\n",
               static_cast<unsigned>(c.mode),
               static_cast<unsigned long>(c.clockHz),
               static_cast<unsigned>(id),
               id == BMI160_CHIP_ID_VALUE ? "ok" : "FAIL (expected 0xD1)");
    if (first) {
      firstId = id;
      first = false;
    }
    if (id != 0x00) allZero = false;
    if (id != 0xFF) allFF = false;
    if (workingClock == 0 && id == BMI160_CHIP_ID_VALUE) {
      workingMode = c.mode;
      workingClock = c.clockHz;
    }
  }
  if (workingClock == 0) {
    if (allZero) {
      out.println("#   -> no response: every read is 0x00, MISO is low while CS is active");
      out.println("#      check 3V3/GND, SCK, MOSI, MISO and CS; MISO idle high does not prove a live sensor");
    } else if (allFF) {
      out.println("#   -> no response: every read is 0xFF, nobody drives MISO (open MISO/unpowered sensor)");
    } else {
      out.printf("#   -> unstable response (first=0x%02X): check common GND, power, short wires, lower SPI clock\n",
                 static_cast<unsigned>(firstId));
    }
    return false;
  }
  if (workingMode != SPI_MODE0 || workingClock != fastClockHz) {
    out.printf("#   -> works only at mode%u, %lu Hz; nominal mode0, %lu Hz failed (wiring/signal issue)\n",
               static_cast<unsigned>(workingMode),
               static_cast<unsigned long>(workingClock),
               static_cast<unsigned long>(fastClockHz));
  }
  if (!full) return true;

  auto rd = [&](uint8_t reg) {
    return readRegEx(reg, workingClock, workingMode);
  };
  const uint8_t pmu = rd(BMI160_REG_PMU_STATUS);
  const uint8_t err = rd(BMI160_REG_ERR_REG);
  const uint8_t status = rd(BMI160_REG_STATUS);
  const uint8_t accConf = rd(BMI160_REG_ACC_CONF);
  const uint8_t accRange = rd(BMI160_REG_ACC_RANGE);
  const uint8_t gyrConf = rd(BMI160_REG_GYR_CONF);
  const uint8_t gyrRange = rd(BMI160_REG_GYR_RANGE);
  const uint8_t fifoCfg = rd(BMI160_REG_FIFO_CONFIG_1);
  const size_t initialFifo = readFifoLengthEx(workingClock, workingMode);
  out.printf("#   regs: PMU_STATUS=0x%02X (acc=%u gyr=%u) ERR_REG=0x%02X STATUS=0x%02X\n",
             static_cast<unsigned>(pmu),
             static_cast<unsigned>(pmu & 0x03u),
             static_cast<unsigned>((pmu >> 2) & 0x03u),
             static_cast<unsigned>(err), static_cast<unsigned>(status));
  out.printf("#         ACC_CONF=0x%02X ACC_RANGE=0x%02X GYR_CONF=0x%02X GYR_RANGE=0x%02X\n",
             static_cast<unsigned>(accConf), static_cast<unsigned>(accRange),
             static_cast<unsigned>(gyrConf), static_cast<unsigned>(gyrRange));
  out.printf("#         FIFO_CONFIG_1=0x%02X FIFO_LENGTH=%u B\n",
             static_cast<unsigned>(fifoCfg),
             static_cast<unsigned>(initialFifo));
  if ((pmu & 0x0Fu) != 0x05u) {
    out.println("#   -> acc/gyro PMU is not normal (expected acc=1, gyr=1): sensor is not sampling");
  }
  if (err != 0) {
    out.printf("#   -> ERR_REG=0x%02X: sensor reports an error\n",
               static_cast<unsigned>(err));
  }

  // Toggle a harmless FIFO bit and restore it: checks that MOSI writes stick.
  const uint8_t fifoTest = fifoCfg ^ BMI160_FIFO_TIME_EN;
  writeRegEx(BMI160_REG_FIFO_CONFIG_1, fifoTest, workingClock, workingMode);
  const uint8_t fifoRead = rd(BMI160_REG_FIFO_CONFIG_1);
  writeRegEx(BMI160_REG_FIFO_CONFIG_1, fifoCfg, workingClock, workingMode);
  const uint8_t fifoRestored = rd(BMI160_REG_FIFO_CONFIG_1);
  out.printf("#   write/read FIFO_CONFIG_1: wrote 0x%02X -> read 0x%02X (expect 0x%02X) %s; restored 0x%02X %s\n",
             static_cast<unsigned>(fifoTest), static_cast<unsigned>(fifoRead),
             static_cast<unsigned>(fifoTest),
             fifoRead == fifoTest ? "ok" : "FAIL",
             static_cast<unsigned>(fifoRestored),
             fifoRestored == fifoCfg ? "ok" : "FAIL");
  if (fifoRead != fifoTest || fifoRestored != fifoCfg) {
    out.println("#   -> SPI writes do not stick (check MOSI/CS/SCK or sensor)");
  }

  // SENSORTIME runs at 25.6 kHz regardless of ODR: 20 ms -> 512 ticks.
  // One torn 24-bit read is possible, so retry the 20 ms pair once before FAIL.
  uint32_t time0 = 0;
  uint32_t time1 = 0;
  uint32_t dticks = 0;
  float dtMs = 0.0f;
  bool timeOk = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    time0 = readSensorTimeEx(workingClock, workingMode);
    delay(20);
    time1 = readSensorTimeEx(workingClock, workingMode);
    dticks = (time1 - time0) & kSensorTimeMask;
    dtMs = static_cast<float>(dticks) / (kSensorTimeHz / 1000.0f);
    timeOk = dtMs > 10.0f && dtMs < 30.0f;
    if (timeOk) break;
  }
  out.printf("#   sensortime: 0x%06lX -> 0x%06lX, +%lu ticks = %.1f ms per 20 ms %s\n",
             static_cast<unsigned long>(time0),
             static_cast<unsigned long>(time1),
             static_cast<unsigned long>(dticks), dtMs,
             timeOk ? "ok" : "FAIL");
  if (!timeOk) {
    out.println("#   -> SENSORTIME does not advance normally (sensor clock/sampling problem)");
  }

  // Flush FIFO, wait, and inspect actual frames: proves the whole data path.
  writeRegEx(BMI160_REG_CMD, BMI160_CMD_FIFO_FLUSH, workingClock, workingMode);
  delay(BMI160_DELAY_FIFO_FLUSH_MS + 1);
  const size_t afterFlush = readFifoLengthEx(workingClock, workingMode);
  delay(kDiagFifoFillMs);
  const size_t fifoLen = readFifoLengthEx(workingClock, workingMode);
  const float odr = odrHz(cfg_.odr);
  const float expectedFrames = odr * static_cast<float>(kDiagFifoFillMs) / 1000.0f;
  out.printf("#   fifo: after flush=%u B, after %lu ms=%u B (~%.1f frames, expected ~%.1f at %.0f Hz)\n",
             static_cast<unsigned>(afterFlush),
             static_cast<unsigned long>(kDiagFifoFillMs),
             static_cast<unsigned>(fifoLen),
             static_cast<float>(fifoLen) / static_cast<float>(kCombinedFrameBytes),
             expectedFrames, odr);
  if (fifoLen == 0) {
    out.println("#   -> FIFO stayed empty: sensor is not producing frames (check PMU_STATUS/ERR_REG/FIFO_CONFIG_1/ODR)");
  } else {
    uint8_t raw[64];
    const size_t got = fifoLen < sizeof(raw) ? fifoLen : sizeof(raw);
    readRegsEx(BMI160_REG_FIFO_DATA, raw, got, workingClock, workingMode);
    out.print("#   fifo bytes:");
    for (size_t i = 0; i < got; ++i) {
      out.printf(" %02X", static_cast<unsigned>(raw[i]));
    }
    out.println();

    size_t pos = 0;
    bool parsed = false;
    while (pos < got) {
      const uint8_t hdr = raw[pos];
      size_t size = 0;
      if (hdr == 0x8C) {
        size = 13;
      } else if (hdr == 0x84 || hdr == 0x88) {
        size = 7;
      } else if (hdr == 0x44) {
        size = 4;
      } else if (hdr == 0x40 || hdr == 0x48) {
        size = 2;
      } else {
        out.printf("#   -> unexpected FIFO header 0x%02X at byte %u (expected 0x8C acc+gyro)\n",
                   static_cast<unsigned>(hdr), static_cast<unsigned>(pos));
        break;
      }
      if (pos + size > got) {
        out.printf("#   -> FIFO header 0x%02X at byte %u, frame truncated in probe\n",
                   static_cast<unsigned>(hdr), static_cast<unsigned>(pos));
        break;
      }
      if (hdr == 0x8C || hdr == 0x84 || hdr == 0x88) {
        int16_t v[6] = {0, 0, 0, 0, 0, 0};
        const size_t count = (hdr == 0x8C) ? 6 : 3;
        memcpy(v, raw + pos + 1, count * sizeof(int16_t));
        if (hdr == 0x8C) {
          out.printf("#   frame0 0x8C: gyro=(%d,%d,%d) acc=(%d,%d,%d) raw LSB\n",
                     v[0], v[1], v[2], v[3], v[4], v[5]);
        } else if (hdr == 0x84) {
          out.printf("#   frame0 0x84: acc=(%d,%d,%d) raw LSB\n", v[0], v[1], v[2]);
        } else {
          out.printf("#   frame0 0x88: gyro=(%d,%d,%d) raw LSB\n", v[0], v[1], v[2]);
        }
        bool allZeroFrame = true;
        for (size_t k = 0; k < count; ++k) allZeroFrame = allZeroFrame && (v[k] == 0);
        if (allZeroFrame) {
          out.println("#   -> first FIFO frame is all zero: sensor returns empty data");
        }
        parsed = true;
        break;
      }
      pos += size;
    }
    if (!parsed && pos >= got) {
      out.println("#   -> FIFO bytes contain no acc/gyro frame (only control/time frames)");
    }
  }
  return true;
}

// ============================================================
//  Низкоуровневый обмен по SPI (приватные методы)
// ============================================================

void Bmi160::writeReg(uint8_t reg, uint8_t value) {
  writeRegEx(reg, value, spiClockHz_, BMI160_SPI_MODE);
}

void Bmi160::writeRegEx(uint8_t reg, uint8_t value, uint32_t clockHz,
                        uint8_t mode) {
  spi_->beginTransaction(SPISettings(clockHz, MSBFIRST, mode));
  digitalWrite(csPin_, LOW);
  spi_->transfer(reg & BMI160_SPI_ADDR_MASK);
  spi_->transfer(value);
  digitalWrite(csPin_, HIGH);
  spi_->endTransaction();
  delayMicroseconds(BMI160_DELAY_AFTER_WRITE_US);
}

uint8_t Bmi160::readReg(uint8_t reg) {
  return readRegAt(reg, spiClockHz_);
}

uint8_t Bmi160::readRegAt(uint8_t reg, uint32_t clockHz) {
  return readRegEx(reg, clockHz, BMI160_SPI_MODE);
}

uint8_t Bmi160::readRegEx(uint8_t reg, uint32_t clockHz, uint8_t mode) {
  uint8_t value = 0;
  readRegsEx(reg, &value, 1, clockHz, mode);
  return value;
}

void Bmi160::readRegs(uint8_t reg, uint8_t* buf, size_t len) {
  readRegsAt(reg, buf, len, spiClockHz_);
}

void Bmi160::readRegsAt(uint8_t reg, uint8_t* buf, size_t len,
                        uint32_t clockHz) {
  readRegsEx(reg, buf, len, clockHz, BMI160_SPI_MODE);
}

void Bmi160::readRegsEx(uint8_t reg, uint8_t* buf, size_t len,
                        uint32_t clockHz, uint8_t mode) {
  if (len == 0) return;
  spi_->beginTransaction(SPISettings(clockHz, MSBFIRST, mode));
  digitalWrite(csPin_, LOW);
  spi_->transfer(reg | BMI160_SPI_READ_BIT);
  memset(buf, 0, len);                 // нули уходят в датчик, ответ записывается на их место
  spi_->transfer(buf, len);
  digitalWrite(csPin_, HIGH);
  spi_->endTransaction();
}
