#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "bmi160_regs.h"
#include "sensor_config.h"

class Bmi160 {
public:
  // Must be called for every CS pin before the first SPI transaction.
  static void prepareCs(uint8_t csPin);

  // Reset, switch to SPI, verify CHIP_ID, start acc+gyro, apply cfg and
  // read it back.
  bool begin(SPIClass& spi, uint8_t csPin, uint32_t spiClockHz,
             const SensorConfig& cfg);
  bool applyConfig(const SensorConfig& cfg);

  uint8_t  readChipId();
  uint8_t  readChipIdAt(uint32_t clockHz);
  // Reads CHIP_ID on an arbitrary CS pin after the SPI mode dummy read.
  // Does not reset the sensor, so probing a working CS pin is harmless.
  static uint8_t probeChipId(SPIClass& spi, uint8_t csPin, uint32_t clockHz);
  void     flushFifo();
  size_t   readFifo(uint8_t* buf, size_t maxLen);
  uint32_t readSensorTime();

private:
  void    writeReg(uint8_t reg, uint8_t value);
  uint8_t readReg(uint8_t reg);
  uint8_t readRegAt(uint8_t reg, uint32_t clockHz);
  void    readRegs(uint8_t reg, uint8_t* buf, size_t len);
  void    readRegsAt(uint8_t reg, uint8_t* buf, size_t len, uint32_t clockHz);

  SPIClass*    spi_ = nullptr;
  uint8_t      csPin_ = 0;
  uint32_t     spiClockHz_ = 8000000;
  SensorConfig cfg_;
};
