#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "bmi160_regs.h"

enum class AccRange : uint8_t {
  G2  = BMI160_ACC_RANGE_2G,
  G4  = BMI160_ACC_RANGE_4G,
  G8  = BMI160_ACC_RANGE_8G,
  G16 = BMI160_ACC_RANGE_16G,
};

enum class GyrRange : uint8_t {
  DPS2000 = BMI160_GYR_RANGE_2000DPS,
  DPS1000 = BMI160_GYR_RANGE_1000DPS,
  DPS500  = BMI160_GYR_RANGE_500DPS,
  DPS250  = BMI160_GYR_RANGE_250DPS,
  DPS125  = BMI160_GYR_RANGE_125DPS,
};

enum class Odr : uint8_t {
  HZ25   = BMI160_ODR_25HZ,
  HZ50   = BMI160_ODR_50HZ,
  HZ100  = BMI160_ODR_100HZ,
  HZ200  = BMI160_ODR_200HZ,
  HZ400  = BMI160_ODR_400HZ,
  HZ800  = BMI160_ODR_800HZ,
  HZ1600 = BMI160_ODR_1600HZ,
};

enum class Filter : uint8_t {
  OSR4   = BMI160_BWP_OSR4,
  OSR2   = BMI160_BWP_OSR2,
  NORMAL = BMI160_BWP_NORMAL,
};

// Runtime-configurable sensor settings (shared by all sensors).
struct SensorConfig {
  AccRange accRange  = AccRange::G16;
  GyrRange gyrRange  = GyrRange::DPS2000;
  Odr      odr       = Odr::HZ800;
  Filter   accFilter = Filter::NORMAL;
  Filter   gyrFilter = Filter::NORMAL;
  bool     fifoTime  = false;
};

float accLsbPerG(AccRange range);
float gyrLsbPerDps(GyrRange range);
float odrHz(Odr odr);

// Text form used by the USB command interface, e.g.:
// "odr=800 acc=16g gyr=2000dps acc_filter=normal gyr_filter=normal fifo_time=0"
String formatSensorConfig(const SensorConfig& cfg);
bool applyConfigToken(SensorConfig& cfg, const char* key, const char* value);

class Bmi160 {
public:
  // Must be called for every CS pin before the first SPI transaction.
  static void prepareCs(uint8_t csPin);

  // Reset, switch to SPI, verify CHIP_ID, start acc+gyro, apply cfg and read it back.
  bool begin(SPIClass& spi, uint8_t csPin, uint32_t spiClockHz, const SensorConfig& cfg);
  bool applyConfig(const SensorConfig& cfg);

  uint8_t  readChipId();
  void     flushFifo();
  size_t   readFifo(uint8_t* buf, size_t maxLen);
  uint32_t readSensorTime();

  const SensorConfig& config() const { return cfg_; }

private:
  void    writeReg(uint8_t reg, uint8_t value);
  uint8_t readReg(uint8_t reg);
  void    readRegs(uint8_t reg, uint8_t* buf, size_t len);

  SPIClass*    spi_ = nullptr;
  uint8_t      csPin_ = 0;
  uint32_t     spiClockHz_ = 8000000;
  SensorConfig cfg_;
};
