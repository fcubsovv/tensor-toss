#include "Bmi160.h"

float accLsbPerG(AccRange range) {
  switch (range) {
    case AccRange::G2:  return BMI160_ACC_LSB_PER_G_2G;
    case AccRange::G4:  return BMI160_ACC_LSB_PER_G_4G;
    case AccRange::G8:  return BMI160_ACC_LSB_PER_G_8G;
    case AccRange::G16: return BMI160_ACC_LSB_PER_G_16G;
  }
  return BMI160_ACC_LSB_PER_G_16G;
}

float gyrLsbPerDps(GyrRange range) {
  switch (range) {
    case GyrRange::DPS2000: return BMI160_GYR_LSB_PER_DPS_2000;
    case GyrRange::DPS1000: return BMI160_GYR_LSB_PER_DPS_1000;
    case GyrRange::DPS500:  return BMI160_GYR_LSB_PER_DPS_500;
    case GyrRange::DPS250:  return BMI160_GYR_LSB_PER_DPS_250;
    case GyrRange::DPS125:  return BMI160_GYR_LSB_PER_DPS_125;
  }
  return BMI160_GYR_LSB_PER_DPS_2000;
}

float odrHz(Odr odr) {
  switch (odr) {
    case Odr::HZ25:   return 25.0f;
    case Odr::HZ50:   return 50.0f;
    case Odr::HZ100:  return 100.0f;
    case Odr::HZ200:  return 200.0f;
    case Odr::HZ400:  return 400.0f;
    case Odr::HZ800:  return 800.0f;
    case Odr::HZ1600: return 1600.0f;
  }
  return 800.0f;
}

static bool parseOdr(const char* s, Odr& out) {
  if (strcmp(s, "25") == 0)   { out = Odr::HZ25;   return true; }
  if (strcmp(s, "50") == 0)   { out = Odr::HZ50;   return true; }
  if (strcmp(s, "100") == 0)  { out = Odr::HZ100;  return true; }
  if (strcmp(s, "200") == 0)  { out = Odr::HZ200;  return true; }
  if (strcmp(s, "400") == 0)  { out = Odr::HZ400;  return true; }
  if (strcmp(s, "800") == 0)  { out = Odr::HZ800;  return true; }
  if (strcmp(s, "1600") == 0) { out = Odr::HZ1600; return true; }
  return false;
}

static bool parseAccRange(const char* s, AccRange& out) {
  if (strcmp(s, "2g") == 0)  { out = AccRange::G2;  return true; }
  if (strcmp(s, "4g") == 0)  { out = AccRange::G4;  return true; }
  if (strcmp(s, "8g") == 0)  { out = AccRange::G8;  return true; }
  if (strcmp(s, "16g") == 0) { out = AccRange::G16; return true; }
  return false;
}

static bool parseGyrRange(const char* s, GyrRange& out) {
  if (strcmp(s, "125dps") == 0)  { out = GyrRange::DPS125;  return true; }
  if (strcmp(s, "250dps") == 0)  { out = GyrRange::DPS250;  return true; }
  if (strcmp(s, "500dps") == 0)  { out = GyrRange::DPS500;  return true; }
  if (strcmp(s, "1000dps") == 0) { out = GyrRange::DPS1000; return true; }
  if (strcmp(s, "2000dps") == 0) { out = GyrRange::DPS2000; return true; }
  return false;
}

static bool parseFilter(const char* s, Filter& out) {
  if (strcmp(s, "osr4") == 0)   { out = Filter::OSR4;   return true; }
  if (strcmp(s, "osr2") == 0)   { out = Filter::OSR2;   return true; }
  if (strcmp(s, "normal") == 0) { out = Filter::NORMAL; return true; }
  return false;
}

static const char* accRangeName(AccRange r) {
  switch (r) {
    case AccRange::G2:  return "2g";
    case AccRange::G4:  return "4g";
    case AccRange::G8:  return "8g";
    case AccRange::G16: return "16g";
  }
  return "?";
}

static const char* gyrRangeName(GyrRange r) {
  switch (r) {
    case GyrRange::DPS2000: return "2000dps";
    case GyrRange::DPS1000: return "1000dps";
    case GyrRange::DPS500:  return "500dps";
    case GyrRange::DPS250:  return "250dps";
    case GyrRange::DPS125:  return "125dps";
  }
  return "?";
}

static const char* filterName(Filter f) {
  switch (f) {
    case Filter::OSR4:   return "osr4";
    case Filter::OSR2:   return "osr2";
    case Filter::NORMAL: return "normal";
  }
  return "?";
}

String formatSensorConfig(const SensorConfig& cfg) {
  String s;
  s.reserve(96);
  s += "odr=";
  s += String((unsigned)odrHz(cfg.odr));
  s += " acc=";
  s += accRangeName(cfg.accRange);
  s += " gyr=";
  s += gyrRangeName(cfg.gyrRange);
  s += " acc_filter=";
  s += filterName(cfg.accFilter);
  s += " gyr_filter=";
  s += filterName(cfg.gyrFilter);
  s += " fifo_time=";
  s += cfg.fifoTime ? "1" : "0";
  return s;
}

bool applyConfigToken(SensorConfig& cfg, const char* key, const char* value) {
  if (strcmp(key, "odr") == 0)        return parseOdr(value, cfg.odr);
  if (strcmp(key, "acc") == 0)        return parseAccRange(value, cfg.accRange);
  if (strcmp(key, "gyr") == 0)        return parseGyrRange(value, cfg.gyrRange);
  if (strcmp(key, "acc_filter") == 0) return parseFilter(value, cfg.accFilter);
  if (strcmp(key, "gyr_filter") == 0) return parseFilter(value, cfg.gyrFilter);
  if (strcmp(key, "fifo_time") == 0) {
    if (strcmp(value, "0") == 0) { cfg.fifoTime = false; return true; }
    if (strcmp(value, "1") == 0) { cfg.fifoTime = true;  return true; }
    return false;
  }
  return false;
}

void Bmi160::prepareCs(uint8_t csPin) {
  pinMode(csPin, OUTPUT);
  digitalWrite(csPin, HIGH);
}

bool Bmi160::begin(SPIClass& spi, uint8_t csPin, uint32_t spiClockHz, const SensorConfig& cfg) {
  spi_ = &spi;
  csPin_ = csPin;
  spiClockHz_ = spiClockHz;
  cfg_ = cfg;

  prepareCs(csPin_);

  // Standard Bosch sequence: soft reset, then dummy read of 0x7F to switch to SPI.
  writeReg(BMI160_REG_CMD, BMI160_CMD_SOFT_RESET);
  delay(BMI160_DELAY_SOFT_RESET_MS);
  readReg(BMI160_REG_SPI_DUMMY);
  delay(BMI160_DELAY_SPI_MODE_MS);

  if (readChipId() != BMI160_CHIP_ID_VALUE) return false;

  writeReg(BMI160_REG_CMD, BMI160_CMD_ACC_NORMAL);
  delay(BMI160_DELAY_ACC_START_MS);
  writeReg(BMI160_REG_CMD, BMI160_CMD_GYR_NORMAL);
  delay(BMI160_DELAY_GYR_START_MS);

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

  writeReg(BMI160_REG_ACC_RANGE, static_cast<uint8_t>(cfg.accRange));
  writeReg(BMI160_REG_GYR_RANGE, static_cast<uint8_t>(cfg.gyrRange));
  writeReg(BMI160_REG_ACC_CONF, accConf);
  writeReg(BMI160_REG_GYR_CONF, gyrConf);
  writeReg(BMI160_REG_FIFO_CONFIG_1, fifoCfg);

  // Readback verifies that every SPI line is alive and the config really stuck.
  const bool ok =
      readReg(BMI160_REG_ACC_RANGE) == static_cast<uint8_t>(cfg.accRange) &&
      readReg(BMI160_REG_GYR_RANGE) == static_cast<uint8_t>(cfg.gyrRange) &&
      readReg(BMI160_REG_ACC_CONF) == accConf &&
      readReg(BMI160_REG_GYR_CONF) == gyrConf &&
      readReg(BMI160_REG_FIFO_CONFIG_1) == fifoCfg;

  flushFifo();
  return ok;
}

uint8_t Bmi160::readChipId() {
  return readReg(BMI160_REG_CHIP_ID);
}

void Bmi160::flushFifo() {
  writeReg(BMI160_REG_CMD, BMI160_CMD_FIFO_FLUSH);
  delay(BMI160_DELAY_FIFO_FLUSH_MS);
}

size_t Bmi160::readFifo(uint8_t* buf, size_t maxLen) {
  uint8_t b[2];
  readRegs(BMI160_REG_FIFO_LENGTH, b, sizeof(b));
  size_t n = (b[0] | (b[1] << 8)) & BMI160_FIFO_LENGTH_MASK;
  if (n > maxLen) n = maxLen;
  if (n == 0) return 0;
  readRegs(BMI160_REG_FIFO_DATA, buf, n);
  return n;
}

uint32_t Bmi160::readSensorTime() {
  uint8_t b[3];
  readRegs(BMI160_REG_SENSORTIME, b, sizeof(b));
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
}

void Bmi160::writeReg(uint8_t reg, uint8_t value) {
  spi_->beginTransaction(SPISettings(spiClockHz_, MSBFIRST, BMI160_SPI_MODE));
  digitalWrite(csPin_, LOW);
  spi_->transfer(reg & BMI160_SPI_ADDR_MASK);
  spi_->transfer(value);
  digitalWrite(csPin_, HIGH);
  spi_->endTransaction();
  delayMicroseconds(BMI160_DELAY_AFTER_WRITE_US);
}

uint8_t Bmi160::readReg(uint8_t reg) {
  uint8_t value = 0;
  readRegs(reg, &value, 1);
  return value;
}

void Bmi160::readRegs(uint8_t reg, uint8_t* buf, size_t len) {
  if (len == 0) return;
  spi_->beginTransaction(SPISettings(spiClockHz_, MSBFIRST, BMI160_SPI_MODE));
  digitalWrite(csPin_, LOW);
  spi_->transfer(reg | BMI160_SPI_READ_BIT);
  memset(buf, 0, len);
  spi_->transfer(buf, len);
  digitalWrite(csPin_, HIGH);
  spi_->endTransaction();
}
