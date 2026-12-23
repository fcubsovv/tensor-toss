#include "Bmi160.h"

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

  // 1. Сброс
  writeReg(BMI160_REG_CMD, BMI160_CMD_SOFT_RESET);
  delay(BMI160_DELAY_SOFT_RESET_MS);

  // 2. Фиктивное чтение переключает интерфейс в SPI (после сброса это обязательно)
  readReg(BMI160_REG_SPI_DUMMY);
  delay(BMI160_DELAY_SPI_MODE_MS);

  // 3. Это точно BMI160?
  if (readChipId() != BMI160_CHIP_ID_VALUE) return false;

  // 4. Включение акселерометра и гироскопа
  writeReg(BMI160_REG_CMD, BMI160_CMD_ACC_NORMAL);
  delay(BMI160_DELAY_ACC_START_MS);
  writeReg(BMI160_REG_CMD, BMI160_CMD_GYR_NORMAL);
  delay(BMI160_DELAY_GYR_START_MS);

  // 5. Диапазоны, частота выдачи, фильтры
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
  return readRegAt(BMI160_REG_CHIP_ID, clockHz);
}

uint8_t Bmi160::probeChipId(SPIClass& spi, uint8_t csPin, uint32_t clockHz) {
  Bmi160 probe;
  probe.spi_ = &spi;
  probe.csPin_ = csPin;
  probe.spiClockHz_ = clockHz;
  prepareCs(csPin);
  probe.readReg(BMI160_REG_SPI_DUMMY);
  delay(BMI160_DELAY_SPI_MODE_MS);
  return probe.readChipId();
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

  // Адрес FIFO_DATA не увеличивается: все байты читаются из него подряд
  readRegs(BMI160_REG_FIFO_DATA, buf, n);
  return n;
}

uint32_t Bmi160::readSensorTime() {
  uint8_t b[3];
  readRegs(BMI160_REG_SENSORTIME, b, sizeof(b));
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
}

// ============================================================
//  Низкоуровневый обмен по SPI (приватные методы)
// ============================================================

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
  return readRegAt(reg, spiClockHz_);
}

uint8_t Bmi160::readRegAt(uint8_t reg, uint32_t clockHz) {
  uint8_t value = 0;
  readRegsAt(reg, &value, 1, clockHz);
  return value;
}

void Bmi160::readRegs(uint8_t reg, uint8_t* buf, size_t len) {
  readRegsAt(reg, buf, len, spiClockHz_);
}

void Bmi160::readRegsAt(uint8_t reg, uint8_t* buf, size_t len,
                        uint32_t clockHz) {
  if (len == 0) return;
  spi_->beginTransaction(SPISettings(clockHz, MSBFIRST, BMI160_SPI_MODE));
  digitalWrite(csPin_, LOW);
  spi_->transfer(reg | BMI160_SPI_READ_BIT);
  memset(buf, 0, len);                 // нули уходят в датчик, ответ записывается на их место
  spi_->transfer(buf, len);
  digitalWrite(csPin_, HIGH);
  spi_->endTransaction();
}
