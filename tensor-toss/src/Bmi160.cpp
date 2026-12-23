#include "Bmi160.h"

// ============================================================
//  Публичные методы
// ============================================================

void Bmi160::prepareCsPin(uint8_t csPin) {
  pinMode(csPin, OUTPUT);
  digitalWrite(csPin, HIGH);
}

bool Bmi160::init(const Bmi160Config& cfg) {
  cfg_   = cfg;
  ready_ = false;

  if (cfg_.spi == nullptr) return false;
  prepareCsPin(cfg_.csPin);

  // 1. Сброс
  writeReg(BMI160_REG_CMD, BMI160_CMD_SOFT_RESET);
  delay(BMI160_DELAY_SOFT_RESET_MS);

  // 2. Фиктивное чтение переключает интерфейс в SPI (после сброса это обязательно)
  readReg(BMI160_REG_SPI_DUMMY);

  // 3. Это точно BMI160?
  if (readChipId() != BMI160_CHIP_ID_VALUE) return false;

  // 4. Включение акселерометра и гироскопа
  writeReg(BMI160_REG_CMD, BMI160_CMD_ACC_NORMAL);
  delay(BMI160_DELAY_ACC_START_MS);
  writeReg(BMI160_REG_CMD, BMI160_CMD_GYR_NORMAL);
  delay(BMI160_DELAY_GYR_START_MS);

  // 5. Диапазоны, частота выдачи, фильтры
  const uint8_t odr = static_cast<uint8_t>(cfg_.odr);

  const uint8_t accConf =
      (BMI160_ACC_BWP_NORMAL << BMI160_ACC_BWP_SHIFT) | odr;
  const uint8_t gyrConf =
      (static_cast<uint8_t>(cfg_.gyrFilter) << BMI160_GYR_BWP_SHIFT) | odr;

  writeReg(BMI160_REG_ACC_RANGE, static_cast<uint8_t>(cfg_.accRange));
  writeReg(BMI160_REG_GYR_RANGE, static_cast<uint8_t>(cfg_.gyrRange));
  writeReg(BMI160_REG_ACC_CONF,  accConf);
  writeReg(BMI160_REG_GYR_CONF,  gyrConf);

  // 6. FIFO: очистка и выбор, что в него писать
  flushFifo();

  uint8_t fifoCfg = BMI160_FIFO_GYR_EN | BMI160_FIFO_ACC_EN | BMI160_FIFO_HEADER_EN;
  if (cfg_.fifoTime) fifoCfg |= BMI160_FIFO_TIME_EN;
  writeReg(BMI160_REG_FIFO_CONFIG_1, fifoCfg);

  ready_ = true;
  return true;
}

uint8_t Bmi160::readChipId() {
  return readReg(BMI160_REG_CHIP_ID);
}

void Bmi160::flushFifo() {
  writeReg(BMI160_REG_CMD, BMI160_CMD_FIFO_FLUSH);
  delay(BMI160_DELAY_FIFO_FLUSH_MS);
}

uint16_t Bmi160::fifoLength() {
  uint8_t b[2];
  readRegs(BMI160_REG_FIFO_LENGTH, b, sizeof(b));
  return (b[0] | (b[1] << 8)) & BMI160_FIFO_LENGTH_MASK;
}

size_t Bmi160::readFifo(uint8_t* buf, size_t maxLen) {
  size_t n = fifoLength();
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

bool Bmi160::readRaw(Bmi160RawSample& out) {
  if (!ready_) return false;

  // Гироскоп идёт первым (0x0C), акселерометр сразу за ним (0x12): один блок
  uint8_t b[12];
  readRegs(BMI160_REG_DATA_GYR, b, sizeof(b));

  out.gx = (int16_t)(b[0]  | (b[1]  << 8));
  out.gy = (int16_t)(b[2]  | (b[3]  << 8));
  out.gz = (int16_t)(b[4]  | (b[5]  << 8));
  out.ax = (int16_t)(b[6]  | (b[7]  << 8));
  out.ay = (int16_t)(b[8]  | (b[9]  << 8));
  out.az = (int16_t)(b[10] | (b[11] << 8));
  return true;
}

float Bmi160::accLsbPerG() const {
  switch (cfg_.accRange) {
    case Bmi160AccRange::G2:  return BMI160_ACC_LSB_PER_G_2G;
    case Bmi160AccRange::G4:  return BMI160_ACC_LSB_PER_G_4G;
    case Bmi160AccRange::G8:  return BMI160_ACC_LSB_PER_G_8G;
    case Bmi160AccRange::G16: return BMI160_ACC_LSB_PER_G_16G;
  }
  return BMI160_ACC_LSB_PER_G_16G;
}

float Bmi160::gyrLsbPerDps() const {
  switch (cfg_.gyrRange) {
    case Bmi160GyrRange::DPS2000: return BMI160_GYR_LSB_PER_DPS_2000;
    case Bmi160GyrRange::DPS1000: return BMI160_GYR_LSB_PER_DPS_1000;
    case Bmi160GyrRange::DPS500:  return BMI160_GYR_LSB_PER_DPS_500;
    case Bmi160GyrRange::DPS250:  return BMI160_GYR_LSB_PER_DPS_250;
    case Bmi160GyrRange::DPS125:  return BMI160_GYR_LSB_PER_DPS_125;
  }
  return BMI160_GYR_LSB_PER_DPS_2000;
}

// ============================================================
//  Низкоуровневый обмен по SPI (приватные методы)
// ============================================================

void Bmi160::writeReg(uint8_t reg, uint8_t value) {
  cfg_.spi->beginTransaction(SPISettings(cfg_.spiClockHz, MSBFIRST, BMI160_SPI_MODE));
  digitalWrite(cfg_.csPin, LOW);
  cfg_.spi->transfer(reg & BMI160_SPI_ADDR_MASK);
  cfg_.spi->transfer(value);
  digitalWrite(cfg_.csPin, HIGH);
  cfg_.spi->endTransaction();
  delayMicroseconds(BMI160_DELAY_AFTER_WRITE_US);
}

uint8_t Bmi160::readReg(uint8_t reg) {
  uint8_t value;
  readRegs(reg, &value, 1);
  return value;
}

void Bmi160::readRegs(uint8_t reg, uint8_t* buf, size_t len) {
  cfg_.spi->beginTransaction(SPISettings(cfg_.spiClockHz, MSBFIRST, BMI160_SPI_MODE));
  digitalWrite(cfg_.csPin, LOW);
  cfg_.spi->transfer(reg | BMI160_SPI_READ_BIT);
  memset(buf, 0, len);                 // нули уходят в датчик, ответ записывается на их место
  cfg_.spi->transfer(buf, len);
  digitalWrite(cfg_.csPin, HIGH);
  cfg_.spi->endTransaction();
}