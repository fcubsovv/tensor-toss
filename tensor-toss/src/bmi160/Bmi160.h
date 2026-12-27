#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "bmi160_regs.h"
#include "sensor_config.h"

// ============================================================
//  Класс датчика
// ============================================================
class Bmi160 {
public:
  // Перевести вывод CS в OUTPUT/HIGH. Вызовите для ВСЕХ датчиков
  // до первого begin(), чтобы ни один не принял мусор с общей шины.
  static void prepareCs(uint8_t csPin);

  // Сброс, переключение в SPI, проверка CHIP_ID, включение, настройка.
  // false, если датчик не ответил или это не BMI160.
  bool begin(SPIClass& spi, uint8_t csPin, uint32_t spiClockHz,
             const SensorConfig& cfg);
  bool applyConfig(const SensorConfig& cfg);

  uint8_t  readChipId();
  uint8_t  readChipIdAt(uint32_t clockHz);
  // Reads CHIP_ID on an arbitrary CS pin after the SPI mode dummy read.
  // Does not reset the sensor, so probing a working CS pin is harmless.
  static uint8_t probeChipId(SPIClass& spi, uint8_t csPin, uint32_t clockHz,
                             uint8_t mode = BMI160_SPI_MODE);

  // FIFO
  void     flushFifo();
  size_t   readFifo(uint8_t* buf, size_t maxLen); // вернёт, сколько байт прочитано
                                                  // (буфер лучше делать >= 1024)
  size_t   fifoLength();                          // длина FIFO без вычитывания

  // Регистры
  uint32_t readSensorTime();                      // тики по 39.0625 мкс

  // Подробная проверка реакции датчика: SPI в mode0/mode3 на двух частотах,
  // регистры, ход SENSORTIME и заполнение FIFO. Можно вызывать даже после
  // неудачного begin(); конфигурацию работающего датчика не сбрасывает.
  bool diagnose(Print& out, uint32_t slowClockHz, uint32_t fastClockHz,
                bool full = true);

private:
  void     writeReg(uint8_t reg, uint8_t value);
  void     writeRegEx(uint8_t reg, uint8_t value, uint32_t clockHz, uint8_t mode);
  uint8_t  readReg(uint8_t reg);
  uint8_t  readRegAt(uint8_t reg, uint32_t clockHz);
  uint8_t  readRegEx(uint8_t reg, uint32_t clockHz, uint8_t mode);
  void     readRegs(uint8_t reg, uint8_t* buf, size_t len);
  void     readRegsAt(uint8_t reg, uint8_t* buf, size_t len, uint32_t clockHz);
  void     readRegsEx(uint8_t reg, uint8_t* buf, size_t len, uint32_t clockHz,
                      uint8_t mode);
  uint32_t readSensorTimeOnce();
  uint32_t readSensorTimeEx(uint32_t clockHz, uint8_t mode);
  size_t   readFifoLengthEx(uint32_t clockHz, uint8_t mode);
  size_t   readFifoLengthStable();

  SPIClass*    spi_ = nullptr;
  uint8_t      csPin_ = 0;
  uint32_t     spiClockHz_ = 8000000;
  SensorConfig cfg_;
};
