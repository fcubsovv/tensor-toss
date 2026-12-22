// A preprocessor directive that prevents the contents of this file from being included multiple times in a single compilation unit.
#pragma once
#include <Arduino.h>
#include <SPI.h>
#include "bmi160_regs.h"

// ============================================================
//  Режимы работы. Значения совпадают с содержимым регистров,
//  поэтому в коде их можно писать по смыслу, а не числами.
// ============================================================
enum class Bmi160AccRange : uint8_t {
  G2  = BMI160_ACC_RANGE_2G,
  G4  = BMI160_ACC_RANGE_4G,
  G8  = BMI160_ACC_RANGE_8G,
  G16 = BMI160_ACC_RANGE_16G,
};

enum class Bmi160GyrRange : uint8_t {
  DPS2000 = BMI160_GYR_RANGE_2000DPS,
  DPS1000 = BMI160_GYR_RANGE_1000DPS,
  DPS500  = BMI160_GYR_RANGE_500DPS,
  DPS250  = BMI160_GYR_RANGE_250DPS,
  DPS125  = BMI160_GYR_RANGE_125DPS,
};

enum class Bmi160Odr : uint8_t {
  HZ25   = BMI160_ODR_25HZ,
  HZ50   = BMI160_ODR_50HZ,
  HZ100  = BMI160_ODR_100HZ,
  HZ200  = BMI160_ODR_200HZ,
  HZ400  = BMI160_ODR_400HZ,
  HZ800  = BMI160_ODR_800HZ,
  HZ1600 = BMI160_ODR_1600HZ,
};

enum class Bmi160GyrFilter : uint8_t {
  NORMAL = BMI160_GYR_BWP_NORMAL,
  OSR2   = BMI160_GYR_BWP_OSR2,
  OSR4   = BMI160_GYR_BWP_OSR4,
};

// ============================================================
//  Всё, что датчик знает о внешнем мире: какая шина, какой CS
//  и в каком режиме работать.
// ============================================================
struct Bmi160Config {
  SPIClass*       spi        = nullptr;   // шина принадлежит плате, не датчику
  uint8_t         csPin      = 0;
  uint32_t        spiClockHz = 8000000;

  Bmi160AccRange  accRange   = Bmi160AccRange::G16;
  Bmi160GyrRange  gyrRange   = Bmi160GyrRange::DPS2000;
  Bmi160Odr       odr        = Bmi160Odr::HZ1600;
  Bmi160GyrFilter gyrFilter  = Bmi160GyrFilter::NORMAL;

  bool            fifoTime   = flase;      // добавлять кадр SENSORTIME в FIFO
};

// Один отсчёт из регистров, сырые значения АЦП.
struct Bmi160RawSample {
  int16_t gx, gy, gz;
  int16_t ax, ay, az;
};

// ============================================================
//  Класс датчика
// ============================================================
class Bmi160 {
public:
  // Перевести вывод CS в OUTPUT/HIGH. Вызовите для ВСЕХ датчиков
  // до первого init(), чтобы ни один не принял мусор с общей шины.
  static void prepareCsPin(uint8_t csPin);

  // Сброс, переключение в SPI, проверка CHIP_ID, включение, настройка.
  // false, если датчик не ответил или это не BMI160.
  const Bmi160Config& config() const { return cfg_; }

  uint8_t  readChipId();

  // FIFO
  void     flushFifo();
  uint16_t fifoLength();                          // байт в буфере сейчас
  size_t   readFifo(uint8_t* buf, size_t maxLen); // вернёт, сколько байт прочитано
                                                  // (буфер лучше делать >= 1024)

  // Регистры
  uint32_t readSensorTime();                      // тики по 39.0625 мкс
  bool     readRaw(Bmi160RawSample& out);

  // Масштабы для перевода сырых значений в физические
  float    accLsbPerG() const;
  float    gyrLsbPerDps() const;

  bool     isReady() const { return ready_; }

private:
  void    writeReg(uint8_t reg, uint8_t value);
  uint8_t readReg(uint8_t reg);
  void    readRegs(uint8_t reg, uint8_t* buf, size_t len);

  Bmi160Config cfg_;
  bool         ready_ = false;
};