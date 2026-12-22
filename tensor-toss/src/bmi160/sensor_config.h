#pragma once

#include <Arduino.h>
#include "bmi160_regs.h"

// ============================================================
//  Режимы работы. Значения совпадают с содержимым регистров,
//  поэтому в коде их можно писать по смыслу, а не числами.
// ============================================================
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

// ============================================================
//  Всё, что датчик знает о режиме работы: диапазоны, ODR и фильтры.
//  Настройки общие для всех трёх датчиков.
// ============================================================
struct SensorConfig {
  AccRange accRange  = AccRange::G16;
  GyrRange gyrRange  = GyrRange::DPS2000;
  Odr      odr       = Odr::HZ800;
  Filter   accFilter = Filter::NORMAL;
  Filter   gyrFilter = Filter::NORMAL;
  bool     fifoTime  = false;      // добавлять кадр SENSORTIME в FIFO
};

float accLsbPerG(AccRange range);
float gyrLsbPerDps(GyrRange range);
float odrHz(Odr odr);

// Text form used by the command interface, e.g.:
// "odr=800 acc=16g gyr=2000dps acc_filter=normal gyr_filter=normal fifo_time=0"
String formatSensorConfig(const SensorConfig& cfg);
bool applyConfigToken(SensorConfig& cfg, const char* key, const char* value);
