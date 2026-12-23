#include "sensor_config.h"

#include <string.h>

namespace {

struct NamedOption {
  uint8_t value;
  const char* name;
};

struct ScaledOption {
  uint8_t value;
  const char* name;
  float scale;
};

constexpr ScaledOption kAccOptions[] = {
    {static_cast<uint8_t>(AccRange::G2), "2g", BMI160_ACC_LSB_PER_G_2G},
    {static_cast<uint8_t>(AccRange::G4), "4g", BMI160_ACC_LSB_PER_G_4G},
    {static_cast<uint8_t>(AccRange::G8), "8g", BMI160_ACC_LSB_PER_G_8G},
    {static_cast<uint8_t>(AccRange::G16), "16g", BMI160_ACC_LSB_PER_G_16G},
};

constexpr ScaledOption kGyrOptions[] = {
    {static_cast<uint8_t>(GyrRange::DPS2000), "2000dps", BMI160_GYR_LSB_PER_DPS_2000},
    {static_cast<uint8_t>(GyrRange::DPS1000), "1000dps", BMI160_GYR_LSB_PER_DPS_1000},
    {static_cast<uint8_t>(GyrRange::DPS500), "500dps", BMI160_GYR_LSB_PER_DPS_500},
    {static_cast<uint8_t>(GyrRange::DPS250), "250dps", BMI160_GYR_LSB_PER_DPS_250},
    {static_cast<uint8_t>(GyrRange::DPS125), "125dps", BMI160_GYR_LSB_PER_DPS_125},
};

constexpr ScaledOption kOdrOptions[] = {
    {static_cast<uint8_t>(Odr::HZ25), "25", 25.0f},
    {static_cast<uint8_t>(Odr::HZ50), "50", 50.0f},
    {static_cast<uint8_t>(Odr::HZ100), "100", 100.0f},
    {static_cast<uint8_t>(Odr::HZ200), "200", 200.0f},
    {static_cast<uint8_t>(Odr::HZ400), "400", 400.0f},
    {static_cast<uint8_t>(Odr::HZ800), "800", 800.0f},
    {static_cast<uint8_t>(Odr::HZ1600), "1600", 1600.0f},
};

constexpr NamedOption kFilterOptions[] = {
    {static_cast<uint8_t>(Filter::OSR4), "osr4"},
    {static_cast<uint8_t>(Filter::OSR2), "osr2"},
    {static_cast<uint8_t>(Filter::NORMAL), "normal"},
};

template <typename Option, size_t N, typename T>
const char* optionName(const Option (&options)[N], T value) {
  const uint8_t raw = static_cast<uint8_t>(value);
  for (const auto& option : options) {
    if (option.value == raw) return option.name;
  }
  return "?";
}

template <typename Option, size_t N, typename T>
bool parseOption(const Option (&options)[N], const char* name, T& out) {
  for (const auto& option : options) {
    if (strcmp(option.name, name) == 0) {
      out = static_cast<T>(option.value);
      return true;
    }
  }
  return false;
}

template <size_t N>
float optionScale(const ScaledOption (&options)[N], uint8_t value,
                  float fallback) {
  for (const auto& option : options) {
    if (option.value == value) return option.scale;
  }
  return fallback;
}

bool parseBool(const char* value, bool& out) {
  if (strcmp(value, "0") == 0) {
    out = false;
    return true;
  }
  if (strcmp(value, "1") == 0) {
    out = true;
    return true;
  }
  return false;
}

}  // namespace

float accLsbPerG(AccRange range) {
  return optionScale(kAccOptions, static_cast<uint8_t>(range),
                     BMI160_ACC_LSB_PER_G_16G);
}

float gyrLsbPerDps(GyrRange range) {
  return optionScale(kGyrOptions, static_cast<uint8_t>(range),
                     BMI160_GYR_LSB_PER_DPS_2000);
}

float odrHz(Odr odr) {
  return optionScale(kOdrOptions, static_cast<uint8_t>(odr), 800.0f);
}

String formatSensorConfig(const SensorConfig& cfg) {
  String s;
  s.reserve(96);
  s += "odr=";
  s += String(static_cast<unsigned>(odrHz(cfg.odr)));
  s += " acc=";
  s += optionName(kAccOptions, cfg.accRange);
  s += " gyr=";
  s += optionName(kGyrOptions, cfg.gyrRange);
  s += " acc_filter=";
  s += optionName(kFilterOptions, cfg.accFilter);
  s += " gyr_filter=";
  s += optionName(kFilterOptions, cfg.gyrFilter);
  s += " fifo_time=";
  s += cfg.fifoTime ? "1" : "0";
  return s;
}

bool applyConfigToken(SensorConfig& cfg, const char* key, const char* value) {
  if (strcmp(key, "odr") == 0) return parseOption(kOdrOptions, value, cfg.odr);
  if (strcmp(key, "acc") == 0) return parseOption(kAccOptions, value, cfg.accRange);
  if (strcmp(key, "gyr") == 0) return parseOption(kGyrOptions, value, cfg.gyrRange);
  if (strcmp(key, "acc_filter") == 0) {
    return parseOption(kFilterOptions, value, cfg.accFilter);
  }
  if (strcmp(key, "gyr_filter") == 0) {
    return parseOption(kFilterOptions, value, cfg.gyrFilter);
  }
  if (strcmp(key, "fifo_time") == 0) return parseBool(value, cfg.fifoTime);
  return false;
}
