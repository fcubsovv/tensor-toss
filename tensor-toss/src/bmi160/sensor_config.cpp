#include "sensor_config.h"

#include <string.h>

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
