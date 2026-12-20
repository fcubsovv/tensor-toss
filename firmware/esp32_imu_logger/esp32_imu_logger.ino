/*
 * VPV: логгер трёх BMI160 на ESP32 (Arduino framework).
 *
 * Что делает:
 *  - инициализирует 3 датчика BMI160 на двух шинах I2C:
 *      Wire : SDA=21, SCL=22  -> датчики 0 (0x68) и 1 (0x69, SA0/SDO к 3V3)
 *      Wire1: SDA=25, SCL=26  -> датчик 2 (0x68)
 *    ВАЖНО: проверьте адреса сканером и распиновку своей платы GY-BMI160.
 *    Если на модуле нет пина адреса или он припаян к другому уровню —
 *    используйте SPI/вторую шину/перепайку SA0.
 *  - опрашивает акселерометр и гироскоп с ODR 800 Гц (настраивается ниже).
 *  - хранит последние BUF_SAMPLES отсчётов в кольцевом буфере в RAM.
 *  - по кнопке (GPIO27 -> GND) или команде 'd' в Serial выводит CSV
 *    последних отсчётов в Serial (скорость 921600). Сырые int16, без
 *    пересчёта в физические единицы (пересчёт в Python).
 *  - если подключены не все три датчика, работает с теми, что есть:
 *    отсутствующие каналы пишутся нулями, в заголовке есть sensor_status=...
 *    (можно начинать с одного датчика и добавлять остальные).
 *  - по команде 's' переключает потоковую передачу бинарных пакетов
 *    (40 байт/отсчёт: uint32 t_us + 18 int16) — для стендовых тестов.
 *
 * Формат CSV (dump):
 *   # VPV_CSV v1 fs=800 acc_range=8g gyro_range=2000dps
 *   t_us,s0_ax,s0_ay,s0_az,s0_gx,s0_gy,s0_gz,s1_...,s2_...
 *   123456,...
 *
 * ВАЖНО: это каркас под конкретную сборку. Перед полётами:
 *  1) проверьте chip ID (должен быть 0xD1) для каждого датчика;
 *  2) проверьте, что реальная частота/джиттер меток времени вас устраивает
 *     (см. analysis: оценка dt, пропусков, синхронности);
 *  3) питание в полёте — автономное (LiPo/boost или иной источник),
 *     USB-кабель при броске не используется; после поимки можно воткнуть USB
 *     и нажать кнопку/команду 'd', чтобы слить буфер.
 *  4) при 800 Гц на 2 шинах I2C бюджет времени ~1.25 мс/цикл; если не
 *     успевает — снизьте ODR до 400 Гц или переходите на SPI/FIFO.
 */
#include <Wire.h>
#include <Arduino.h>

// ------------------------- настройки -------------------------
#define FS_HZ              800
#define ACC_RANGE_CODE     0x08      // ±8g  (0x03=2g, 0x05=4g, 0x08=8g, 0x0C=16g)
#define GYRO_RANGE_CODE    0x00      // ±2000 dps (0x01=1000, 0x02=500, 0x03=250, 0x04=125)
#define ACC_RANGE_NAME     "8g"
#define GYRO_RANGE_NAME    "2000dps"

#define ACC_ODR_800        0x0B      // BMI160 accel ODR 800 Hz (400=0x0A, 1600=0x0C)
#define GYRO_ODR_800       0x0B      // BMI160 gyro  ODR 800 Hz (1600=0x0C, 3200=0x0D)
#define ACC_BW_NORMAL      0x02      // normal avg4
#define GYRO_BW_NORMAL     0x02      // normal mode

#define PIN_SDA0  21
#define PIN_SCL0  22
#define PIN_SDA1  25
#define PIN_SCL1  26
#define PIN_BUTTON 27
#define SERIAL_BAUD 921600

#define N_SENSORS 3
#define BUF_SAMPLES 2400             // 3 c при 800 Гц; ~96 КБ RAM (40 байт/отсчёт)

// BMI160 register map (сверено с Bosch BMI160 SensorAPI)
static const uint8_t REG_CHIP_ID       = 0x00;
static const uint8_t REG_GYRO_DATA     = 0x0C; // gx_l, gx_h, gy_l, gy_h, gz_l, gz_h
static const uint8_t REG_ACC_DATA      = 0x12; // ax_l, ax_h, ay_l, ay_h, az_l, az_h
static const uint8_t REG_ACC_CONFIG    = 0x40;
static const uint8_t REG_ACC_RANGE     = 0x41;
static const uint8_t REG_GYRO_CONFIG   = 0x42;
static const uint8_t REG_GYRO_RANGE    = 0x43;
static const uint8_t REG_CMD           = 0x7E;
static const uint8_t CMD_SOFT_RESET    = 0xB6;
static const uint8_t CMD_ACC_NORMAL    = 0x11;
static const uint8_t CMD_GYRO_NORMAL   = 0x15;
static const uint8_t CHIP_ID_BMI160    = 0xD1;

struct SensorDev {
  TwoWire *wire;
  uint8_t addr;
  bool ok;
};

SensorDev sensors[N_SENSORS] = {
  { &Wire,  0x68, false },
  { &Wire,  0x69, false },   // SA0/SDO = 3V3 -> 0x69
  { &Wire1, 0x68, false }
};

struct __attribute__((packed)) Packet {
  uint32_t t_us;
  int16_t raw[18]; // [s0 ax ay az gx gy gz][s1 ...][s2 ...]
};

static Packet ringBuf[BUF_SAMPLES];
static uint32_t writeCount = 0;   // всего записано отсчётов
static bool streamingBinary = false;
static uint32_t nextSampleUs = 0;
static uint32_t samplePeriodUs = 1000000UL / FS_HZ;

// ------------------------- I2C helpers -------------------------
bool writeReg(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t val) {
  w.beginTransmission(addr);
  w.write(reg);
  w.write(val);
  return w.endTransmission() == 0;
}

bool readRegs(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t *buf, size_t n) {
  w.beginTransmission(addr);
  w.write(reg);
  if (w.endTransmission(false) != 0) return false;
  size_t got = w.requestFrom((int)addr, (int)n);
  if (got != n) return false;
  for (size_t i = 0; i < n; ++i) buf[i] = w.read();
  return true;
}

bool readReg(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t *val) {
  return readRegs(w, addr, reg, val, 1);
}

int16_t le16(const uint8_t *p) {
  return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

// ------------------------- BMI160 setup -------------------------
bool initSensor(SensorDev &s) {
  TwoWire &w = *s.wire;
  uint8_t id = 0;
  if (!readReg(w, s.addr, REG_CHIP_ID, &id)) return false;
  if (id != CHIP_ID_BMI160) {
    Serial.printf("sensor addr 0x%02X: wrong chip id 0x%02X (expected 0xD1)\n", s.addr, id);
    return false;
  }
  // soft reset
  writeReg(w, s.addr, REG_CMD, CMD_SOFT_RESET);
  delay(100);
  // config: ODR + BW
  uint8_t accConf  = (uint8_t)((ACC_BW_NORMAL << 4) | (ACC_ODR_800 & 0x0F));
  uint8_t gyroConf = (uint8_t)((GYRO_BW_NORMAL << 4) | (GYRO_ODR_800 & 0x0F));
  writeReg(w, s.addr, REG_ACC_CONFIG, accConf);
  writeReg(w, s.addr, REG_ACC_RANGE, ACC_RANGE_CODE);
  writeReg(w, s.addr, REG_GYRO_CONFIG, gyroConf);
  writeReg(w, s.addr, REG_GYRO_RANGE, GYRO_RANGE_CODE);
  // перевести в normal mode
  writeReg(w, s.addr, REG_CMD, CMD_ACC_NORMAL);
  delay(10);
  writeReg(w, s.addr, REG_CMD, CMD_GYRO_NORMAL);
  delay(100); // gyro startup ~80 ms
  // проверка статуса PMU (0x03): accel normal=0x01 в битах 5:4, gyro normal=0x01 в битах 3:2
  uint8_t pmu = 0;
  readReg(w, s.addr, 0x03, &pmu);
  bool accOk = ((pmu >> 4) & 0x03) == 0x01;
  bool gyroOk = ((pmu >> 2) & 0x03) == 0x01;
  if (!accOk || !gyroOk) {
    Serial.printf("sensor 0x%02X PMU status 0x%02X (accOk=%d gyroOk=%d)\n",
                  s.addr, pmu, accOk, gyroOk);
    // не считаем фатальным: некоторые экземпляры читают статус с задержкой
  }
  return true;
}

bool readSensor(SensorDev &s, int16_t *out6) {
  uint8_t gb[6], ab[6];
  if (!readRegs(*s.wire, s.addr, REG_GYRO_DATA, gb, 6)) return false;
  if (!readRegs(*s.wire, s.addr, REG_ACC_DATA, ab, 6)) return false;
  out6[0] = le16(&ab[0]); out6[1] = le16(&ab[2]); out6[2] = le16(&ab[4]);
  out6[3] = le16(&gb[0]); out6[4] = le16(&gb[2]); out6[5] = le16(&gb[4]);
  return true;
}

void printMeta(Print &p) {
  p.printf("# VPV_CSV v1 fs=%d acc_range=%s gyro_range=%s\n", FS_HZ, ACC_RANGE_NAME, GYRO_RANGE_NAME);
  p.print("# sensor_status=");
  for (int i = 0; i < N_SENSORS; ++i) p.print(sensors[i].ok ? '1' : '0');
  p.print("\n");
  p.print("t_us");
  for (int i = 0; i < N_SENSORS; ++i) {
    p.printf(",s%d_ax,s%d_ay,s%d_az,s%d_gx,s%d_gy,s%d_gz", i, i, i, i, i, i);
  }
  p.print("\n");
}

void dumpCsvBuffer() {
  Serial.print("\n");
  printMeta(Serial);
  uint32_t n = writeCount < BUF_SAMPLES ? writeCount : BUF_SAMPLES;
  uint32_t start = (writeCount - n) % BUF_SAMPLES;
  for (uint32_t k = 0; k < n; ++k) {
    const Packet &pk = ringBuf[(start + k) % BUF_SAMPLES];
    Serial.print(pk.t_us);
    for (int j = 0; j < 18; ++j) {
      Serial.print(',');
      Serial.print(pk.raw[j]);
    }
    Serial.print("\n");
  }
  Serial.print("# END_DUMP\n");
}

void dumpBinaryBuffer() {
  uint32_t n = writeCount < BUF_SAMPLES ? writeCount : BUF_SAMPLES;
  uint32_t start = (writeCount - n) % BUF_SAMPLES;
  for (uint32_t k = 0; k < n; ++k) {
    const Packet &pk = ringBuf[(start + k) % BUF_SAMPLES];
    Serial.write((const uint8_t *)&pk, sizeof(Packet));
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(300);
  pinMode(PIN_BUTTON, INPUT_PULLUP);

  Wire.begin(PIN_SDA0, PIN_SCL0);
  Wire.setClock(400000);
  Wire1.begin(PIN_SDA1, PIN_SCL1);
  Wire1.setClock(400000);

  Serial.println("# VPV logger boot");
  int nOk = 0;
  for (int i = 0; i < N_SENSORS; ++i) {
    sensors[i].ok = initSensor(sensors[i]);
    if (sensors[i].ok) nOk++;
    Serial.printf("# sensor %d addr=0x%02X init=%s\n", i, sensors[i].addr,
                  sensors[i].ok ? "OK" : "FAIL");
  }
  if (nOk == 0) {
    Serial.println("# ERROR: ни один датчик не инициализирован. Проверьте питание, I2C, SA0.");
  } else if (nOk < N_SENSORS) {
    Serial.printf("# WARNING: активны %d из %d датчиков; отсутствующие пишутся нулями.\n", nOk, N_SENSORS);
  }
  Serial.println("# Команды: d = dump последних 3 с в CSV, b = dump в бинарном виде, s = вкл/выкл бинарный поток, c = очистить буфер");
  nextSampleUs = micros();
}

void handleSerial() {
  while (Serial.available()) {
    int c = Serial.read();
    if (c == 'd') {
      dumpCsvBuffer();
    } else if (c == 'b') {
      dumpBinaryBuffer();
    } else if (c == 's') {
      streamingBinary = !streamingBinary;
      Serial.printf("\n# streamingBinary=%d\n", streamingBinary ? 1 : 0);
    } else if (c == 'c') {
      writeCount = 0;
      Serial.println("\n# buffer cleared");
    }
  }
}

void loop() {
  // кнопка: короткое нажатие — CSV-дамп буфера
  static bool lastBtn = HIGH;
  bool btn = digitalRead(PIN_BUTTON);
  if (lastBtn == HIGH && btn == LOW) {
    delay(20);
    if (digitalRead(PIN_BUTTON) == LOW) {
      dumpCsvBuffer();
    }
  }
  lastBtn = btn;
  handleSerial();

  uint32_t now = micros();
  if ((int32_t)(now - nextSampleUs) < 0) return;
  nextSampleUs += samplePeriodUs;
  // если сильно отстали (пауза на дамп и т.п.) — не копим долг
  if ((int32_t)(now - nextSampleUs) > (int32_t)(5 * samplePeriodUs)) {
    nextSampleUs = now + samplePeriodUs;
  }

  Packet pk;
  pk.t_us = now;
  bool okAny = false;
  for (int i = 0; i < N_SENSORS; ++i) {
    if (!sensors[i].ok) {
      for (int j = 0; j < 6; ++j) pk.raw[6 * i + j] = 0;
      continue;
    }
    if (readSensor(sensors[i], &pk.raw[6 * i])) {
      okAny = true;
    } else {
      for (int j = 0; j < 6; ++j) pk.raw[6 * i + j] = 0;
    }
  }
  if (!okAny) {
    // при полном сбое чтения не пишем мусор
    return;
  }
  ringBuf[writeCount % BUF_SAMPLES] = pk;
  writeCount++;
  if (streamingBinary) {
    Serial.write((const uint8_t *)&pk, sizeof(Packet));
  }
}
