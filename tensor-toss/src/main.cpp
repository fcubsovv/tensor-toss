#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "esp_timer.h"
#include "bmi160_regs.h"
#include "protocol.h"

// ============================================================
//  Настройки теста
// ============================================================
static constexpr uint32_t SERIAL_BAUD = 921600;// если мост не тянет, поставьте 921600
static constexpr uint32_t POLL_PERIOD_MS     = 20;
static constexpr uint32_t RECORD_DURATION_MS = 10000;   // 10 секунд записи
static constexpr uint32_t START_DELAY_MS     = 1000;    // пауза после загрузки платы
static constexpr double   SENSOR_TICK_HZ     = 25600.0; // 1 / 39.0625 мкс
static constexpr double   TWO_PI_D           = 6.28318530717958647692;
static constexpr size_t   FIFO_FRAME_SIZE    = 13;      // 1 (0x8C) + 6 (GYR) + 6 (ACC)

struct FakeSensor {
  uint8_t  odrCode;
  double   nominalOdrHz;
  double   clockDrift;        // относительный дрейф кварца/RC (например, +0.008 = +0.8%)
  uint32_t startDelayUs;      // имитация задержки flushFifo() на старте
  uint32_t baseSensorTime;    // начальное значение 24-битного счётчика
  uint64_t emittedSamples;    // сколько отсчётов уже отправлено
};

static FakeSensor gSensors[PKT_MAX_SENSORS] = {
  { BMI160_ODR_1600HZ, 1600.0, +0.008, 1100,   100000,   0 },
  { BMI160_ODR_400HZ,   400.0, -0.011, 2250,  5000000,   0 },
  { BMI160_ODR_100HZ,   100.0, +0.003, 3400, 16700000,   0 }, // переполнится через ~3 с
};

static int64_t  gStartEspUs      = 0;
static uint32_t gSeq             = 0;
static uint32_t gPacketsEnqueued = 0;
static uint32_t gLastPollMs      = 0;
static bool     gRecording       = false;
static bool     gAutoStarted     = false;

static uint8_t gFifoBuf[PKT_MAX_PAYLOAD];
static uint8_t gTxPacket[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];

// ============================================================
//  Вспомогательные функции протокола
// ============================================================
static uint32_t nowRelUs() {
  return (uint32_t)(esp_timer_get_time() - gStartEspUs);
}

static uint16_t crc16(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;
  while (len--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (int i = 0; i < 8; i++) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

static void writeI16LE(uint8_t* dst, int16_t v) {
  dst[0] = (uint8_t)(v & 0xFF);
  dst[1] = (uint8_t)((v >> 8) & 0xFF);
}

static void writeAll(const uint8_t* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    size_t w = Serial.write(data + sent, len - sent);
    if (w == 0) delay(1);
    sent += w;
  }
}

static void sendPacket(uint8_t type, uint8_t sensor,
                       uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                       const uint8_t* payload, uint16_t len, uint16_t flags = 0) {
  if (len > PKT_MAX_PAYLOAD) return;

  PacketHeader h;
  h.magic      = PKT_MAGIC;
  h.type       = type;
  h.sensor     = sensor;
  h.seq        = gSeq++;
  h.tStartUs   = tStartUs;
  h.tEndUs     = tEndUs;
  h.sensorTime = sensorTime;
  h.payloadLen = len;
  h.flags      = flags;

  memcpy(gTxPacket, &h, sizeof(h));
  if (len > 0 && payload != nullptr) {
    memcpy(gTxPacket + sizeof(h), payload, len);
  }
  const uint16_t crc = crc16(gTxPacket, sizeof(h) + len);
  memcpy(gTxPacket + sizeof(h) + len, &crc, sizeof(crc));

  writeAll(gTxPacket, sizeof(h) + len + PKT_CRC_SIZE);
  gPacketsEnqueued++;
}

// ============================================================
//  Генерация виртуальных датчиков
// ============================================================
static uint32_t calcFakeSensorTime(const FakeSensor& s, uint32_t tEspUs) {
  if (tEspUs < s.startDelayUs) return s.baseSensorTime & 0xFFFFFFu;
  const double elapsedSec = (double)(tEspUs - s.startDelayUs) * 1e-6;
  const uint64_t ticks = (uint64_t)(elapsedSec * SENSOR_TICK_HZ * (1.0 + s.clockDrift));
  return (uint32_t)((s.baseSensorTime + ticks) & 0xFFFFFFu);
}

static size_t fillFakeFifo(uint8_t sensorIdx, uint32_t tEspUs, uint32_t& outSt) {
  FakeSensor& s = gSensors[sensorIdx];
  outSt = calcFakeSensorTime(s, tEspUs);
  if (tEspUs < s.startDelayUs) return 0;

  const double realOdrHz   = s.nominalOdrHz * (1.0 + s.clockDrift);
  const double elapsedSec  = (double)(tEspUs - s.startDelayUs) * 1e-6;
  const uint64_t totalSmp  = (uint64_t)(elapsedSec * realOdrHz);
  if (totalSmp <= s.emittedSamples) return 0;

  uint64_t count = totalSmp - s.emittedSamples;
  const uint64_t maxFrames = PKT_MAX_PAYLOAD / FIFO_FRAME_SIZE; // 78 кадров
  if (count > maxFrames) count = maxFrames;

  size_t pos = 0;
  for (uint64_t k = 0; k < count; k++) {
    const uint64_t idx = s.emittedSamples + k;
    // Истинное время ESP32 этого отсчёта (одинаковый сигнал на всех 3 датчиках)
    const double tTrueSec = s.startDelayUs * 1e-6 + (double)(idx + 1) / realOdrHz;

    const float axG = (float)sin(TWO_PI_D * 2.0 * tTrueSec);
    const float ayG = (float)cos(TWO_PI_D * 2.0 * tTrueSec);
    const float azG = 1.0f;

    const float gxDps = (float)(sin(TWO_PI_D * 1.0 * tTrueSec) * 100.0);
    const float gyDps = (float)sensorIdx * 50.0f; // смещение, чтобы различать датчики на графике
    const float gzDps = (float)(cos(TWO_PI_D * 1.0 * tTrueSec) * 100.0);

    const int16_t gx = (int16_t)lroundf(gxDps * BMI160_GYR_LSB_PER_DPS_2000);
    const int16_t gy = (int16_t)lroundf(gyDps * BMI160_GYR_LSB_PER_DPS_2000);
    const int16_t gz = (int16_t)lroundf(gzDps * BMI160_GYR_LSB_PER_DPS_2000);
    const int16_t ax = (int16_t)lroundf(axG * BMI160_ACC_LSB_PER_G_16G);
    const int16_t ay = (int16_t)lroundf(ayG * BMI160_ACC_LSB_PER_G_16G);
    const int16_t az = (int16_t)lroundf(azG * BMI160_ACC_LSB_PER_G_16G);

    // Заголовок 0x8C: GYR первым, ACC вторым
    gFifoBuf[pos++] = 0x8C;
    writeI16LE(gFifoBuf + pos, gx); pos += 2;
    writeI16LE(gFifoBuf + pos, gy); pos += 2;
    writeI16LE(gFifoBuf + pos, gz); pos += 2;
    writeI16LE(gFifoBuf + pos, ax); pos += 2;
    writeI16LE(gFifoBuf + pos, ay); pos += 2;
    writeI16LE(gFifoBuf + pos, az); pos += 2;
  }

  s.emittedSamples += count;
  return pos;
}

static void pollAllFakeSensors() {
  for (uint8_t i = 0; i < PKT_MAX_SENSORS; i++) {
    const uint32_t t0 = nowRelUs();
    uint32_t st = 0;
    const size_t n = fillFakeFifo(i, t0, st);
    const uint32_t t1 = nowRelUs();
    if (n == 0) continue;

    const uint16_t flags = (n >= 900) ? PKT_FLAG_FIFO_NEAR_FULL : 0;
    sendPacket(PKT_TYPE_DATA, i, t0, t1, st, gFifoBuf, (uint16_t)n, flags);
  }
}

static void startFakeRecording() {
  if (gRecording) return;

  gStartEspUs      = esp_timer_get_time();
  gSeq             = 0;
  gPacketsEnqueued = 0;

  StartPayload sp{};
  sp.sensorCount      = PKT_MAX_SENSORS;
  sp.espTimeAtStartUs = (uint64_t)gStartEspUs;

  for (uint8_t i = 0; i < PKT_MAX_SENSORS; i++) {
    gSensors[i].emittedSamples    = 0;
    sp.sensors[i].odrCode         = gSensors[i].odrCode;
    sp.sensors[i].accRange        = BMI160_ACC_RANGE_16G;
    sp.sensors[i].gyrRange        = BMI160_GYR_RANGE_2000DPS;
    sp.sensors[i].accLsbPerG      = BMI160_ACC_LSB_PER_G_16G;
    sp.sensors[i].gyrLsbPerDps    = BMI160_GYR_LSB_PER_DPS_2000;
    sp.sensors[i].tEspStartUs     = gSensors[i].startDelayUs;
    sp.sensors[i].startSensorTime = gSensors[i].baseSensorTime & 0xFFFFFFu;
  }

  sendPacket(PKT_TYPE_START, PKT_SENSOR_NONE, 0, nowRelUs(), 0,
             reinterpret_cast<const uint8_t*>(&sp), sizeof(sp));

  gLastPollMs = millis();
  gRecording  = true;
}

static void stopFakeRecording() {
  if (!gRecording) return;
  gRecording = false;

  pollAllFakeSensors();

  StopPayload st;
  st.packetsEnqueued = gPacketsEnqueued;
  st.packetsDropped  = 0;
  st.durationUs      = nowRelUs();

  const uint32_t now = nowRelUs();
  sendPacket(PKT_TYPE_STOP, PKT_SENSOR_NONE, now, now, 0,
             reinterpret_cast<const uint8_t*>(&st), sizeof(st));
  Serial.flush();
}

// ============================================================
//  Arduino entry points
// ============================================================
void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(SERIAL_BAUD);
}

void loop() {
  // Можно управлять вручную с ПК ('s' = старт, 'q' = стоп)
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c == 's') {
      gAutoStarted = true;
      startFakeRecording();
    } else if (c == 'q') {
      stopFakeRecording();
    }
  }

  // Либо автозапуск через 1 с после старта платы
  if (!gAutoStarted && millis() >= START_DELAY_MS) {
    gAutoStarted = true;
    startFakeRecording();
  }

  if (gRecording) {
    const uint32_t nowMs = millis();
    if (nowMs - gLastPollMs >= POLL_PERIOD_MS) {
      gLastPollMs += POLL_PERIOD_MS;
      pollAllFakeSensors();
    }
    if (nowRelUs() >= RECORD_DURATION_MS * 1000u) {
      stopFakeRecording();
    }
  } else {
    delay(5);
  }
}