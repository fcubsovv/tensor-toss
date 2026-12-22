#pragma once

#include <stdint.h>

// ============================================================
//  Формат потока ESP32 → компьютер (всё little-endian).
//
//  Каждый пакет:
//      PacketHeader | payload (payloadLen байт) | crc16 (2 байта)
//  CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) считается
//  по заголовку и payload.
//
//  Типы пакетов:
//    START : StartPayload, один раз в начале записи
//    DATA  : сырые байты FIFO одного датчика (кадры с заголовками BMI160)
//    STOP  : StopPayload, один раз в конце записи
//
//  Пакеты DATA разных датчиков идут вперемешку. На компьютере байты
//  каждого датчика (поле sensor) надо склеить в отдельный поток и уже его
//  разбирать на кадры: кадр BMI160 может оказаться разрезан между пакетами.
//
//  Потерянные пакеты видны по пропуску в поле seq.
// ============================================================

#define PKT_MAGIC                 0x5AA5

#define PKT_TYPE_START            1
#define PKT_TYPE_DATA             2
#define PKT_TYPE_STOP             3

#define PKT_SENSOR_NONE           0xFF     // для START и STOP

#define PKT_FLAG_FIFO_NEAR_FULL   (1u << 0) // FIFO был почти полон: возможна потеря кадров датчиком

#define PKT_MAX_PAYLOAD           1024     // размер FIFO BMI160
#define PKT_CRC_SIZE              2

#define PKT_MAX_SENSORS           3

#pragma pack(push, 1)

struct PacketHeader {
  uint16_t magic;        // PKT_MAGIC
  uint8_t  type;         // PKT_TYPE_*
  uint8_t  sensor;       // номер датчика 0..2 или PKT_SENSOR_NONE
  uint32_t seq;          // сквозной номер пакета, начиная с 0
  uint32_t tStartUs;     // время ESP32 перед чтением sensorTime, мкс от старта
  uint32_t tEndUs;       // время ESP32 после чтения sensorTime, мкс от старта
  uint32_t sensorTime;   // 24-битный SENSORTIME (39.0625 мкс/тик); 0 для START/STOP
  uint16_t payloadLen;
  uint16_t flags;        // PKT_FLAG_*
};

struct SensorStartInfo {
  uint8_t  odrCode;          // код ODR в регистрах BMI160
  uint8_t  accRange;         // значение ACC_RANGE
  uint8_t  gyrRange;         // значение GYR_RANGE
  uint8_t  reserved;         // запас (заполняется нулём)
  float    accLsbPerG;
  float    gyrLsbPerDps;
  uint32_t tEspStartUs;      // относительное время ESP32 в момент старта датчика
  uint32_t startSensorTime;  // 24-битный SENSORTIME сразу после flushFifo()
};

struct StartPayload {
  uint8_t         sensorCount;
  uint64_t        espTimeAtStartUs; // абсолютное esp_timer в момент старта
  SensorStartInfo sensors[PKT_MAX_SENSORS];
};

struct StopPayload {
  uint32_t packetsEnqueued;
  uint32_t packetsDropped;   // не влезли в очередь: данные потеряны
  uint32_t durationUs;
};

#pragma pack(pop)