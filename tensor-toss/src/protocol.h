#pragma once

#include <stddef.h>
#include <stdint.h>

// Wire format ESP32 -> host (little-endian).
// Frame: PacketHeader | payload (payloadLen bytes) | CRC-16/CCITT-FALSE (2 bytes).
// DATA payload is the raw byte stream read from one BMI160 FIFO.

#define PKT_MAGIC                 0x5AA5

#define PKT_TYPE_START            1
#define PKT_TYPE_DATA             2
#define PKT_TYPE_STOP             3

#define PKT_SENSOR_NONE           0xFF

#define PKT_FLAG_FIFO_NEAR_FULL   (1u << 0)

#define PKT_MAX_SENSORS           3
#define PKT_MAX_PAYLOAD           1024
#define PKT_CRC_SIZE              2

#pragma pack(push, 1)

struct PacketHeader {
  uint16_t magic;
  uint8_t  type;
  uint8_t  sensor;
  uint32_t seq;
  uint32_t tStartUs;     // esp_timer before SENSORTIME + FIFO read
  uint32_t tEndUs;       // esp_timer after FIFO read
  uint32_t sensorTime;   // 24-bit SENSORTIME sampled at ~tStartUs
  uint16_t payloadLen;
  uint16_t flags;
};

struct StartPayload {
  uint8_t  sensorCount;
  uint8_t  odrCode;
  uint8_t  accRange;
  uint8_t  gyrRange;
  uint8_t  accFilter;
  uint8_t  gyrFilter;
  uint8_t  fifoTime;
  uint8_t  reserved;
  float    accLsbPerG;
  float    gyrLsbPerDps;
  float    odrHz;
  uint32_t startSensorTime[PKT_MAX_SENSORS];
};

struct StopPayload {
  uint32_t packetsEnqueued;
  uint32_t packetsDropped;
  uint32_t durationUs;
};

#pragma pack(pop)

static_assert(sizeof(PacketHeader) == 24, "PacketHeader layout changed");
static_assert(sizeof(StartPayload) == 32, "StartPayload layout changed");
static_assert(sizeof(StopPayload) == 12, "StopPayload layout changed");

inline uint16_t pktCrc16(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;
  while (len--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (int i = 0; i < 8; ++i) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}
