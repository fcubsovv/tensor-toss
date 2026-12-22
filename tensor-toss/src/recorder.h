#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/message_buffer.h"

#include "Bmi160.h"
#include "packet_sink.h"
#include "protocol.h"

struct RecorderConfig {
  int8_t   sckPin = 0;
  int8_t   misoPin = 0;
  int8_t   mosiPin = 0;
  uint8_t  sensorCount = 0;
  uint8_t  csPins[PKT_MAX_SENSORS] = {0, 0, 0};
  uint32_t spiClockHz = 8000000;
  SensorConfig sensor;
  uint32_t pollPeriodMs = 20;
  size_t   queueBytes = 64 * 1024;
};

// Owns the SPI bus, the sensors and the binary packet queue.
class Recorder {
public:
  bool begin(const RecorderConfig& cfg);
  bool applyConfig(const SensorConfig& cfg);

  // START packet is the acknowledgement of start(); STOP + text "OK" of stop().
  // sink is used for all packets until the next start().
  bool start(PacketSink* sink);
  void stop();

  bool isRecording() const { return recording_; }
  const SensorConfig& config() const { return cfg_.sensor; }
  int8_t  failedSensor() const { return failedSensor_; }
  uint8_t failedChipId() const { return failedChipId_; }

private:
  static void acquisitionTaskEntry(void* arg);
  static void senderTaskEntry(void* arg);
  void acquisitionLoop();
  void senderLoop();
  void pollAllSensors();
  bool enqueuePacket(uint8_t type, uint8_t sensor,
                     uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                     const uint8_t* payload, uint16_t len,
                     uint16_t flags, uint32_t waitMs);
  uint32_t nowRelUs() const;

  RecorderConfig cfg_;
  Bmi160 imu_[PKT_MAX_SENSORS];

  MessageBufferHandle_t queue_ = nullptr;
  SemaphoreHandle_t     pollMutex_ = nullptr;
  TaskHandle_t          acqTask_ = nullptr;
  TaskHandle_t          sendTask_ = nullptr;

  PacketSink*       sink_ = nullptr;
  volatile bool     recording_ = false;
  bool              begun_ = false;
  int8_t            failedSensor_ = -1;
  uint8_t           failedChipId_ = 0;

  volatile uint32_t packetsEnqueued_ = 0;
  volatile uint32_t packetsWritten_ = 0;
  volatile uint32_t packetsDropped_ = 0;
  uint32_t          seq_ = 0;
  int64_t           tStartUs_ = 0;

  uint8_t fifoBuf_[PKT_MAX_PAYLOAD];
  uint8_t txPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
  uint8_t rxPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
};
