#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/message_buffer.h"

#include "bmi160/Bmi160.h"
#include "config.h"
#include "packet_sink.h"
#include "protocol.h"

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
  bool isReady() const { return begun_; }
  const SensorConfig& config() const { return cfg_.sensor; }
  uint8_t activeMask() const { return activeMask_; }
  uint8_t failedMask() const { return failedMask_; }
  int8_t  failedSensor() const { return failedSensor_; }
  uint8_t failedChipId() const { return failedChipId_; }
  uint32_t packetsEnqueued() const { return packetsEnqueued_; }
  uint32_t packetsDropped() const { return packetsDropped_; }

  // Print SPI/chip-id diagnostics for all configured sensors or one CS pin.
  void printDiagnostics(Print& out);
  // Full reaction test (pins, SPI modes/clocks, registers, SENSORTIME, FIFO).
  // onlySensor = -1 tests every configured sensor.
  void runSensorTests(Print& out, int8_t onlySensor = -1);
  void probePin(uint8_t csPin, Print& out);

private:
  static void acquisitionTaskEntry(void* arg);
  static void senderTaskEntry(void* arg);
  void acquisitionLoop();
  void senderLoop();
  void pollAllSensors();
  void printSensorReport(Print& out, uint8_t i, bool full);
  bool busEchoTest(Print& out);
  void measureBusLines();
  void printBusLines(Print& out);
  bool enqueuePacket(uint8_t type, uint8_t sensor,
                     uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                     const uint8_t* payload, uint16_t len,
                     uint16_t flags, uint32_t waitMs);
  bool waitDrained(uint32_t timeoutMs);
  uint32_t nowRelUs() const;

  RecorderConfig cfg_;
  Bmi160 imu_[PKT_MAX_SENSORS];

  MessageBufferHandle_t queue_ = nullptr;
  SemaphoreHandle_t     pollMutex_ = nullptr;
  TaskHandle_t          acqTask_ = nullptr;
  TaskHandle_t          sendTask_ = nullptr;

  PacketSink*       sink_ = nullptr;
  volatile bool     recording_ = false;
  volatile bool     abortSend_ = false;
  bool              begun_ = false;
  uint8_t           activeMask_ = 0;
  uint8_t           activeCount_ = 0;
  uint8_t           failedMask_ = 0;
  int8_t            failedSensor_ = -1;
  uint8_t           failedChipId_ = 0;

  volatile uint32_t packetsEnqueued_ = 0;
  volatile uint32_t packetsWritten_ = 0;
  volatile uint32_t packetsDropped_ = 0;
  uint32_t          seq_ = 0;
  int64_t           tStartUs_ = 0;

  // Runtime "no FIFO data" diagnostics, one line per silent second per sensor.
  uint32_t lastDataMs_[PKT_MAX_SENSORS] = {};
  uint32_t lastWarnMs_[PKT_MAX_SENSORS] = {};
  uint32_t lastBadHeaderMs_[PKT_MAX_SENSORS] = {};
  uint32_t lastSensorTime_[PKT_MAX_SENSORS] = {};
  bool     hasSensorTime_[PKT_MAX_SENSORS] = {};
  bool     warnedNoData_[PKT_MAX_SENSORS] = {};

  struct BusLineLevels {
    int sckPd = -1, sckPu = -1;
    int mosiPd = -1, mosiPu = -1;
    int misoPd = -1, misoPu = -1;
  };
  BusLineLevels lines_{};
  bool hasLines_ = false;

  uint8_t fifoBuf_[PKT_MAX_PAYLOAD];
  uint8_t txPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
  uint8_t rxPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
};
