#pragma once

#include <Arduino.h>
#include <SPI.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/message_buffer.h"

#include "Bmi160.h"
#include "protocol.h"

#define RECORDER_MAX_SENSORS   PKT_MAX_SENSORS

// ============================================================
//  Настройки платы и сбора. Значения по умолчанию подходят
//  под схему подключения из прошлых шагов.
// ============================================================
struct Esp32RecorderConfig {
  // SPI-шина
  int8_t   pinSck  = 18;
  int8_t   pinMiso = 19;
  int8_t   pinMosi = 23;

  // Датчики
  uint8_t  sensorCount = 3;
  uint8_t  csPins[RECORDER_MAX_SENSORS] = {5, 17, 16};

  // Режимы работы датчиков (одинаковые для всех). Поля spi и csPin
  // рекордер заполняет сам.
  Bmi160Config sensorTemplate;

  // USB
  uint32_t serialBaud = 2000000;     // если мост не тянет, поставьте 921600 и снизьте ODR

  // Сбор
  uint32_t pollPeriodMs = 20;        // как часто читать FIFO (он заполняется за ~49 мс)
  size_t   bufferBytes  = 64 * 1024; // очередь между сбором и отправкой
};

// ============================================================
//  Рекордер: владеет шиной, тремя датчиками и USB-потоком.
//  Использование: begin() → startRecording() → stopRecording().
// ============================================================
class Esp32Recorder {
public:
  bool begin(const Esp32RecorderConfig& cfg);

  bool startRecording();   // false, если уже идёт запись или begin() не вызывали
  void stopRecording();    // вернётся, когда все данные ушли на компьютер

  bool     isRecording()    const { return recording_; }
  int8_t   failedSensor()   const { return failedSensor_; }   // номер датчика, не прошедшего init, или -1
  uint32_t packetsEnqueued() const { return packetsEnqueued_; }
  uint32_t packetsDropped()  const { return packetsDropped_; }

private:
  static void acquisitionTaskEntry(void* arg);
  static void senderTaskEntry(void* arg);
  void acquisitionLoop();
  void senderLoop();

  void     pollAllSensors();
bool enqueuePacket(uint8_t type, uint8_t sensor,
                   uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                   const uint8_t* payload, uint16_t len,
                   uint16_t flags, uint32_t waitMs);
  uint32_t nowRelUs() const;
  static uint16_t crc16(const uint8_t* data, size_t len);

  Esp32RecorderConfig cfg_;
  Bmi160 imu_[RECORDER_MAX_SENSORS];

  MessageBufferHandle_t buffer_    = nullptr;
  SemaphoreHandle_t     pollMutex_ = nullptr;
  TaskHandle_t          acqTask_   = nullptr;
  TaskHandle_t          sendTask_  = nullptr;

  volatile bool     recording_       = false;
  bool              begun_           = false;
  int8_t            failedSensor_    = -1;

  volatile uint32_t packetsEnqueued_ = 0;   // попали в очередь
  volatile uint32_t packetsWritten_  = 0;   // записаны в USB
  volatile uint32_t packetsDropped_  = 0;   // не влезли в очередь
  uint32_t          seq_             = 0;
  int64_t           tStartUs_        = 0;

  uint8_t fifoBuf_[PKT_MAX_PAYLOAD];
  uint8_t txPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
  uint8_t rxPacket_[sizeof(PacketHeader) + PKT_MAX_PAYLOAD + PKT_CRC_SIZE];
};