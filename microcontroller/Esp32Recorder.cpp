#include "Esp32Recorder.h"
#include "esp_timer.h"

// ============================================================
//  Константы реализации
// ============================================================
#define RECORDER_FIFO_NEAR_FULL_BYTES   900     // из 1024: после этого флаг «возможна потеря»
#define RECORDER_SERIAL_TX_BUFFER       8192
#define RECORDER_ACQ_TASK_STACK         6144
#define RECORDER_SEND_TASK_STACK        4096
#define RECORDER_ACQ_TASK_PRIORITY      5
#define RECORDER_SEND_TASK_PRIORITY     3
#define RECORDER_ACQ_TASK_CORE          1
#define RECORDER_SEND_TASK_CORE         0
#define RECORDER_IDLE_POLL_MS           5
#define RECORDER_SEND_RECEIVE_TIMEOUT_MS 50
#define RECORDER_CONTROL_PACKET_WAIT_MS 100     // START и STOP ждут место в очереди
#define RECORDER_DRAIN_TIMEOUT_MS       30000

// ============================================================
//  Публичные методы
// ============================================================

bool Esp32Recorder::begin(const Esp32RecorderConfig& cfg) {
  cfg_ = cfg;
  if (cfg_.sensorCount == 0 || cfg_.sensorCount > RECORDER_MAX_SENSORS) return false;

  Serial.setTxBufferSize(RECORDER_SERIAL_TX_BUFFER);   // до Serial.begin()
  Serial.begin(cfg_.serialBaud);

  // Все CS в HIGH до запуска шины и до init первого датчика
  for (uint8_t i = 0; i < cfg_.sensorCount; i++) {
    Bmi160::prepareCsPin(cfg_.csPins[i]);
  }
  SPI.begin(cfg_.pinSck, cfg_.pinMiso, cfg_.pinMosi);

  for (uint8_t i = 0; i < cfg_.sensorCount; i++) {
    Bmi160Config sc = cfg_.sensorTemplate;
    sc.spi   = &SPI;
    sc.csPin = cfg_.csPins[i];
    if (!imu_[i].init(sc)) {
      failedSensor_ = i;
      return false;
    }
  }

  buffer_    = xMessageBufferCreate(cfg_.bufferBytes);
  pollMutex_ = xSemaphoreCreateMutex();
  if (buffer_ == nullptr || pollMutex_ == nullptr) return false;

  xTaskCreatePinnedToCore(acquisitionTaskEntry, "imu_acq",
                          RECORDER_ACQ_TASK_STACK, this,
                          RECORDER_ACQ_TASK_PRIORITY, &acqTask_, RECORDER_ACQ_TASK_CORE);
  xTaskCreatePinnedToCore(senderTaskEntry, "imu_tx",
                          RECORDER_SEND_TASK_STACK, this,
                          RECORDER_SEND_TASK_PRIORITY, &sendTask_, RECORDER_SEND_TASK_CORE);

  begun_ = true;
  return true;
}

bool Esp32Recorder::startRecording() {
  if (!begun_ || recording_) return false;

  xSemaphoreTake(pollMutex_, portMAX_DELAY);

seq_             = 0;
  packetsEnqueued_ = 0;
  packetsWritten_  = 0;
  packetsDropped_  = 0;
  tStartUs_        = esp_timer_get_time();   // ставим ДО цикла, чтобы nowRelUs() был >= 0

  StartPayload sp{};                         // обнуляет reserved и неиспользуемые слоты
  sp.sensorCount      = cfg_.sensorCount;
  sp.espTimeAtStartUs = (uint64_t)tStartUs_;

  for (uint8_t i = 0; i < cfg_.sensorCount; i++) {
    imu_[i].flushFifo();
    const uint32_t st   = imu_[i].readSensorTime();
    const uint32_t tEsp = nowRelUs();

    const Bmi160Config& sc = imu_[i].config();
    sp.sensors[i].odrCode         = static_cast<uint8_t>(sc.odr);
    sp.sensors[i].accRange        = static_cast<uint8_t>(sc.accRange);
    sp.sensors[i].gyrRange        = static_cast<uint8_t>(sc.gyrRange);
    sp.sensors[i].accLsbPerG      = imu_[i].accLsbPerG();
    sp.sensors[i].gyrLsbPerDps    = imu_[i].gyrLsbPerDps();
    sp.sensors[i].tEspStartUs     = tEsp;
    sp.sensors[i].startSensorTime = st;
  }

  enqueuePacket(PKT_TYPE_START, PKT_SENSOR_NONE, 0, nowRelUs(), 0,
                reinterpret_cast<const uint8_t*>(&sp), sizeof(sp), 0,
                RECORDER_CONTROL_PACKET_WAIT_MS);


  recording_ = true;
  xSemaphoreGive(pollMutex_);
  return true;
}

void Esp32Recorder::stopRecording() {
  if (!begun_ || !recording_) return;

  recording_ = false;                          // задача сбора больше не начнёт новый проход
  xSemaphoreTake(pollMutex_, portMAX_DELAY);   // ждём, пока завершится проход, если он шёл

  pollAllSensors();                            // забираем остатки из FIFO

  StopPayload st;
  st.packetsEnqueued = packetsEnqueued_;
  st.packetsDropped  = packetsDropped_;
  st.durationUs      = nowRelUs();

  uint32_t now = nowRelUs();
  enqueuePacket(PKT_TYPE_STOP, PKT_SENSOR_NONE, now, now, 0,
                reinterpret_cast<const uint8_t*>(&st), sizeof(st), 0,
                RECORDER_CONTROL_PACKET_WAIT_MS);

  // Ждём, пока всё из очереди уйдёт в USB
  uint32_t waitStart = millis();
  while (packetsWritten_ != packetsEnqueued_ &&
         (millis() - waitStart) < RECORDER_DRAIN_TIMEOUT_MS) {
    delay(2);
  }
  Serial.flush();
}

// ============================================================
//  Задача сбора: читает FIFO всех датчиков раз в pollPeriodMs
// ============================================================

void Esp32Recorder::acquisitionTaskEntry(void* arg) {
  static_cast<Esp32Recorder*>(arg)->acquisitionLoop();
}

void Esp32Recorder::acquisitionLoop() {
  const TickType_t period = pdMS_TO_TICKS(cfg_.pollPeriodMs);
  TickType_t lastWake = xTaskGetTickCount();

  for (;;) {
    if (!recording_) {
      vTaskDelay(pdMS_TO_TICKS(RECORDER_IDLE_POLL_MS));
      lastWake = xTaskGetTickCount();
      continue;
    }

    xSemaphoreTake(pollMutex_, portMAX_DELAY);
    if (recording_) pollAllSensors();          // повторная проверка внутри мьютекса
    xSemaphoreGive(pollMutex_);

    vTaskDelayUntil(&lastWake, period);
  }
}

void Esp32Recorder::pollAllSensors() {
  for (uint8_t i = 0; i < cfg_.sensorCount; i++) {
    const uint32_t t0 = nowRelUs();
    const uint32_t st = imu_[i].readSensorTime();
    const uint32_t t1 = nowRelUs();
    const size_t   n  = imu_[i].readFifo(fifoBuf_, sizeof(fifoBuf_));
    if (n == 0) continue;

    const uint16_t flags = (n >= RECORDER_FIFO_NEAR_FULL_BYTES) ? PKT_FLAG_FIFO_NEAR_FULL : 0;
    enqueuePacket(PKT_TYPE_DATA, i, t0, t1, st, fifoBuf_, (uint16_t)n, flags, 0);
  }
}

// ============================================================
//  Задача отправки: очередь → USB
// ============================================================

void Esp32Recorder::senderTaskEntry(void* arg) {
  static_cast<Esp32Recorder*>(arg)->senderLoop();
}

void Esp32Recorder::senderLoop() {
  for (;;) {
    const size_t n = xMessageBufferReceive(buffer_, rxPacket_, sizeof(rxPacket_),
                                           pdMS_TO_TICKS(RECORDER_SEND_RECEIVE_TIMEOUT_MS));
    if (n == 0) continue;

    Serial.write(rxPacket_, n);                // блокируется, если буфер USB полон: так и задумано
    packetsWritten_++;
  }
}

// ============================================================
//  Сборка пакета и постановка в очередь
// ============================================================

bool Esp32Recorder::enqueuePacket(uint8_t type, uint8_t sensor,
                                  uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                                  const uint8_t* payload, uint16_t len,
                                  uint16_t flags, uint32_t waitMs) {
  PacketHeader h;
  h.magic      = PKT_MAGIC;
  h.type       = type;
  h.sensor     = sensor;
  h.seq        = seq_++;
  h.tStartUs   = tStartUs;
  h.tEndUs     = tEndUs;
  h.sensorTime = sensorTime;
  h.payloadLen = len;
  h.flags      = flags;
  memcpy(txPacket_, &h, sizeof(h));
  memcpy(txPacket_ + sizeof(h), payload, len);
  const uint16_t crc = crc16(txPacket_, sizeof(h) + len);
  memcpy(txPacket_ + sizeof(h) + len, &crc, sizeof(crc));

  const size_t total = sizeof(h) + len + PKT_CRC_SIZE;
  if (xMessageBufferSend(buffer_, txPacket_, total, pdMS_TO_TICKS(waitMs)) == total) {
    packetsEnqueued_++;
    return true;
  }
  packetsDropped_++;
  return false;
}

uint32_t Esp32Recorder::nowRelUs() const {
  return (uint32_t)(esp_timer_get_time() - tStartUs_);
}

uint16_t Esp32Recorder::crc16(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;
  while (len--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (int i = 0; i < 8; i++) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}