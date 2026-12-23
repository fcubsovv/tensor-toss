#include "recorder.h"
#include "esp_timer.h"

namespace {
constexpr uint16_t kFifoNearFullBytes = 900;
constexpr uint32_t kAcqTaskStack = 6144;
constexpr uint32_t kSendTaskStack = 4096;
constexpr uint32_t kAcqPriority = 5;
constexpr uint32_t kSendPriority = 3;
constexpr uint32_t kAcqCore = 1;
constexpr uint32_t kSendCore = 0;
constexpr uint32_t kIdlePollMs = 5;
constexpr uint32_t kControlWaitMs = 100;
constexpr uint32_t kDrainTimeoutMs = 30000;
constexpr uint32_t kAbortTimeoutMs = 1000;
// One tick: transient TX-buffer pressure must not stretch a 20 ms batch.
constexpr uint32_t kSendRetryMs = 1;
// Diagnostic fallback: if a sensor answers only here, the issue is signal
// integrity or clock speed rather than a missing sensor.
constexpr uint32_t kDiagSlowClockHz = 100000;

int measureCsPulldown(uint8_t csPin) {
  // Weak internal pulldown: if the CS line is wired to a powered sensor board
  // with a pull-up, it stays high; an open CS wire reads low.
  pinMode(csPin, INPUT_PULLDOWN);
  delayMicroseconds(100);
  const int level = digitalRead(csPin);
  pinMode(csPin, OUTPUT);
  digitalWrite(csPin, HIGH);
  return level;
}

StartPayload makeStartPayload(uint8_t sensorCount, uint8_t sensorMask,
                              const SensorConfig& sensor) {
  StartPayload sp{};
  sp.sensorCount = sensorCount;
  sp.sensorMask = sensorMask;
  sp.odrCode = static_cast<uint8_t>(sensor.odr);
  sp.accRange = static_cast<uint8_t>(sensor.accRange);
  sp.gyrRange = static_cast<uint8_t>(sensor.gyrRange);
  sp.accFilter = static_cast<uint8_t>(sensor.accFilter);
  sp.gyrFilter = static_cast<uint8_t>(sensor.gyrFilter);
  sp.fifoTime = sensor.fifoTime ? 1 : 0;
  sp.accLsbPerG = accLsbPerG(sensor.accRange);
  sp.gyrLsbPerDps = gyrLsbPerDps(sensor.gyrRange);
  sp.odrHz = odrHz(sensor.odr);
  return sp;
}

}  // namespace

bool Recorder::begin(const RecorderConfig& cfg) {
  cfg_ = cfg;
  activeMask_ = 0;
  activeCount_ = 0;
  failedMask_ = 0;
  failedSensor_ = -1;
  failedChipId_ = 0;
  if (cfg_.sensorCount == 0 || cfg_.sensorCount > PKT_MAX_SENSORS) return false;

  // All CS lines must be high before any SPI traffic on the shared bus.
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    Bmi160::prepareCs(cfg_.csPins[i]);
  }
  SPI.begin(cfg_.sckPin, cfg_.misoPin, cfg_.mosiPin);

  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (imu_[i].begin(SPI, cfg_.csPins[i], cfg_.spiClockHz, cfg_.sensor)) {
      activeMask_ |= static_cast<uint8_t>(1u << i);
      ++activeCount_;
      continue;
    }
    const uint8_t id = imu_[i].readChipId();
    failedMask_ |= static_cast<uint8_t>(1u << i);
    Serial.printf("# sensor %d (cs=%d): init failed, chip_id=0x%02X\n",
                  i, cfg_.csPins[i], id);
    if (failedSensor_ < 0) {
      failedSensor_ = static_cast<int8_t>(i);
      failedChipId_ = id;
    }
    printSensorDiagnostic(Serial, i);
  }
  if (activeCount_ == 0) return false;

  queue_ = xMessageBufferCreate(cfg_.queueBytes);
  pollMutex_ = xSemaphoreCreateMutex();
  if (queue_ == nullptr || pollMutex_ == nullptr) return false;

  xTaskCreatePinnedToCore(acquisitionTaskEntry, "imu_acq", kAcqTaskStack, this,
                          kAcqPriority, &acqTask_, kAcqCore);
  xTaskCreatePinnedToCore(senderTaskEntry, "imu_tx", kSendTaskStack, this,
                          kSendPriority, &sendTask_, kSendCore);

  begun_ = true;
  return true;
}

void Recorder::printSensorDiagnostic(Print& out, uint8_t i) {
  const uint8_t cs = cfg_.csPins[i];
  const uint8_t id = imu_[i].readChipIdAt(cfg_.spiClockHz);
  const uint8_t slow = imu_[i].readChipIdAt(kDiagSlowClockHz);
  const int miso = digitalRead(cfg_.misoPin);
  const int csPulldown = measureCsPulldown(cs);
  out.printf("# sensor %u cs=%u: chip_id=0x%02X slow=0x%02X miso_idle=%d cs_pull=%d",
             static_cast<unsigned>(i), static_cast<unsigned>(cs),
             static_cast<unsigned>(id), static_cast<unsigned>(slow), miso,
             csPulldown);
  if (id == BMI160_CHIP_ID_VALUE) {
    out.println(" ok");
  } else if (slow == BMI160_CHIP_ID_VALUE) {
    out.println(" ok@slow: check SPI wiring/clock");
  } else if (id == 0xFF && slow == 0xFF) {
    if (csPulldown == 0) {
      out.println(" no response: CS line looks open (no pull-up)");
    } else if (miso) {
      out.println(" no response: CS line present, MISO high "
                  "(check power/MOSI/SCK/MISO or sensor)");
    } else {
      out.println(" no response: CS line present, MISO low "
                  "(check power/MOSI/SCK or sensor)");
    }
  } else if (id == 0x00 && slow == 0x00) {
    out.println(" no response: all zero (MISO low/short)");
  } else {
    out.println(" bad chip_id: check wiring or sensor");
  }
}

void Recorder::printDiagnostics(Print& out) {
  out.printf("# diag: sck=%d miso=%d mosi=%d clock=%lu\n",
             cfg_.sckPin, cfg_.misoPin, cfg_.mosiPin,
             static_cast<unsigned long>(cfg_.spiClockHz));
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    printSensorDiagnostic(out, i);
  }
}

void Recorder::probePin(uint8_t csPin, Print& out) {
  const int csPulldown = measureCsPulldown(csPin);
  const uint8_t id = Bmi160::probeChipId(SPI, csPin, cfg_.spiClockHz);
  const uint8_t slow = Bmi160::probeChipId(SPI, csPin, kDiagSlowClockHz);
  out.printf("OK probe cs=%u chip_id=0x%02X slow=0x%02X cs_pull=%d",
             static_cast<unsigned>(csPin), static_cast<unsigned>(id),
             static_cast<unsigned>(slow), csPulldown);
  if (id == BMI160_CHIP_ID_VALUE) {
    out.println(" ok");
  } else if (slow == BMI160_CHIP_ID_VALUE) {
    out.println(" ok@slow");
  } else {
    out.println(" no response");
  }
}

bool Recorder::applyConfig(const SensorConfig& cfg) {
  if (!begun_ || recording_) return false;
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (!(activeMask_ & static_cast<uint8_t>(1u << i))) continue;
    if (imu_[i].applyConfig(cfg)) continue;
    failedMask_ |= static_cast<uint8_t>(1u << i);
    activeMask_ &= static_cast<uint8_t>(~(1u << i));
    --activeCount_;
    if (failedSensor_ < 0) {
      failedSensor_ = static_cast<int8_t>(i);
      failedChipId_ = imu_[i].readChipId();
    }
    Serial.printf("# sensor %d (cs=%d): config failed, disabled\n",
                  i, cfg_.csPins[i]);
  }
  if (activeCount_ == 0) return false;
  cfg_.sensor = cfg;
  return true;
}

bool Recorder::start(PacketSink* sink) {
  if (!begun_ || recording_ || sink == nullptr) return false;

  xSemaphoreTake(pollMutex_, portMAX_DELAY);

  sink_ = sink;
  abortSend_ = false;
  seq_ = 0;
  packetsEnqueued_ = 0;
  packetsWritten_ = 0;
  packetsDropped_ = 0;
  tStartUs_ = esp_timer_get_time();

  StartPayload sp = makeStartPayload(activeCount_, activeMask_, cfg_.sensor);
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (activeMask_ & static_cast<uint8_t>(1u << i)) imu_[i].flushFifo();
  }
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (activeMask_ & static_cast<uint8_t>(1u << i)) {
      sp.startSensorTime[i] = imu_[i].readSensorTime();
    }
  }

  const bool ok = enqueuePacket(PKT_TYPE_START, PKT_SENSOR_NONE, 0, nowRelUs(), 0,
                                reinterpret_cast<const uint8_t*>(&sp), sizeof(sp),
                                0, kControlWaitMs);
  if (ok) recording_ = true;
  xSemaphoreGive(pollMutex_);
  return ok;
}

void Recorder::stop() {
  if (!begun_ || !recording_) return;

  recording_ = false;
  xSemaphoreTake(pollMutex_, portMAX_DELAY);

  pollAllSensors();  // pick up whatever is still sitting in the FIFOs

  StopPayload st{};
  st.packetsEnqueued = packetsEnqueued_;
  st.packetsDropped = packetsDropped_;
  const uint32_t now = nowRelUs();
  st.durationUs = now;
  enqueuePacket(PKT_TYPE_STOP, PKT_SENSOR_NONE, now, now, 0,
                reinterpret_cast<const uint8_t*>(&st), sizeof(st), 0, kControlWaitMs);

  xSemaphoreGive(pollMutex_);

  if (!waitDrained(kDrainTimeoutMs)) {
    // Link stayed unavailable: let the sender discard the rest quickly.
    // The flag is cleared by the next start().
    abortSend_ = true;
    waitDrained(kAbortTimeoutMs);
  }
  if (sink_ != nullptr) sink_->flush();
}

bool Recorder::waitDrained(uint32_t timeoutMs) {
  const uint32_t start = millis();
  while (packetsWritten_ != packetsEnqueued_ && millis() - start < timeoutMs) {
    delay(1);
  }
  return packetsWritten_ == packetsEnqueued_;
}

void Recorder::acquisitionTaskEntry(void* arg) {
  static_cast<Recorder*>(arg)->acquisitionLoop();
}

void Recorder::acquisitionLoop() {
  const TickType_t period = pdMS_TO_TICKS(cfg_.pollPeriodMs);
  TickType_t lastWake = xTaskGetTickCount();

  for (;;) {
    if (!recording_) {
      vTaskDelay(pdMS_TO_TICKS(kIdlePollMs));
      lastWake = xTaskGetTickCount();
      continue;
    }

    xSemaphoreTake(pollMutex_, portMAX_DELAY);
    if (recording_) pollAllSensors();
    xSemaphoreGive(pollMutex_);

    vTaskDelayUntil(&lastWake, period);
  }
}

void Recorder::pollAllSensors() {
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (!(activeMask_ & static_cast<uint8_t>(1u << i))) continue;
    const uint32_t t0 = nowRelUs();
    const uint32_t st = imu_[i].readSensorTime();
    const size_t n = imu_[i].readFifo(fifoBuf_, sizeof(fifoBuf_));
    const uint32_t t1 = nowRelUs();
    if (n == 0) continue;

    const uint16_t flags = (n >= kFifoNearFullBytes) ? PKT_FLAG_FIFO_NEAR_FULL : 0;
    enqueuePacket(PKT_TYPE_DATA, i, t0, t1, st, fifoBuf_,
                  static_cast<uint16_t>(n), flags, 0);
  }
}

void Recorder::senderTaskEntry(void* arg) {
  static_cast<Recorder*>(arg)->senderLoop();
}

void Recorder::senderLoop() {
  for (;;) {
    const size_t n = xMessageBufferReceive(queue_, rxPacket_, sizeof(rxPacket_),
                                           pdMS_TO_TICKS(50));
    if (n == 0) continue;

    // Keep the packet queued until the sink accepts it: a temporary WiFi
    // outage must not discard data that still fits in the message buffer.
    bool sent = false;
    while (!sent) {
      if (abortSend_) {
        packetsDropped_ = packetsDropped_ + 1;
        break;
      }
      if (sink_ != nullptr && sink_->send(rxPacket_, n)) {
        sent = true;
        break;
      }
      vTaskDelay(pdMS_TO_TICKS(kSendRetryMs));
    }
    packetsWritten_ = packetsWritten_ + 1;
  }
}

bool Recorder::enqueuePacket(uint8_t type, uint8_t sensor,
                             uint32_t tStartUs, uint32_t tEndUs, uint32_t sensorTime,
                             const uint8_t* payload, uint16_t len,
                             uint16_t flags, uint32_t waitMs) {
  PacketHeader h;
  h.magic = PKT_MAGIC;
  h.type = type;
  h.sensor = sensor;
  h.seq = seq_++;
  h.tStartUs = tStartUs;
  h.tEndUs = tEndUs;
  h.sensorTime = sensorTime;
  h.payloadLen = len;
  h.flags = flags;

  memcpy(txPacket_, &h, sizeof(h));
  if (len > 0 && payload != nullptr) {
    memcpy(txPacket_ + sizeof(h), payload, len);
  }
  const uint16_t crc = pktCrc16(txPacket_, sizeof(h) + len);
  memcpy(txPacket_ + sizeof(h) + len, &crc, sizeof(crc));

  const size_t total = sizeof(h) + len + PKT_CRC_SIZE;
  if (xMessageBufferSend(queue_, txPacket_, total, pdMS_TO_TICKS(waitMs)) == total) {
    packetsEnqueued_ = packetsEnqueued_ + 1;
    return true;
  }
  packetsDropped_ = packetsDropped_ + 1;
  return false;
}

uint32_t Recorder::nowRelUs() const {
  return static_cast<uint32_t>(esp_timer_get_time() - tStartUs_);
}
