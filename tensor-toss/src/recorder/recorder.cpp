#include "recorder.h"
#include "esp_timer.h"
#include "driver/gpio.h"

namespace {
constexpr uint16_t kFifoNearFullBytes = 900;
// LittleFS write/flush from senderTask goes through newlib stdio and flash
// driver; keep enough stack margin for the deepest metadata commit path.
constexpr uint32_t kAcqTaskStack = 8192;
constexpr uint32_t kSendTaskStack = 8192;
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
// Yield once per packet so a continuous flash-write backlog cannot starve
// IDLE0 (the 5 s task watchdog feeds from it).
constexpr uint32_t kSenderYieldMs = 1;
// Diagnostic fallback: if a sensor answers only here, the issue is signal
// integrity or clock speed rather than a missing sensor.
constexpr uint32_t kDiagSlowClockHz = 100000;

struct PinProbe {
  int csPull;     // CS with internal pulldown: 1 -> external pull-up present
  int csUp;       // CS with internal pullup: 0 -> shorted low/stuck
  int misoIdle;   // MISO floating input level
  int misoPd;     // MISO with internal pulldown: 1 -> external pull-up present
  int misoPu;     // MISO with internal pullup: 0 -> held low/shorted
};

int measureCsLevel(uint8_t csPin, uint8_t mode) {
  pinMode(csPin, mode);
  delayMicroseconds(100);
  const int level = digitalRead(csPin);
  pinMode(csPin, OUTPUT);
  digitalWrite(csPin, HIGH);
  return level;
}

int measureMisoLevel(uint8_t pin, gpio_pull_mode_t pull) {
  // Change only the pad pull; pinMode() would detach MISO from the SPI matrix.
  const gpio_num_t gpio = static_cast<gpio_num_t>(pin);
  gpio_set_pull_mode(gpio, pull);
  delayMicroseconds(100);
  return gpio_get_level(gpio);
}

PinProbe measurePins(uint8_t csPin, uint8_t misoPin) {
  PinProbe p{};
  p.csPull = measureCsLevel(csPin, INPUT_PULLDOWN);
  p.csUp = measureCsLevel(csPin, INPUT_PULLUP);
  p.misoIdle = measureMisoLevel(misoPin, GPIO_FLOATING);
  p.misoPd = measureMisoLevel(misoPin, GPIO_PULLDOWN_ONLY);
  p.misoPu = measureMisoLevel(misoPin, GPIO_PULLUP_ONLY);
  gpio_set_pull_mode(static_cast<gpio_num_t>(misoPin), GPIO_FLOATING);
  return p;
}

void printPinHints(Print& out, const PinProbe& p, uint8_t csPin,
                   uint8_t misoPin) {
  out.printf("#   pins: cs_pull=%d cs_up=%d miso_idle=%d miso_pd=%d miso_pu=%d\n",
             p.csPull, p.csUp, p.misoIdle, p.misoPd, p.misoPu);
  if (p.csUp == 0) {
    out.printf("#   -> CS GPIO%u is low even with pull-up: shorted to GND or stuck\n",
               static_cast<unsigned>(csPin));
  }
  if (p.csPull == 0) {
    out.println("#   -> CS has no external pull-up: wire open or module has no pull-up");
  }
  if (p.misoPu == 0) {
    out.printf("#   -> MISO GPIO%u is low even with pull-up: shorted to GND or driven low\n",
               static_cast<unsigned>(misoPin));
  }
  if (p.misoIdle == 1 && p.misoPd == 0) {
    out.println("#   -> MISO floats high at idle (no external pull-up): idle high is not proof of a live sensor");
  }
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
  // Measure external pull-ups before SPI claims SCK/MOSI/MISO.
  measureBusLines();
  SPI.begin(cfg_.sckPin, cfg_.misoPin, cfg_.mosiPin);
  busEchoTest(Serial);
  printBusLines(Serial);

  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    if (imu_[i].begin(SPI, cfg_.csPins[i], cfg_.spiClockHz, cfg_.sensor)) {
      activeMask_ |= static_cast<uint8_t>(1u << i);
      ++activeCount_;
      Serial.printf("# sensor %u (cs=%u): ok chip_id=0x%02X clock=%lu Hz\n",
                    static_cast<unsigned>(i),
                    static_cast<unsigned>(cfg_.csPins[i]),
                    static_cast<unsigned>(BMI160_CHIP_ID_VALUE),
                    static_cast<unsigned long>(cfg_.spiClockHz));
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
    printSensorReport(Serial, i, true);
  }
  Serial.printf("# sensors: active=%u failed=%u active_mask=0x%02X failed_mask=0x%02X\n",
                static_cast<unsigned>(activeCount_),
                static_cast<unsigned>(cfg_.sensorCount - activeCount_),
                static_cast<unsigned>(activeMask_),
                static_cast<unsigned>(failedMask_));
  if (activeCount_ == 0) return false;

  queue_ = xMessageBufferCreate(cfg_.queueBytes);
  pollMutex_ = xSemaphoreCreateMutex();
  if (queue_ == nullptr || pollMutex_ == nullptr) {
    if (queue_ != nullptr) vMessageBufferDelete(queue_);
    if (pollMutex_ != nullptr) vSemaphoreDelete(pollMutex_);
    queue_ = nullptr;
    pollMutex_ = nullptr;
    return false;
  }

  if (xTaskCreatePinnedToCore(acquisitionTaskEntry, "imu_acq", kAcqTaskStack,
                              this, kAcqPriority, &acqTask_, kAcqCore) !=
      pdPASS) {
    acqTask_ = nullptr;
    vMessageBufferDelete(queue_);
    vSemaphoreDelete(pollMutex_);
    queue_ = nullptr;
    pollMutex_ = nullptr;
    return false;
  }
  if (xTaskCreatePinnedToCore(senderTaskEntry, "imu_tx", kSendTaskStack, this,
                              kSendPriority, &sendTask_, kSendCore) != pdPASS) {
    sendTask_ = nullptr;
    vTaskDelete(acqTask_);
    acqTask_ = nullptr;
    vMessageBufferDelete(queue_);
    vSemaphoreDelete(pollMutex_);
    queue_ = nullptr;
    pollMutex_ = nullptr;
    return false;
  }

  begun_ = true;
  return true;
}

bool Recorder::busEchoTest(Print& out) {
  // With every CS high no sensor drives MISO, so a pulled-up MISO must stay
  // 0xFF. If received bytes mirror MOSI instead, the two lines are bridged.
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    pinMode(cfg_.csPins[i], OUTPUT);
    digitalWrite(cfg_.csPins[i], HIGH);
  }
  const uint8_t tx[4] = {0xA5, 0x5A, 0x3C, 0xC3};
  uint8_t rx[4] = {0, 0, 0, 0};
  SPI.beginTransaction(SPISettings(kDiagSlowClockHz, MSBFIRST, SPI_MODE0));
  SPI.transferBytes(tx, rx, sizeof(tx));
  SPI.endTransaction();

  bool mirrors = true;
  bool allHigh = true;
  for (uint8_t i = 0; i < sizeof(tx); ++i) {
    if (rx[i] != tx[i]) mirrors = false;
    if (rx[i] != 0xFF) allHigh = false;
  }
  out.printf("# bus: all CS high, tx=%02X %02X %02X %02X rx=%02X %02X %02X %02X\n",
             tx[0], tx[1], tx[2], tx[3], rx[0], rx[1], rx[2], rx[3]);
  if (mirrors) {
    out.println("# bus: rx mirrors tx -> MOSI and MISO are shorted (or external loopback)");
    return false;
  }
  if (allHigh) {
    out.println("# bus: MISO stays high while unselected (ok)");
    return true;
  }
  out.println("# bus: MISO unselected is not steady high (check shorts/noise on bus)");
  return false;
}

void Recorder::measureBusLines() {
  auto measure = [](uint8_t pin, int& pd, int& pu) {
    pinMode(pin, INPUT_PULLDOWN);
    delayMicroseconds(100);
    pd = digitalRead(pin);
    pinMode(pin, INPUT_PULLUP);
    delayMicroseconds(100);
    pu = digitalRead(pin);
    pinMode(pin, INPUT);
  };
  measure(cfg_.sckPin, lines_.sckPd, lines_.sckPu);
  measure(cfg_.mosiPin, lines_.mosiPd, lines_.mosiPu);
  measure(cfg_.misoPin, lines_.misoPd, lines_.misoPu);
  hasLines_ = true;
}

void Recorder::printBusLines(Print& out) {
  if (!hasLines_) return;
  out.printf("# lines: sck=%u (pd=%d pu=%d) mosi=%u (pd=%d pu=%d) miso=%u (pd=%d pu=%d)\n",
             static_cast<unsigned>(cfg_.sckPin), lines_.sckPd, lines_.sckPu,
             static_cast<unsigned>(cfg_.mosiPin), lines_.mosiPd, lines_.mosiPu,
             static_cast<unsigned>(cfg_.misoPin), lines_.misoPd, lines_.misoPu);
  if (lines_.sckPu == 0) {
    out.printf("#   -> SCK GPIO%u is held low (short to GND)\n",
               static_cast<unsigned>(cfg_.sckPin));
  } else if (lines_.sckPd == 0) {
    out.printf("#   -> SCK GPIO%u has no external pull-up: wire open or no pull-up on modules\n",
               static_cast<unsigned>(cfg_.sckPin));
  }
  if (lines_.mosiPu == 0) {
    out.printf("#   -> MOSI GPIO%u is held low (short to GND)\n",
               static_cast<unsigned>(cfg_.mosiPin));
  } else if (lines_.mosiPd == 0) {
    out.printf("#   -> MOSI GPIO%u has no external pull-up: wire open; check continuity to sensor SDI/SDA\n",
               static_cast<unsigned>(cfg_.mosiPin));
  }
  if (lines_.misoPu == 0) {
    out.printf("#   -> MISO GPIO%u is held low (short to GND)\n",
               static_cast<unsigned>(cfg_.misoPin));
  } else if (lines_.misoPd == 0) {
    out.println("#   -> MISO has no external pull-up: wire open or no pull-up on modules");
  }
}

void Recorder::printSensorReport(Print& out, uint8_t i, bool full) {
  const uint8_t cs = cfg_.csPins[i];
  const PinProbe pins = measurePins(cs, cfg_.misoPin);
  const uint8_t id = imu_[i].readChipIdAt(cfg_.spiClockHz);
  const uint8_t slow = imu_[i].readChipIdAt(kDiagSlowClockHz);
  const bool active = (activeMask_ & static_cast<uint8_t>(1u << i)) != 0;
  out.printf("# sensor %u (cs=%u): chip_id=0x%02X slow=0x%02X miso_idle=%d cs_pull=%d state=%s\n",
             static_cast<unsigned>(i), static_cast<unsigned>(cs),
             static_cast<unsigned>(id), static_cast<unsigned>(slow),
             pins.misoIdle, pins.csPull, active ? "active" : "failed");
  printPinHints(out, pins, cs, cfg_.misoPin);
  imu_[i].diagnose(out, kDiagSlowClockHz, cfg_.spiClockHz, full);
}

void Recorder::printDiagnostics(Print& out) {
  out.printf("# diag: sck=%u miso=%u mosi=%u clock=%lu active_mask=0x%02X failed_mask=0x%02X\n",
             static_cast<unsigned>(cfg_.sckPin),
             static_cast<unsigned>(cfg_.misoPin),
             static_cast<unsigned>(cfg_.mosiPin),
             static_cast<unsigned long>(cfg_.spiClockHz),
             static_cast<unsigned>(activeMask_),
             static_cast<unsigned>(failedMask_));
  busEchoTest(out);
  printBusLines(out);
  for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
    printSensorReport(out, i, false);
  }
  out.println("OK");
}

void Recorder::runSensorTests(Print& out, int8_t onlySensor) {
  out.printf("# test: sck=%u miso=%u mosi=%u clock=%lu slow_clock=%lu\n",
             static_cast<unsigned>(cfg_.sckPin),
             static_cast<unsigned>(cfg_.misoPin),
             static_cast<unsigned>(cfg_.mosiPin),
             static_cast<unsigned long>(cfg_.spiClockHz),
             static_cast<unsigned long>(kDiagSlowClockHz));
  busEchoTest(out);
  printBusLines(out);
  if (onlySensor >= 0 && onlySensor < cfg_.sensorCount) {
    printSensorReport(out, static_cast<uint8_t>(onlySensor), true);
  } else {
    for (uint8_t i = 0; i < cfg_.sensorCount; ++i) {
      printSensorReport(out, i, true);
    }
  }
  out.println("OK");
}

void Recorder::probePin(uint8_t csPin, Print& out) {
  const PinProbe pins = measurePins(csPin, cfg_.misoPin);
  printPinHints(out, pins, csPin, cfg_.misoPin);
  struct ProbeCase {
    uint32_t clockHz;
    uint8_t mode;
  };
  const ProbeCase cases[] = {
      {cfg_.spiClockHz, SPI_MODE0},
      {kDiagSlowClockHz, SPI_MODE0},
      {cfg_.spiClockHz, SPI_MODE3},
      {kDiagSlowClockHz, SPI_MODE3},
  };
  uint8_t id = 0;
  uint8_t slow = 0;
  for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
    const uint8_t chip = Bmi160::probeChipId(SPI, csPin, cases[k].clockHz,
                                             cases[k].mode);
    if (k == 0) id = chip;
    if (k == 1) slow = chip;
    out.printf("#   spi mode%u @ %lu Hz: chip_id=0x%02X %s\n",
               static_cast<unsigned>(cases[k].mode),
               static_cast<unsigned long>(cases[k].clockHz),
               static_cast<unsigned>(chip),
               chip == BMI160_CHIP_ID_VALUE ? "ok" : "FAIL (expected 0xD1)");
  }
  out.printf("OK probe cs=%u chip_id=0x%02X slow=0x%02X cs_pull=%d miso_idle=%d cs_up=%d miso_pd=%d miso_pu=%d\n",
             static_cast<unsigned>(csPin), static_cast<unsigned>(id),
             static_cast<unsigned>(slow), pins.csPull, pins.misoIdle,
             pins.csUp, pins.misoPd, pins.misoPu);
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
  const uint32_t nowMs = millis();
  for (uint8_t i = 0; i < PKT_MAX_SENSORS; ++i) {
    lastDataMs_[i] = nowMs;
    lastWarnMs_[i] = nowMs;
    lastBadHeaderMs_[i] = 0;
    lastSensorTime_[i] = 0;
    hasSensorTime_[i] = false;
    warnedNoData_[i] = false;
  }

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
    const uint32_t nowMs = millis();

    if (n == 0) {
      if (nowMs - lastDataMs_[i] >= config::kNoDataWarnMs &&
          nowMs - lastWarnMs_[i] >= config::kNoDataWarnMs) {
        lastWarnMs_[i] = nowMs;
        warnedNoData_[i] = true;
        const uint8_t chip = imu_[i].readChipId();
        const size_t fifo = imu_[i].fifoLength();
        const uint32_t stNow = imu_[i].readSensorTime();
        uint32_t deltaTicks = 0;
        if (hasSensorTime_[i]) {
          deltaTicks = (stNow - lastSensorTime_[i]) & 0xFFFFFFu;
        }
        lastSensorTime_[i] = stNow;
        hasSensorTime_[i] = true;
        Serial.printf("# sensor %u (cs=%u): no FIFO data for %lu ms "
                      "(chip_id=0x%02X fifo=%u B sensortime=0x%06lX +%lu ticks)\n",
                      static_cast<unsigned>(i),
                      static_cast<unsigned>(cfg_.csPins[i]),
                      static_cast<unsigned long>(nowMs - lastDataMs_[i]),
                      static_cast<unsigned>(chip), static_cast<unsigned>(fifo),
                      static_cast<unsigned long>(stNow),
                      static_cast<unsigned long>(deltaTicks));
      }
      // A sensor that died mid-session must not keep the remaining ones from
      // recording; never disable the last active sensor.
      if (nowMs - lastDataMs_[i] >= config::kSensorFailMs &&
          activeCount_ > 1) {
        activeMask_ &= static_cast<uint8_t>(~(1u << i));
        --activeCount_;
        failedMask_ |= static_cast<uint8_t>(1u << i);
        if (failedSensor_ < 0) {
          failedSensor_ = static_cast<int8_t>(i);
          failedChipId_ = imu_[i].readChipId();
        }
        Serial.printf("# sensor %u (cs=%u): disabled after %lu ms without FIFO data; "
                      "active_mask=0x%02X\n",
                      static_cast<unsigned>(i),
                      static_cast<unsigned>(cfg_.csPins[i]),
                      static_cast<unsigned long>(nowMs - lastDataMs_[i]),
                      static_cast<unsigned>(activeMask_));
      }
      continue;
    }

    if (warnedNoData_[i]) {
      Serial.printf("# sensor %u (cs=%u): FIFO data resumed after %lu ms\n",
                    static_cast<unsigned>(i),
                    static_cast<unsigned>(cfg_.csPins[i]),
                    static_cast<unsigned long>(nowMs - lastDataMs_[i]));
      warnedNoData_[i] = false;
    }
    lastDataMs_[i] = nowMs;
    lastWarnMs_[i] = nowMs;

    if (!cfg_.sensor.fifoTime && n >= 13) {
      const uint8_t hdr = fifoBuf_[0];
      const bool known = hdr == 0x8C || hdr == 0x84 || hdr == 0x88;
      if (!known && nowMs - lastBadHeaderMs_[i] >= config::kNoDataWarnMs) {
        lastBadHeaderMs_[i] = nowMs;
        Serial.printf("# sensor %u (cs=%u): unexpected FIFO header 0x%02X (first bytes:",
                      static_cast<unsigned>(i),
                      static_cast<unsigned>(cfg_.csPins[i]),
                      static_cast<unsigned>(hdr));
        for (size_t k = 0; k < 6 && k < n; ++k) {
          Serial.printf(" %02X", static_cast<unsigned>(fifoBuf_[k]));
        }
        Serial.println(")");
      }
    }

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
    vTaskDelay(pdMS_TO_TICKS(kSenderYieldMs));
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
