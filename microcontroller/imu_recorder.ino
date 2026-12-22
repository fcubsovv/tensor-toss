#include "Esp32Recorder.h"

// Управление с компьютера по USB:
//   байт 'S' — начать запись
//   байт 'E' — закончить запись

Esp32Recorder recorder;

void setup() {
  Esp32RecorderConfig cfg;
  // Всё по умолчанию: три датчика, CS = 5, 17, 16, 1600 Гц, ±16 g, ±2000 °/с.
  // Чтобы поменять режим, например:
  //   cfg.sensorTemplate.odr      = Bmi160Odr::HZ800;
  //   cfg.sensorTemplate.accRange = Bmi160AccRange::G8;

  if (!recorder.begin(cfg)) {
    Serial.printf("ERR sensor %d init failed\n", recorder.failedSensor() + 1);
    while (true) delay(1000);
  }
  Serial.println("READY");   // текстовая строка до начала бинарного потока
}

void loop() {
  // Во время записи в Serial нельзя печатать ничего своего:
  // это испортит бинарный поток.
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == 'S') recorder.startRecording();
    if (c == 'E') recorder.stopRecording();
  }
  delay(1);
}