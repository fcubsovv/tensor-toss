#include <Arduino.h>
#include "config.h"
#include "recorder.h"

namespace {

Recorder recorder;
char lineBuf[160];
size_t lineLen = 0;

void replyConfig(bool recording) {
  Serial.print("OK ");
  Serial.print(formatSensorConfig(recorder.config()));
  Serial.print(" recording=");
  Serial.println(recording ? 1 : 0);
}

void replyError(const char* what) {
  Serial.print("ERR ");
  Serial.println(what);
}

void replyConfigError() {
  const int8_t s = recorder.failedSensor();
  const int8_t cs = (s >= 0 && s < config::kSensorCount) ? config::kCsPins[s] : -1;
  Serial.printf("ERR sensor %d (cs=%d, chip_id=0x%02X) config failed\n",
                s, cs, recorder.failedChipId());
}

bool parseSet(char* args, SensorConfig& cfg) {
  char* save = nullptr;
  for (char* tok = strtok_r(args, " \t", &save); tok;
       tok = strtok_r(nullptr, " \t", &save)) {
    char* eq = strchr(tok, '=');
    if (eq == nullptr) return false;
    *eq = '\0';
    if (!applyConfigToken(cfg, tok, eq + 1)) return false;
  }
  return true;
}

void handleLine(char* line) {
  while (*line == ' ' || *line == '\t') ++line;
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r')) {
    line[--n] = '\0';
  }
  if (n == 0) return;

  if (strcmp(line, "stop") == 0) {
    if (recorder.isRecording()) recorder.stop();
    Serial.println("OK");
    return;
  }

  if (strcmp(line, "start") == 0) {
    if (recorder.isRecording()) {
      replyError("busy");
    } else if (!recorder.start()) {
      replyError("start failed");
    }
    // On success the binary START packet is the acknowledgement.
    return;
  }

  if (strcmp(line, "info") == 0) {
    replyConfig(recorder.isRecording());
    return;
  }

  if (strncmp(line, "set", 3) == 0 && (line[3] == ' ' || line[3] == '\0')) {
    if (recorder.isRecording()) {
      replyError("busy");
      return;
    }
    SensorConfig next = recorder.config();
    if (!parseSet(line + 3, next)) {
      replyError("bad config");
      return;
    }
    if (!recorder.applyConfig(next)) {
      replyConfigError();
      return;
    }
    replyConfig(false);
    return;
  }

  replyError("unknown command");
}

}  // namespace

void setup() {
  if (!recorder.begin(config::makeRecorderConfig())) {
    replyError("init failed");
    while (true) delay(1000);
  }
  Serial.print("# ready: ");
  Serial.println(formatSensorConfig(recorder.config()));
}

void loop() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        lineBuf[lineLen] = '\0';
        lineLen = 0;
        handleLine(lineBuf);
      }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
  delay(1);
}
