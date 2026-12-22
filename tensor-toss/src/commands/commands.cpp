#include "commands.h"

#include "bmi160/sensor_config.h"
#include "config.h"
#include "packet_sink.h"
#include "recorder/recorder.h"

namespace {

void replyConfig(Recorder& recorder, Print& out) {
  out.print("OK ");
  out.print(formatSensorConfig(recorder.config()));
  out.print(" recording=");
  out.println(recorder.isRecording() ? 1 : 0);
}

void replyError(Print& out, const char* what) {
  out.print("ERR ");
  out.println(what);
}

void replyConfigError(Recorder& recorder, Print& out) {
  const int8_t s = recorder.failedSensor();
  const int8_t cs = (s >= 0 && s < config::kSensorCount) ? config::kCsPins[s] : -1;
  out.printf("ERR sensor %d (cs=%d, chip_id=0x%02X) config failed\n",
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

}  // namespace

void handleCommand(char* line, Recorder& recorder, PacketSink* sink, Print& out) {
  while (*line == ' ' || *line == '\t') ++line;
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == ' ' || line[n - 1] == '\t' ||
                   line[n - 1] == '\r' || line[n - 1] == '\n')) {
    line[--n] = '\0';
  }
  if (n == 0) return;

  if (strcmp(line, "discover") == 0) {
    out.println("OK tensor-toss");
    return;
  }

  if (strcmp(line, "stop") == 0) {
    if (recorder.isRecording()) recorder.stop();
    out.println("OK");
    return;
  }

  if (strcmp(line, "start") == 0) {
    if (recorder.isRecording()) {
      replyError(out, "busy");
    } else if (!recorder.start(sink)) {
      replyError(out, "start failed");
    }
    // On success the binary START packet is the acknowledgement.
    return;
  }

  if (strcmp(line, "info") == 0) {
    replyConfig(recorder, out);
    return;
  }

  if (strncmp(line, "set", 3) == 0 && (line[3] == ' ' || line[3] == '\0')) {
    if (recorder.isRecording()) {
      replyError(out, "busy");
      return;
    }
    SensorConfig next = recorder.config();
    if (!parseSet(line + 3, next)) {
      replyError(out, "bad config");
      return;
    }
    if (!recorder.applyConfig(next)) {
      replyConfigError(recorder, out);
      return;
    }
    replyConfig(recorder, out);
    return;
  }

  replyError(out, "unknown command");
}
