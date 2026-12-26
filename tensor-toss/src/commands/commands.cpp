#include "commands.h"

#include <stdlib.h>

#include "bmi160/sensor_config.h"
#include "config.h"
#include "packet_sink.h"
#include "recorder/recorder.h"
#include "storage/local_store.h"

namespace {

void replyConfig(Recorder& recorder, Print& out) {
  out.print("OK ");
  out.print(formatSensorConfig(recorder.config()));
  out.print(" recording=");
  out.print(recorder.isRecording() ? 1 : 0);
  out.printf(" active_mask=0x%02X", recorder.activeMask());
  if (recorder.failedMask() != 0) {
    out.printf(" failed_mask=0x%02X", recorder.failedMask());
  }
  if (!recorder.isReady()) {
    out.print(" ready=0 failed_sensor=");
    out.print(recorder.failedSensor());
  }
  out.println();
}

void replyError(Print& out, const char* what) {
  out.print("ERR ");
  out.println(what);
}

void replySensorError(Recorder& recorder, Print& out, const char* what) {
  const int8_t s = recorder.failedSensor();
  if (s < 0 || s >= config::kSensorCount) {
    replyError(out, what);
    return;
  }
  const int8_t cs = config::kCsPins[s];
  out.printf("ERR sensor %d (cs=%d, chip_id=0x%02X) %s\n",
             s, cs, recorder.failedChipId(), what);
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

char* skipSpace(char* s) {
  while (*s == ' ' || *s == '\t') ++s;
  return s;
}

char* nextToken(char** rest) {
  char* s = skipSpace(*rest);
  if (*s == '\0') return nullptr;
  char* begin = s;
  while (*s != '\0' && *s != ' ' && *s != '\t') ++s;
  if (*s != '\0') *s++ = '\0';
  *rest = s;
  return begin;
}

bool parseUint(const char* text, unsigned long& out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  const unsigned long value = strtoul(text, &end, 10);
  if (end == text || *end != '\0') return false;
  out = value;
  return true;
}

bool handleCommand(char* line, Recorder& recorder, PacketSink* sink,
                   LocalStore& store, Print& out) {
  while (*line == ' ' || *line == '\t') ++line;
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == ' ' || line[n - 1] == '\t' ||
                   line[n - 1] == '\r' || line[n - 1] == '\n')) {
    line[--n] = '\0';
  }
  if (n == 0) return false;

  if (strcmp(line, "discover") == 0) {
    out.println("OK tensor-toss");
    return false;
  }

  if (strcmp(line, "reboot") == 0) {
    if (store.isSaving()) store.stop(recorder);
    out.println("OK rebooting");
    return true;
  }

  if (strcmp(line, "stop") == 0) {
    if (store.isSaving()) {
      store.stop(recorder);
    } else if (recorder.isRecording()) {
      recorder.stop();
    }
    out.println("OK");
    return false;
  }

  if (strcmp(line, "start") == 0) {
    if (store.isSaving() || recorder.isRecording()) {
      replyError(out, "busy");
    } else if (!recorder.isReady()) {
      replySensorError(recorder, out, "init failed");
    } else if (!recorder.start(sink)) {
      replyError(out, "start failed");
    }
    // On success the binary START packet is the acknowledgement.
    return false;
  }

  if (strncmp(line, "save", 4) == 0 &&
      (line[4] == ' ' || line[4] == '\t' || line[4] == '\0')) {
    char* rest = line + 4;
    char* action = nextToken(&rest);
    if (action == nullptr) {
      replyError(out, "bad save command");
    } else if (strcmp(action, "start") == 0) {
      char* secArg = nextToken(&rest);
      unsigned long seconds = config::kLocalSaveSeconds;
      if (secArg != nullptr) {
        if (!parseUint(secArg, seconds) || seconds == 0 ||
            seconds > config::kLocalMaxSaveSeconds) {
          replyError(out, "bad seconds");
          return false;
        }
      }
      if (nextToken(&rest) != nullptr) {
        replyError(out, "bad save command");
      } else if (store.isSaving() || recorder.isRecording()) {
        replyError(out, "busy");
      } else if (!recorder.isReady()) {
        replySensorError(recorder, out, "init failed");
      } else if (!store.start(recorder, static_cast<uint32_t>(seconds))) {
        replyError(out, store.lastError());
      } else {
        out.printf("OK save started file=%s seconds=%lu\n",
                   store.currentFile().c_str(), seconds);
      }
    } else if (strcmp(action, "stop") == 0) {
      if (!store.isSaving()) {
        replyError(out, "not saving");
      } else if (store.stop(recorder)) {
        out.printf("OK saved file=%s bytes=%u duration_ms=%lu dropped=%lu enqueued=%lu\n",
                   store.currentFile().c_str(),
                   static_cast<unsigned>(store.currentBytes()),
                   static_cast<unsigned long>(store.lastDurationMs()),
                   static_cast<unsigned long>(recorder.packetsDropped()),
                   static_cast<unsigned long>(recorder.packetsEnqueued()));
      } else {
        out.printf("ERR save failed: %s\n", store.lastError());
      }
    } else if (strcmp(action, "status") == 0) {
      out.printf("OK saving=%d file=%s bytes=%u elapsed_ms=%lu failed=%d dropped=%lu\n",
                 store.isSaving() ? 1 : 0,
                 store.currentFile().c_str(),
                 static_cast<unsigned>(store.currentBytes()),
                 static_cast<unsigned long>(store.elapsedMs()),
                 store.failed() ? 1 : 0,
                 static_cast<unsigned long>(recorder.packetsDropped()));
    } else {
      replyError(out, "bad save command");
    }
    return false;
  }

  if (strcmp(line, "files") == 0) {
    // Don't traverse LittleFS from loop() while senderTask is writing a file.
    if (store.isSaving()) {
      replyError(out, "busy");
    } else if (!store.mounted()) {
      replyError(out, "flash not mounted");
    } else {
      out.println(store.filesReply());
    }
    return false;
  }

  if (strncmp(line, "remove", 6) == 0 &&
      (line[6] == ' ' || line[6] == '\t' || line[6] == '\0')) {
    char* rest = line + 6;
    char* name = nextToken(&rest);
    if (name == nullptr || nextToken(&rest) != nullptr) {
      replyError(out, "bad remove");
      return false;
    }
    String error;
    if (!store.removeFile(String(name), error)) {
      replyError(out, error.c_str());
    } else {
      out.println("OK");
    }
    return false;
  }

  if (strncmp(line, "dump", 4) == 0 &&
      (line[4] == ' ' || line[4] == '\t' || line[4] == '\0')) {
    char* rest = line + 4;
    char* nameArg = nextToken(&rest);
    char* offsetArg = nextToken(&rest);
    char* lengthArg = nextToken(&rest);
    unsigned long offset = 0;
    unsigned long length = 0;
    if (nameArg == nullptr || offsetArg == nullptr || lengthArg == nullptr ||
        nextToken(&rest) != nullptr || !parseUint(offsetArg, offset) ||
        !parseUint(lengthArg, length)) {
      replyError(out, "bad dump");
      return false;
    }
    if (recorder.isRecording() || store.isSaving()) {
      replyError(out, "busy");
      return false;
    }
    String error;
    if (!store.writeDump(String(nameArg), offset, length, out, error)) {
      replyError(out, error.c_str());
    }
    return false;
  }

  if (strcmp(line, "info") == 0) {
    replyConfig(recorder, out);
    return false;
  }

  if (strcmp(line, "diag") == 0) {
    if (store.isSaving() || recorder.isRecording()) {
      replyError(out, "busy");
      return false;
    }
    recorder.printDiagnostics(out);
    return false;
  }

  if (strncmp(line, "test", 4) == 0 &&
      (line[4] == ' ' || line[4] == '\t' || line[4] == '\0')) {
    if (store.isSaving() || recorder.isRecording()) {
      replyError(out, "busy");
      return false;
    }
    char* rest = line + 4;
    char* arg = nextToken(&rest);
    int8_t only = -1;
    if (arg != nullptr) {
      unsigned long index = 0;
      if (nextToken(&rest) != nullptr || !parseUint(arg, index) ||
          index >= config::kSensorCount) {
        replyError(out, "bad sensor");
        return false;
      }
      only = static_cast<int8_t>(index);
    }
    recorder.runSensorTests(out, only);
    return false;
  }

  if (strncmp(line, "probe", 5) == 0 &&
      (line[5] == ' ' || line[5] == '\t' || line[5] == '\0')) {
    if (store.isSaving() || recorder.isRecording()) {
      replyError(out, "busy");
      return false;
    }
    char* arg = line + 5;
    while (*arg == ' ' || *arg == '\t') ++arg;
    char* end = nullptr;
    const long pin = strtol(arg, &end, 10);
    if (end == arg || *end != '\0' || pin < 0 || pin > 33) {
      replyError(out, "bad pin");
      return false;
    }
    recorder.probePin(static_cast<uint8_t>(pin), out);
    return false;
  }

  if (strncmp(line, "set", 3) == 0 && (line[3] == ' ' || line[3] == '\0')) {
    if (store.isSaving() || recorder.isRecording()) {
      replyError(out, "busy");
      return false;
    }
    if (!recorder.isReady()) {
      replySensorError(recorder, out, "init failed");
      return false;
    }
    SensorConfig next = recorder.config();
    if (!parseSet(line + 3, next)) {
      replyError(out, "bad config");
      return false;
    }
    if (!recorder.applyConfig(next)) {
      replySensorError(recorder, out, "config failed");
      return false;
    }
    replyConfig(recorder, out);
    return false;
  }

  replyError(out, "unknown command");
  return false;
}
