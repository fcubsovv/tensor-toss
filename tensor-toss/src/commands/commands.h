#pragma once

#include <Arduino.h>

class Recorder;
class PacketSink;
class LocalStore;

// Executes one text command and writes the text reply (if any) to out.
// A successful "start" has no text reply: the binary START packet is the ack.
// Returns true when the caller should reboot after flushing the reply.
bool handleCommand(char* line, Recorder& recorder, PacketSink* sink,
                   LocalStore& store, Print& out);
