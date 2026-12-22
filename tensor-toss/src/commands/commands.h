#pragma once

#include <Arduino.h>

class Recorder;
class PacketSink;

// Executes one text command and writes the text reply (if any) to out.
// A successful "start" has no text reply: the binary START packet is the ack.
void handleCommand(char* line, Recorder& recorder, PacketSink* sink, Print& out);
