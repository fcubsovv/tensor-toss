# Прошивка ESP32 (`tensor-toss/`)

> [!NOTE]
> Прошивка — это источник сырых данных: она опрашивает активные BMI160 по
> SPI/FIFO, упаковывает байты FIFO и метки времени в пакеты, отдаёт поток по
> USB или WiFi UDP и принимает текстовые команды.

## Что происходит внутри

```mermaid
flowchart LR
    subgraph INIT["setup()"]
        I1["prepareCs() для всех CS"] --> I2["SPI.begin()"]
        I2 --> I3["Bmi160::begin()<br/>reset → SPI → CHIP_ID → config"]
        I3 --> I4["активные / failed маски"]
        I4 --> I5["очередь 64 КБ + задачи"]
        I5 --> I6["WiFi STA + UDP"]
    end

    subgraph RUN["loop()"]
        R1["pollSerial()"] --> R2["pollWifi()"]
    end

    subgraph ACQ["acquisitionTask (core 1, prio 5)"]
        A1["каждые 20 мс, если recording"] --> A2["readSensorTime()"]
        A2 --> A3["readFifo() до 1024 Б"]
        A3 --> A4["DATA-пакет в очередь"]
    end

    subgraph TX["senderTask (core 0, prio 3)"]
        T1["взять пакет из очереди"] --> T2["send() в Serial или UDP"]
        T2 -->|"не вышло"| T3["retry через 1 мс"]
        T3 --> T2
    end

    A4 --> T1
```

## Файлы прошивки

| Файл | Роль |
|---|---|
| `src/main.cpp` | `setup()`, `loop()`, разбор строк Serial, вызов `handleCommand`, reboot |
| `src/config.h` | пины, SPI, baud, размер очереди, WiFi-порт, дефолты `RecorderConfig` |
| `src/protocol.h` | `PacketHeader`, `StartPayload`, `StopPayload`, CRC, константы |
| `src/packet_sink.h` | абстракция приёмника пакетов (`send`, `flush`) |
| `src/bmi160/Bmi160.*` | SPI-драйвер BMI160: reset, config, FIFO, SENSORTIME, probe |
| `src/bmi160/bmi160_regs.h` | адреса/биты/масштабы/задержки BMI160 |
| `src/bmi160/sensor_config.*` | `SensorConfig`, enum-ы, парсинг/форматирование `set` |
| `src/recorder/recorder.*` | активные датчики, задачи, очередь, пакеты, start/stop |
| `src/commands/commands.*` | текстовые команды и ответы |
| `src/wifi/wifi_udp.*` | WiFi STA, UDP-сокет, peer, discovery, `UdpReply` |
| `scripts/gen_wifi_config.py` | генерация `.pio/generated/wifi_config.h` из env |
| `platformio.ini` | `env:esp32dev`, Arduino, extra script, monitor 921600 |

## Железо и пины

| Сигнал | GPIO | Куда |
|---|---:|---|
| SCK | 18 | SCL/SCK всех трёх BMI160 |
| MISO | 19 | SDO/SA0 всех трёх |
| MOSI | 23 | SDI/SDA всех трёх |
| CS0 | 16 | CS датчика 0 |
| CS1 | 17 | CS датчика 1 |
| CS2 | 21 | CS датчика 2 |
| UART | USB | 921600 бод |
| WiFi | — | STA, UDP-порт 44444 |

```text
ESP32                 BMI160 #0        BMI160 #1        BMI160 #2
GPIO18 SCK  ─────────── SCK             SCK              SCK
GPIO19 MISO ─────────── SDO             SDO              SDO
GPIO23 MOSI ─────────── SDI             SDI              SDI
GPIO16 CS0  ─────────── CS
GPIO17 CS1  ──────────────────────────── CS
GPIO21 CS2  ───────────────────────────────────────────── CS
3V3 / GND   ─────────── VCC/GND         VCC/GND          VCC/GND
```

> [!WARNING]
> На разных ревизиях GY-BMI160 подписи `SCL/SDA/SA0/CS` могут означать
> `SCK/SDI/SDO/CS`. Проверяй распиновку своей платы; логика 3.3 В, провода
> короткие, общий GND. Питание и безопасность — в [EXPERIMENTS.md](EXPERIMENTS.md).

## Сборка и прошивка

```bash
cd tensor-toss
pio run -e esp32dev            # собрать
pio run -e esp32dev -t upload  # прошить
pio device monitor             # монитор 921600
```

### WiFi-креды без файлов в репозитории

| Что передано в env | Результат |
|---|---|
| `WIFI_SSID=... WIFI_PASSWORD=...` | генерируется `.pio/generated/wifi_config.h` |
| переменные не переданы | используется ранее сгенерированный заголовок, если он есть |
| `WIFI_SSID=""` | WiFi явно отключён |
| заголовка нет и env пуст | WiFi выключен (`# wifi disabled: …`) |

```bash
WIFI_SSID="phone hotspot" WIFI_PASSWORD="secret" pio run -e esp32dev -t upload
```

## BMI160: инициализация и FIFO

### Последовательность `Bmi160::begin`

| Шаг | Действие | Задержка | Зачем |
|---:|---|---:|---|
| 1 | `CMD = SOFT_RESET (0xB6)` | 100 мс | сброс датчика |
| 2 | чтение `SPI_DUMMY (0x7F)` | 10 мс | переключить интерфейс в SPI |
| 3 | чтение `CHIP_ID (0x00)` | — | ожидается `0xD1` |
| 4 | `CMD = ACC_NORMAL (0x11)` | 5 мс | включить акселерометр |
| 5 | `CMD = GYR_NORMAL (0x15)` | 80 мс | включить гироскоп |
| 6 | `applyConfig(cfg)` | — | записать 5 регистров и проверить readback |

### Конфигурация по умолчанию

| Параметр | Значение | Регистр/код |
|---|---|---|
| ODR | 800 Гц | `ACC_CONF`/`GYR_CONF`, код `0x0B` |
| Акселерометр | ±16 g | `ACC_RANGE = 0x0C`, 2048 LSB/g |
| Гироскоп | ±2000 °/с | `GYR_RANGE = 0x00`, 16.4 LSB/(°/с) |
| Фильтры | `normal` | BWP `0x02` для acc и gyro |
| FIFO | gyro + acc + header | `FIFO_CONFIG_1 = 0xD0` |
| SENSORTIME в FIFO | выключен (`fifo_time=0`) | бит `TIME_EN` не ставится |

`applyConfig` пишет `ACC_RANGE`, `GYR_RANGE`, `ACC_CONF`, `GYR_CONF`,
`FIFO_CONFIG_1`, затем читает их обратно. Если readback не совпал — датчик
считается неисправным и исключается из активных.

### Чтение FIFO

| Метод | Что делает |
|---|---|
| `readSensorTime()` | 3 байта `SENSORTIME` → 24-битный счётчик (39.0625 мкс/тик) |
| `readFifo(buf, 1024)` | читает `FIFO_LENGTH & 0x7FF`, затем burst из `FIFO_DATA` |
| `flushFifo()` | `CMD = FIFO_FLUSH (0xB0)` |

> [!TIP]
> `FIFO_DATA` не увеличивает адрес: все байты читаются подряд одним burst.
> Формат кадров FIFO и перевод в СИ — в [DATA.md](DATA.md).

## Задачи и поток пакетов

| Сущность | Параметры | Работа |
|---|---|---|
| `acquisitionTask` | core 1, приоритет 5, стек 6144 | каждые 20 мс при `recording_` вызывает `pollAllSensors()` |
| `senderTask` | core 0, приоритет 3, стек 4096 | берёт пакет из `MessageBuffer`, шлёт в `sink_`, при неудаче retry 1 мс |
| очередь | `kQueueBytes = 64 КБ` | держит пакеты при временной недоступности транспорта |
| `pollMutex_` | мьютекс | сериализует `pollAllSensors`, `start`, `stop` |

### Что делает `pollAllSensors`

```mermaid
sequenceDiagram
    participant T as acquisitionTask
    participant B as BMI160 i
    participant Q as MessageBuffer
    T->>B: t0 = nowRelUs()
    T->>B: st = readSensorTime()
    T->>B: n = readFifo(fifoBuf, 1024)
    T->>B: t1 = nowRelUs()
    alt n > 0
        T->>Q: DATA(sensor=i, t0, t1, st, payload, flags)
        Note over Q: flags |= FIFO_NEAR_FULL, если n ≥ 900
    end
```

- `tStartUs` — время до чтения SENSORTIME и FIFO; `tEndUs` — после FIFO.
- `sensorTime` — значение SENSORTIME на момент `t0`.
- `seq` увеличивается на каждый пакет (START, DATA, STOP) в рамках записи.
- Пакеты разных датчиков идут вперемешку; порядок внутри одного датчика
  сохраняется.

### `start()` и `stop()`

| Операция | Что происходит |
|---|---|
| `start(sink)` | под mutex: сброс счётчиков/seq, `tStartUs_ = esp_timer`, flush FIFO активных, чтение `startSensorTime[]`, enqueue `START` (seq 0), `recording_=true` |
| `stop()` | `recording_=false`, под mutex: `pollAllSensors()` (добрать остаток), enqueue `STOP` с counters/duration, отпустить mutex, ждать `waitDrained(30 с)`; если не дождались — `abortSend_=true` и ждать ещё 1 с; `sink_->flush()` |
| `senderLoop` | при `abortSend_` считает пакет `packetsDropped_` и выходит из цикла отправки |

<details>
<summary>Почему опрос FIFO идёт по очереди, а не параллельно?</summary>

Все три BMI160 сидят на одной шине SPI с общими SCK/MISO/MOSI и отдельными
CS. Одновременно обращаться к ним нельзя: `pollAllSensors()` по очереди
выбирает каждый активный датчик, читает его SENSORTIME и FIFO, и только потом
переходит к следующему. Поэтому у каждого DATA-пакета свои `tStartUs/tEndUs`,
а на host время привязывается через SENSORTIME, а не по номеру пакета.

</details>

## Частичный отказ датчиков

```mermaid
stateDiagram-v2
    [*] --> Init
    Init --> Active: CHIP_ID=0xD1 + config readback ok
    Init --> Failed: нет ответа / неверный ID / readback fail
    Failed --> Inactive: бит в failedMask
    Active --> Disabled: applyConfig() не прошёл
    Disabled --> Inactive
    Active --> Recording: start()
    Recording --> Active: stop()
    Inactive --> [*]: activeCount == 0
```

| Ситуация | Поведение |
|---|---|
| часть датчиков не отвечает | остальные работают; в `info`/`# ready` есть `active_mask`, `failed_mask`; `start`/`set` работают |
| не осталось активных | `recorder.begin()` возвращает false; `# not ready: sensor init failed (recording disabled)`; команды `info`/`discover`/`reboot`/`diag`/`probe` работают |
| `set` не смог применить конфиг к активному | датчик переводится в `failed_mask`; если активных не осталось — ошибка |
| старый host/прошивка | `sensorMask=0` трактуется host как непрерывные id `0..sensorCount-1` |

### Диагностика `diag` / `probe PIN`

| Поле | Смысл | Как читать |
|---|---|---|
| `chip_id` | `CHIP_ID` на рабочей частоте | норма `0xD1` |
| `slow` | `CHIP_ID` на 100 кГц | `0xD1` при плохом `chip_id` → проблема целостности/скорости SPI |
| `miso_idle` | уровень MISO в покое | помогает отличить обрыв/замыкание |
| `cs_pull` | CS подтянут к питанию платы датчика | `0` → линия CS выглядит неподключённой |
| `probe PIN` | проверить другой CS-пин без сброса датчика | ищет рабочее подключение |

Типичные выводы:

- `chip_id=0xFF slow=0xFF cs_pull=0` → CS-провод не подключён/нет подтяжки.
- `chip_id=0xFF slow=0xFF cs_pull=1 miso_idle=1` → CS есть, MISO высокий:
  проверить питание/MOSI/SCK/MISO/сам модуль.
- `chip_id=0x00 slow=0x00` → MISO низкий/замкнут.
- `chip_id=0xD1` на рабочей частоте → датчик отвечает.

## Текстовые команды

| Команда | Ответ | Замечание |
|---|---|---|
| `info` | `OK <config> recording=0/1 active_mask=0x.. [failed_mask=0x..] [ready=0 failed_sensor=N]` | `ready=0` только если активных нет |
| `set odr=800 acc=16g gyr=2000dps acc_filter=normal gyr_filter=normal fifo_time=0` | `OK …` или `ERR …` | ключи: `odr`, `acc`, `gyr`, `acc_filter`, `gyr_filter`, `fifo_time` |
| `start` | бинарный `START` | при ошибке `ERR busy` или `ERR sensor N …` |
| `stop` | `OK` (+ `STOP`, если шла запись) | работает и в покое |
| `discover` | `OK tensor-toss` | для WiFi discovery |
| `diag` | `# diag: …` + строки датчиков | запрещено во время записи (`ERR busy`) |
| `probe PIN` | `OK probe cs=… chip_id=… slow=… cs_pull=…` | PIN `0..33` |
| `reboot` | `OK rebooting` | `ESP.restart()` после flush/delay 50 мс |

> [!IMPORTANT]
> `start` не отвечает текстом `OK`: подтверждение — бинарный `START`-пакет.
> Host `Link.start_stream()` ждёт именно его.

## WiFi UDP

```mermaid
stateDiagram-v2
    [*] --> Disabled: пустой SSID
    [*] --> Connecting: begin(ssid, password)
    Connecting --> Ready: WL_CONNECTED + UDP bind
    Ready --> Lost: WiFi.status != CONNECTED
    Lost --> Connecting: reconnect каждые 5 с
    Ready --> Ready: смена IP → печать # wifi ip
```

- `WifiUdp::begin` включает `WIFI_STA`, `setSleep(false)`, `setAutoReconnect(true)`;
  если SSID пуст — WiFi выключен.
- `poll()` в `loop()` поддерживает соединение, читает одну текстовую
  датаграмму, запоминает `peerIp/peerPort` последнего отправителя.
- `send()` шлёт бинарные пакеты только этому peer; если send не удался,
  `senderTask` повторяет попытку, не разрушая сокет.
- При потере WiFi сокет закрывается, при восстановлении создаётся заново;
  очередь 64 КБ копит пакеты (~1.8 с при 800 Гц). Долгий обрыв → потери
  (`packetsDropped`), это не TCP.
- `discover` broadcast/unicast: ESP32 отвечает `OK tensor-toss`, host
  запоминает адрес и шлёт `start`; после этого ESP32 шлёт поток на peer.
- `UdpReply` буферизует текстовый ответ (512 байт) и отправляет одной
  датаграммой.

## Конфигурация

`tensor-toss/src/config.h` — единственное место для пинов/дефолтов:

| Константа | Значение | Смысл |
|---|---|---|
| `kSckPin`, `kMisoPin`, `kMosiPin` | `18`, `19`, `23` | общая SPI-шина |
| `kCsPins` | `{16, 17, 21}` | CS трёх датчиков |
| `kSensorCount` | `3` | число датчиков |
| `kSpiClockHz` | `1 000 000` | 1 МГц |
| `kSerialBaud` | `921600` | скорость USB |
| `kSerialTxBuffer` | `8192` | TX-буфер Serial |
| `kPollPeriodMs` | `20` | период опроса FIFO |
| `kQueueBytes` | `64 * 1024` | очередь пакетов |
| `kWifiPort` | `44444` | UDP-порт |
| `kWifiReconnectIntervalMs` | `5000` | интервал reconnect |

Дефолты `SensorConfig`: `AccRange::G16`, `GyrRange::DPS2000`, `Odr::HZ800`,
`Filter::NORMAL`, `fifoTime=false`.

## Что проверено и что ограничено

- [x] `pio run -e esp32dev` собирается.
- [x] Прошивка запускается с активным подмножеством датчиков; есть
  `active_mask`/`failed_mask`, `diag`, `probe`.
- [x] Протокол START/DATA/STOP, CRC, WiFi UDP, очередь и повтор отправки.
- [ ] Реальный полный поток трёх датчиков через новый GUI-конвейер ещё не
  прогнан; один из датчиков (S2) требовал проверки/ремонта.
- [ ] Нет повторной доставки потерянных UDP-пакетов и ACK на DATA.
- [ ] Нет SD-карты/автономной записи без ноутбука; питание и провод — отдельно.
