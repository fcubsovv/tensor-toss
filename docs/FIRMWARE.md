# Прошивка ESP32 (`tensor-toss/`)

> [!NOTE]
> Прошивка — это источник сырых данных: она опрашивает активные BMI160 по
> SPI/FIFO, упаковывает байты FIFO и метки времени в пакеты, отдаёт поток по
> USB или WiFi UDP, принимает текстовые команды и умеет автономно писать
> поток в LittleFS (кнопка BOOT/GPIO0 или `save start` по USB/WiFi;
> несколько записей подряд за одну сессию питания ESP32).
> Поддерживается до трёх датчиков; отсутствующие или умершие автоматически
> исключаются, поэтому с двумя датчиками все режимы работают без отдельной
> настройки (при желании можно уменьшить `kSensorCount` до 2).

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
| `src/main.cpp` | `setup()`, `loop()`, разбор строк Serial, вызов `handleCommand`, `flashStore`, кнопка сохранения, reboot |
| `src/config.h` | пины, SPI, baud, размер очереди, WiFi-порт, локальная запись, дефолты `RecorderConfig` |
| `src/protocol.h` | `PacketHeader`, `StartPayload`, `StopPayload`, CRC, константы |
| `src/packet_sink.h` | абстракция приёмника пакетов (`send`, `flush`) |
| `src/bmi160/Bmi160.*` | SPI-драйвер BMI160: reset, config, FIFO, SENSORTIME, probe |
| `src/bmi160/bmi160_regs.h` | адреса/биты/масштабы/задержки BMI160 |
| `src/bmi160/sensor_config.*` | `SensorConfig`, enum-ы, парсинг/форматирование `set` |
| `src/recorder/recorder.*` | активные датчики, задачи, очередь, пакеты, start/stop |
| `src/commands/commands.*` | текстовые команды и ответы (`save/files/remove/dump` и др.) |
| `src/storage/local_store.*` | `LocalStore`: запись потока в LittleFS, список/удаление, выгрузка `FILE_DUMP` |
| `src/wifi/wifi_udp.*` | WiFi STA, UDP-сокет, peer, discovery, `UdpReply` |
| `scripts/gen_wifi_config.py` | генерация `.pio/generated/wifi_config.h` из env |
| `platformio.ini` | `env:esp32dev`, Arduino, extra script, monitor 921600 |

## Железо и пины

| Сигнал | GPIO | Куда |
|---|---:|---|
| SCK | 18 | SCL/SCK всех BMI160 |
| MISO | 19 | SDO/SA0 всех BMI160 |
| MOSI | 23 | SDI/SDA всех BMI160 |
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

> [!NOTE]
> Датчик 2 (CS=21) необязателен: если он не отвечает или отсутствует,
> прошивка оставляет активными датчики 0 и 1 (`active_mask=0x03`,
> `failed_mask=0x04`), и все эксперименты идут на них. Для двух датчиков
> достаточно `kSensorCount = 2` в `config.h`; по умолчанию 3 — чтобы
> подключить третий без перепрошивки.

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
| 1 | чтение `SPI_DUMMY (0x7F)` | 10 мс | после включения BMI160 в I2C-режиме переключить интерфейс в SPI |
| 2 | `CMD = SOFT_RESET (0xB6)` | 100 мс | сброс датчика (теперь команда доходит по SPI) |
| 3 | чтение `SPI_DUMMY (0x7F)` | 10 мс | после сброса интерфейс снова в I2C → вернуть SPI |
| 4 | чтение `CHIP_ID (0x00)` | — | ожидается `0xD1` |
| 5 | `CMD = ACC_NORMAL (0x11)` | 5 мс | включить акселерометр |
| 6 | `CMD = GYR_NORMAL (0x15)` | 80 мс | включить гироскоп |
| 7 | `applyConfig(cfg)` | — | записать 5 регистров и проверить readback |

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
| `readSensorTime()` | 3 байта `SENSORTIME` → 24-битный счётчик (39.0625 мкс/тик); два чтения подряд должны идти вперёд не более чем на 16 тиков, иначе повтор (защита от переноса между байтами) |
| `readFifo(buf, 1024)` | читает `FIFO_LENGTH & 0x7FF` (два одинаковых чтения подряд), затем burst из `FIFO_DATA`; при `fifo_time=0` берёт только целые 13-байтовые кадры `0x8C`, хвост оставляет до следующего опроса |
| `fifoLength()` | длина FIFO без вычитывания — для runtime-диагностики |
| `flushFifo()` | `CMD = FIFO_FLUSH (0xB0)` |

> [!TIP]
> `FIFO_DATA` не увеличивает адрес: все байты читаются подряд одним burst.
> Формат кадров FIFO и перевод в СИ — в [DATA.md](DATA.md).

> [!IMPORTANT]
> Если `readFifo` вернул 0, `pollAllSensors` не создаёт DATA-пакет. При
> молчании активного датчика дольше `kNoDataWarnMs` (1 с) прошивка печатает
> в Serial строку `# sensor N … no FIFO data …` с `chip_id`, `fifo` и
> приращением `sensortime` — видно, живёт ли датчик и идёт ли поток.

> [!NOTE]
> В реальных логах до этой версии встречались кадры с `-12032` raw и дубли
> на границах FIFO-пакетов, а также скачки `t_us`. Причины — чтение нецелого
> числа 13-байтовых кадров, неатомарные чтения `FIFO_LENGTH`/`SENSORTIME` и
> нестабильная частота на шине. Теперь `readFifo` при `fifo_time=0` читает
> только целые кадры, `FIFO_LENGTH` подтверждается двумя одинаковыми
> чтениями, а `SENSORTIME` — двумя последовательными значениями; host
> дополнительно отбраковывает выбросы в `SensorClock` (см. [HOST.md](HOST.md)).

> [!IMPORTANT]
> Если активный датчик перестал давать FIFO-данные дольше `kSensorFailMs`
> (5 с) при живых остальных, прошивка снимает его с `active_mask`, ставит бит
> в `failed_mask` и печатает `# sensor N … disabled after … ms without FIFO
> data`. Так отказ посреди сессии не блокирует запись; последний оставшийся
> датчик не отключается. Host параллельно отбрасывает замолчавший датчик по
> своему таймауту (`DEFAULT_SENSOR_LOST_S = 1 с`) и сохраняет события
> `sensor_lost`.

## Задачи и поток пакетов

| Сущность | Параметры | Работа |
|---|---|---|
| `acquisitionTask` | core 1, приоритет 5, стек 8192 | каждые 20 мс при `recording_` вызывает `pollAllSensors()` |
| `senderTask` | core 0, приоритет 3, стек 8192 | берёт пакет из `MessageBuffer`, шлёт в `sink_`, при неудаче retry 1 мс; после каждого пакета `vTaskDelay(1)` (1 тик), чтобы очередь при медленной записи во flash не морила голодом `IDLE0` и task watchdog; при записи во flash проходит через stdio/LittleFS |
| очередь | `kQueueBytes = 64 КБ` | держит пакеты при временной недоступности транспорта |
| `pollMutex_` | мьютекс | сериализует `pollAllSensors`, `start`, `stop` |

Стеки задач увеличены с 6144/4096 до 8192 Б: путь записи в LittleFS
(senderTask → `File::write` → stdio → VFS → lfs → flash) глубже, чем отправка
по Serial/UDP, а `CONFIG_FREERTOS_WATCHPOINT_END_OF_STACK` и canary сразу
перезагружают ESP32 при переполнении стека. Ошибки создания задач теперь
проверяются в `Recorder::begin()`. Большой `UdpReply` (≈1 КБ на пакет
`FILE_DUMP`) вынесен из стека `loopTask` в статический объект. При старте и
при готовности WiFi прошивка печатает `# heap: free=… min_free=… max_alloc=…`,
чтобы на железе видеть запас кучи после LittleFS и подключения WiFi.

Бюджет RAM по сборке: статические `.data+.bss` ≈60 КБ из 320 КБ, стартовый
heap ≈207 КБ. Из него до WiFi выделяются TX-буфер Serial 8 КБ, очередь 64 КБ,
стеки задач 16 КБ и TCB/мьютексы; остаток делят LittleFS и WiFi/lwIP. Поэтому
запись во flash стартует только при `free>=16 КБ` и `max_alloc>=8 КБ` (нужны
для 4-КБ stdio-буфера `VFSFileImpl`). Фактический запас кучи после подключения
WiFi и high-water mark стеков на железе ещё не измерены.

`CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU0=1` и таймаут task watchdog 5 с:
если `senderTask` на core 0 долго не отдаёт процессор при непрерывной очереди
(например, LittleFS пишет медленнее потока датчиков), `IDLE0` не успевает
сбросить watchdog → panic/ребут. Поэтому `senderTask` после каждого пакета
делает `vTaskDelay(1)`. При таком ребуте файл `rec_NNN.bin` может остаться
размером 0: LittleFS фиксирует размер файла только при `flush`/`close`.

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
    else n == 0 и молчание ≥ 1 с
        T->>T: Serial "# sensor i … no FIFO data …" (раз в секунду)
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

Все BMI160 (до трёх) сидят на одной шине SPI с общими SCK/MISO/MOSI и
отдельными CS. Одновременно обращаться к ним нельзя: `pollAllSensors()` по
очереди выбирает каждый активный датчик, читает его SENSORTIME и FIFO, и
только потом переходит к следующему. Поэтому у каждого DATA-пакета свои
`tStartUs/tEndUs`, а на host время привязывается через SENSORTIME, а не по
номеру пакета. При двух датчиках просто пропускаются биты, отсутствующие в
`active_mask`.

</details>

## Локальная запись во flash

```mermaid
flowchart LR
    BTN["Кнопка GPIO0<br/>save start (USB/WiFi)<br/>CLI --flash-record"] --> REC["Recorder::start(LocalStore)"]
    REC --> Q["та же очередь пакетов"]
    Q --> SND["senderTask"]
    SND -->|"PacketSink::send"| BUF["буфер 4 КБ"]
    BUF --> LS["LocalStore<br/>LittleFS /rec_NNN.bin"]
    LS -->|"30 с / переполнение / ошибка"| AUTO["poll() → stop()"]
    LS -->|"dump"| DUMP["FILE_DUMP-пакеты<br/>host --flash-get"]
```

По умолчанию используется штатная таблица разделов Arduino с разделом
`spiffs` (~1.4 МБ): `LocalStore::begin()` монтирует на нём LittleFS
(автоформат при первом запуске). Файл записи — обычный поток бинарных
пакетов `START/DATA/STOP` в том же формате, что и по USB/WiFi, поэтому
host разбирает его тем же `Stream`/`FifoParser`/`SensorClock`.

| Параметр (`config.h`) | Значение | Смысл |
|---|---:|---|
| `kLocalSaveSeconds` | `30` | длительность по умолчанию для кнопки и `save start` |
| `kLocalMaxSaveSeconds` | `30` | максимальная длительность одной записи |
| `kLocalWriteBufferBytes` | `4096` | буфер пакетов перед записью в LittleFS (меньше блокировок senderTask) |
| `kLocalSaveButtonPin` | `0` | GPIO0 (BOOT) на devkit, active-low; `-1` отключает кнопку |
| `kLocalSaveButtonDebounceMs` | `50` | антидребезг кнопки |

Перед стартом `LocalStore::start()` проверяет свободное место:
`activeCount × (frameBytes·ODR + (1000/kPollPeriodMs)·(sizeof(PacketHeader)+2))
· seconds · 1.08 + 8 КБ`, где `frameBytes = 13` для обычного FIFO и
`13 + 4 = 17` при `fifo_time=1` (кадр SENSORTIME `0x44` + 3 байта). На 800 Гц
один датчик даёт ≈0.39 МБ на 30 с с запасом, два — ≈0.77 МБ, три — ≈1.15 МБ
(раздел `spiffs` ≈1.4 МБ). На двух датчиках одна запись 10 с занимает
≈0.26 МБ, поэтому за одну сессию питания ESP32 можно сделать несколько
записей подряд (до заполнения flash). `activeCount` считается по
`active_mask`, поэтому после отказа третьего датчика порог автоматически
пересчитывается под два. Если места меньше — `ERR flash full`; если куча
почти исчерпана (меньше 16 КБ свободно или максимальный блок меньше 8 КБ,
нужные для 4-килобайтного stdio-буфера `VFSFileImpl`) — `ERR low heap`.
Лимит записи `maxBytes_ = freeBytes() - 8 КБ` резервирует место под метаданные
LittleFS, а `flushWriteBuffer()` проверяет его до записи, не переполняя раздел.
Во время записи `send()` складывает пакеты в буфер `kLocalWriteBufferBytes` и
сбрасывает его в файл по заполнению; при `write != len` или превышении лимита
поднимается флаг `failed_`, и `loop()` через `flashStore.poll()` штатно
останавливает запись. По истечении `seconds` `poll()` также автоматически
вызывает `stop()`. `Recorder::stop()` дожидается отправки очереди, сбрасывает
буфер и только после этого закрывает файл, поэтому в успешный файл попадают
и `STOP`, и хвост данных. Поиск следующего имени (`rec_NNN.bin`) читает имена
через `getNextFileName()` без открытия старых файлов и лишних 4-КБ буферов.

| Команда / действие | Ответ | Поведение |
|---|---|---|
| кнопка GPIO0 (короткое нажатие) | `# save started by button: …` / `# save stopped by button: …` | старт, если `recorder` свободен и готов; стоп, если идёт локальная запись; во время потока через host — игнорируется |
| `save start [seconds]` | `OK save started file=rec_NNN.bin seconds=…` или `ERR …` | по USB или WiFi; `seconds` по умолчанию 30, допустимо `1..30`; `ERR busy`, `ERR too long`, `ERR flash full`, `ERR low heap`, `ERR sensor …` |
| `save stop` | `OK saved file=… bytes=… duration_ms=… dropped=… enqueued=…` или `ERR save failed: …` | останавливает локальную запись и `Recorder`, отдаёт счётчики пакетов |
| `save status` | `OK saving=0/1 file=… bytes=… elapsed_ms=… failed=0/1 dropped=…` | текущее состояние (после авто-стопа `elapsed_ms` — итоговая длительность, `failed=1` — ошибка записи); по нему host узнаёт о завершении записи |
| `files` | `OK free=… files=name:size,…` или `ERR busy` | список файлов в корне LittleFS и свободные байты; во время записи — `ERR busy`, чтобы не трогать LittleFS параллельно с `senderTask` |
| `remove NAME` | `OK` или `ERR bad name`, `not found`, `remove failed`, `busy` | удалить файл (имя `[A-Za-z0-9_.-]`, до 32 символов) |
| `dump NAME OFFSET LENGTH` | бинарный `FILE_DUMP` (один чанк) или `ERR …` | `LENGTH` 1..960; при `busy` (идёт запись) — `ERR busy`; `OFFSET`/`LENGTH` проверяются по размеру файла |

Имя нового файла выбирается как следующий номер после максимального
существующего `rec_%03u.bin` (до 999), поэтому несколько циклов
`save start` → `save stop`/авто-стоп в одной сессии дают `rec_001.bin`,
`rec_002.bin`, … без перезагрузки ESP32. Команды `save` принимаются и из
Serial, и из WiFi UDP (`pollWifi` → `handleCommand` → `UdpReply`): WiFi
используется только для короткого управления, а поток данных пишется в
LittleFS без потерь даже при просадках WiFi. Во время локальной записи
команды `start`, `save start`, `diag`, `test`, `probe`, `set`, `remove`,
`dump`, `files` возвращают `ERR busy`; `info` и `save status` доступны.
`stop` останавливает локальную запись. После завершения файл можно скачать с
host (CLI `--flash-list`/`--flash-get`; в GUI остаётся только `Import .bin`):

```bash
PYTHONPATH=host:. python3 -m tensor_toss --flash-list
PYTHONPATH=host:. python3 -m tensor_toss --flash-get rec_001.bin --raw-out rec_001.bin
PYTHONPATH=host:. python3 -m tensor_toss --import rec_001.bin --body-id B --reports-dir reports
```

> [!NOTE]
> `save stop` при ошибке записи печатает `ERR save failed`, а автоматическая
> остановка в `poll()` — `# save failed: … file=… bytes=…` или
> `# save done: … duration_ms=…` в Serial. По WiFi авто-остановка видна через
> `save status`: `saving=0`, а `failed=1` отличает ошибку записи от
> успешного завершения. При старте в Serial выводятся
> `# flash: littlefs ready free=… bytes`, `# save button: GPIO0 (30 s)` и
> `# heap: free=… min_free=… max_alloc=…`.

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
| часть датчиков не отвечает (типично: умер S2) | остальные работают, в т.ч. два; в `info`/`# ready` есть `active_mask`, `failed_mask`; `start`/`set`/`save` работают; `sensorCount`/`sensorMask` в `START` содержат только активные |
| активный датчик замолчал во время записи | после `kSensorFailMs` (5 с) снимается с `active_mask`, если остался хотя бы один; host теряет его раньше по `DEFAULT_SENSOR_LOST_S` (1 с) и продолжает опыты |
| не осталось активных | `recorder.begin()` возвращает false; `# not ready: sensor init failed (recording disabled)`; команды `info`/`discover`/`reboot`/`diag`/`test`/`probe` работают |
| `set` не смог применить конфиг к активному | датчик переводится в `failed_mask`; если активных не осталось — ошибка |
| старый host/прошивка | `sensorMask=0` трактуется host как непрерывные id `0..sensorCount-1` |
| разреженные id (например, 0 и 2) | `sensorMask` хранит физические биты; host, `Stream`, `LocalStore` и `body` используют id из маски |

### Диагностика: `diag`, `test [N]`, `probe PIN`

| Команда | Что делает | Когда использовать |
|---|---|---|
| `diag` | быстрый срез по всем датчикам: пины, `chip_id` в 4 комбинациях `mode0/mode3 × 1 МГц/100 кГц`, подсказки | после загрузки или при `init failed` |
| `test [N]` | полный тест реакции датчика `N` (или всех): пины, SPI-матрица, регистры, запись/чтение, ход `SENSORTIME`, заполнение FIFO и разбор первого кадра | когда нужно понять, жив ли датчик и что именно не работает |
| `probe PIN` | тот же SPI-тест на произвольном CS-пине без сброса датчика; ищет рабочее подключение | проверить другой CS или найти перепутанный провод |

`diag` и `test` печатают строки `# ...` и завершают ответ строкой `OK`.
`probe PIN` печатает подробные строки `# ...`, затем итог `OK probe ...`.
Во время записи или сохранения во flash команды `diag`, `test`, `probe` возвращают `ERR busy`.

#### Поля пинов и SPI

| Поле | Смысл | Как читать |
|---|---|---|
| `cs_pull` | CS с внутренней подтяжкой вниз | `1` — есть внешняя подтяжка к VCC; `0` — обрыв CS или на модуле нет подтяжки |
| `cs_up` | CS с внутренней подтяжкой вверх | `0` — CS прижат к GND/замкнут |
| `miso_idle` | MISO без внутренних подтяжек | высокий уровень в покое **не доказывает**, что датчик жив |
| `miso_pd` | MISO с внутренней подтяжкой вниз | `1` — линия подтянута к VCC снаружи; `0` — внешней подтяжки нет, уровень плавает |
| `miso_pu` | MISO с внутренней подтяжкой вверх | `0` — MISO прижат к GND/замкнут |
| `bus` | SPI-передача `A5 5A 3C C3` при всех `CS=HIGH` | норма: `rx=FF FF FF FF`; если `rx` повторяет `tx` — `MOSI` и `MISO` замкнуты (или стоит перемычка loopback) |
| `lines` | `SCK/MOSI/MISO` с внутренними подтяжками вниз/вверх (`pd`/`pu`) | норма: `pd=1` (внешняя подтяжка к VCC есть), `pu=1` (линия не прижата к GND); `mosi pd=0` → обрыв `MOSI` на стороне ESP32 |
| `chip_id`, `slow` | `CHIP_ID` на 1 МГц и 100 кГц (mode0) | норма `0xD1` |
| `spi mode0/3 @ …` | `CHIP_ID` в четырёх комбинациях | `ok` только при `0xD1`; ответ только на 100 кГц → проблемы целостности/частоты |
| `regs` | `PMU_STATUS`, `ERR_REG`, `STATUS`, `ACC_CONF/GYR_CONF`, диапазоны, `FIFO_CONFIG_1` | у рабочего датчика `PMU_STATUS`: `acc=1 gyr=1` |
| `write/read FIFO_CONFIG_1` | временно меняет бит `TIME_EN` и возвращает обратно | проверяет, что запись по MOSI доходит; `FAIL` → MOSI/CS/SCK |
| `sensortime` | приращение 24-битного счётчика за 20 мс | норма ≈ 512 тиков (20 мс); `0` или скачок → датчик не тикает |
| `fifo` | байты FIFO после `flush` и паузы 60 мс | норма ≈ `ODR × 0.06 × 13` Б; первый байт кадра `0x8C` (acc+gyro) |
| `frame0` | сырые `int16` первого кадра | ненулевые значения покоя; все нули → датчик отдаёт пустые данные |

<details>
<summary>Пример `test` при «все нули»: chip_id=0x00, но miso_idle=1</summary>

```text
# test: sck=18 miso=19 mosi=23 clock=1000000 slow_clock=100000
# bus: all CS high, tx=A5 5A 3C C3 rx=FF FF FF FF
# bus: MISO stays high while unselected (ok)
# lines: sck=18 (pd=1 pu=1) mosi=23 (pd=1 pu=1) miso=19 (pd=1 pu=1)
# sensor 0 (cs=16): chip_id=0x00 slow=0x00 miso_idle=1 cs_pull=1 state=failed
#   pins: cs_pull=1 cs_up=1 miso_idle=1 miso_pd=0 miso_pu=1
#   -> MISO floats high at idle (no external pull-up): idle high is not proof of a live sensor
#   spi mode0 @ 1000000 Hz: chip_id=0x00 FAIL (expected 0xD1)
#   spi mode0 @ 100000 Hz: chip_id=0x00 FAIL (expected 0xD1)
#   spi mode3 @ 1000000 Hz: chip_id=0x00 FAIL (expected 0xD1)
#   spi mode3 @ 100000 Hz: chip_id=0x00 FAIL (expected 0xD1)
#   -> no response: every read is 0x00, MISO is low while CS is active
#      check 3V3/GND, SCK, MOSI, MISO and CS; MISO idle high does not prove a live sensor
OK
```

Здесь `miso_pd=0` показывает, что линия не подтянута снаружи: высокий
`miso_idle=1` — просто плавающий уровень, а не признак живого датчика.

</details>

<details>
<summary>Пример `test` для живого датчика</summary>

```text
# sensor 0 (cs=16): chip_id=0xD1 slow=0xD1 miso_idle=1 cs_pull=1 state=active
#   pins: cs_pull=1 cs_up=1 miso_idle=1 miso_pd=1 miso_pu=1
#   spi mode0 @ 1000000 Hz: chip_id=0xD1 ok
#   spi mode0 @ 100000 Hz: chip_id=0xD1 ok
#   spi mode3 @ 1000000 Hz: chip_id=0xD1 ok
#   spi mode3 @ 100000 Hz: chip_id=0xD1 ok
#   regs: PMU_STATUS=0x05 (acc=1 gyr=1) ERR_REG=0x00 STATUS=0x..
#         ACC_CONF=0xAB ACC_RANGE=0x0C GYR_CONF=0xAB GYR_RANGE=0x00
#         FIFO_CONFIG_1=0xD0 FIFO_LENGTH=0 B
#   write/read FIFO_CONFIG_1: wrote 0xD2 -> read 0xD2 (expect 0xD2) ok; restored 0xD0 ok
#   sensortime: 0x... -> 0x..., +512 ticks = 20.0 ms per 20 ms ok
#   fifo: after flush=0 B, after 60 ms=520 B (~40.0 frames, expected ~48.0 at 800 Hz)
#   fifo bytes: 8C ...
#   frame0 0x8C: gyro=(...) acc=(...) raw LSB
OK
```

Если `chip_id=0xD1`, но `PMU_STATUS` не `acc=1 gyr=1` или FIFO пуст —
датчик отвечает на регистры, но не запущен/не настроен.

</details>

#### Типичные выводы

- `bus: rx mirrors tx` → `MOSI` и `MISO` замкнуты между собой (или на шине
  осталась перемычка loopback): при чтении прошивка шлёт нули, поэтому все
  датчики видят `chip_id=0x00`, хотя `miso_pd=1` и `miso_idle=1`. Искать
  перемычку/согнутый провод/касание пинов, особенно у недавно открученного
  датчика.
- `bus` в норме (`rx=FF FF FF FF`), но все датчики дают `chip_id=0x00`, а
  `lines: mosi ... pd=0` → обрыв общего `MOSI` (GPIO23 → SDI/SDA датчиков):
  на стороне датчиков линия подтянута к VCC и воспринимается как `0xFF`
  (чтение служебного регистра `0x7F` даёт `0x00`), поэтому все датчики
  одновременно отвечают нулями. Проверить целостность провода `MOSI` и
  пайки, особенно у недавно открученного модуля. Если `mosi pd=1`, но
  подозрение остаётся — прозвонить `GPIO23` ↔ `SDI/SDA` мультиметром.
- Все 4 чтения `chip_id=0x00`, `miso_idle=1`, `miso_pd=0` → MISO просто
  плавает высоко; датчик не отвечает: проверить общий `3V3`, `GND`, `SCK`,
  `MOSI`, `MISO` (частая причина — перепутаны `MISO`/`MOSI` или нет земли).
- Все 4 чтения `0x00`, `miso_pd=1`, но `bus` в норме (`rx=FF FF FF FF`) →
  линия подтянута, но датчик её не ведёт/прижимает вниз: проверить питание
  модулей, `SCK`/`MOSI`, `CS`; отключать датчики по одному.
- Все 4 чтения `0xFF` → MISO оборван/не подключён или датчик без питания.
- `0xD1` только на 100 кГц или mode3 → сигнал целостен только на медленной
  шине: короче провода, общий `GND`, уменьшить `kSpiClockHz`.
- `0xD1` есть, `PMU_STATUS` не `acc=1 gyr=1` или FIFO пуст → датчик отвечает
  на регистры, но не запущен/не настроен; перезагрузить после исправления
  питания/шин.
- `0xD1` есть, `write/read ... FAIL` → датчик читается, но запись не проходит:
  проверить `MOSI`, `CS`, `SCK`.
- `0xD1`, `sensortime` тикает, FIFO заполняется, `frame0` не нулевой → датчик
  и SPI работают; искать причину на стороне host/парсинга/порта.

#### Что печатает сама прошивка в Serial

| Когда | Строка |
|---|---|
| успешная инициализация | `# sensor N (cs=X): ok chip_id=0xD1 clock=1000000 Hz` |
| ошибка инициализации | `# sensor N (cs=X): init failed, chip_id=0x..` + полный отчёт `test` по этому датчику |
| итог инициализации | `# sensors: active=… failed=… active_mask=0x.. failed_mask=0x..` |
| запись идёт, датчик молчит ≥ 1 с | `# sensor N (cs=X): no FIFO data for … ms (chip_id=… fifo=… B sensortime=… +… ticks)` — раз в секунду |
| поток восстановился | `# sensor N (cs=X): FIFO data resumed after … ms` |
| в FIFO неожиданный заголовок | `# sensor N (cs=X): unexpected FIFO header 0x.. (first bytes: …)` — раз в секунду |

## Текстовые команды

| Команда | Ответ | Замечание |
|---|---|---|
| `info` | `OK <config> recording=0/1 active_mask=0x.. [failed_mask=0x..] [ready=0 failed_sensor=N]` | `ready=0` только если активных нет |
| `set odr=800 acc=16g gyr=2000dps acc_filter=normal gyr_filter=normal fifo_time=0` | `OK …` или `ERR …` | ключи: `odr`, `acc`, `gyr`, `acc_filter`, `gyr_filter`, `fifo_time` |
| `start` | бинарный `START` | при ошибке `ERR busy` или `ERR sensor N …` |
| `stop` | `OK` (+ `STOP`, если шла запись) | работает и в покое |
| `discover` | `OK tensor-toss` | для WiFi discovery |
| `diag` | `# diag: …` + строки датчиков + `OK` | быстрый срез; запрещено во время записи (`ERR busy`) |
| `test [N]` | `# test: …` + подробный отчёт + `OK` | `N` = `0..2` или все; запрещено во время записи/flash |
| `probe PIN` | `# ...` + `OK probe cs=… chip_id=… slow=… cs_pull=…` | PIN `0..33`; SPI в mode0/mode3 на 1 МГц/100 кГц |
| `save start [sec]`, `save stop`, `save status` | `OK …` / `ERR …` | локальная запись в LittleFS по USB или WiFi, несколько записей подряд (см. выше) |
| `files` | `OK free=… files=…` | список локальных записей |
| `remove NAME` | `OK` / `ERR …` | удалить локальную запись |
| `dump NAME OFFSET LENGTH` | бинарный `FILE_DUMP` / `ERR …` | выгрузка чанка локальной записи хосту |
| `reboot` | `OK rebooting` | `ESP.restart()` после flush/delay 50 мс |

> [!IMPORTANT]
> `start` не отвечает текстом `OK`: подтверждение — бинарный `START`-пакет.
> Host `Link.start_stream()` ждёт именно его. Успешный `save start` отвечает
> текстом `OK …`, а поток в это время не идёт: файл пишется во flash.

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
- `UdpReply` буферизует ответ в буфере 990 байт (помещается полный
  `FILE_DUMP`-пакет: 24 + 4 + 960 + 2) и отправляет его датаграммами не
  длиннее буфера; длинные текстовые диагностики режутся на несколько
  датаграмм, а host склеивает их как байтовый поток.

## Конфигурация

`tensor-toss/src/config.h` — единственное место для пинов/дефолтов:

| Константа | Значение | Смысл |
|---|---|---|
| `kSckPin`, `kMisoPin`, `kMosiPin` | `18`, `19`, `23` | общая SPI-шина |
| `kCsPins` | `{16, 17, 21}` | CS до трёх датчиков (третий необязателен) |
| `kSensorCount` | `3` | сколько CS опрашивать при старте; отсутствующие исключаются, можно поставить `2` |
| `kSpiClockHz` | `1 000 000` | 1 МГц |
| `kSerialBaud` | `921600` | скорость USB |
| `kSerialTxBuffer` | `8192` | TX-буфер Serial |
| `kPollPeriodMs` | `20` | период опроса FIFO |
| `kQueueBytes` | `64 * 1024` | очередь пакетов |
| `kNoDataWarnMs` | `1000` | порог молчания активного датчика для Serial-диагностики |
| `kSensorFailMs` | `5000` | после какого молчания отключить датчик, если есть другой активный |
| `kLocalSaveSeconds` | `30` | длительность локальной записи по умолчанию, с |
| `kLocalMaxSaveSeconds` | `30` | максимальная длительность локальной записи, с |
| `kLocalSaveButtonPin` | `0` | GPIO кнопки локальной записи (BOOT, active-low), `-1` — выключить |
| `kLocalSaveButtonDebounceMs` | `50` | антидребезг кнопки, мс |
| `kWifiPort` | `44444` | UDP-порт |
| `kWifiReconnectIntervalMs` | `5000` | интервал reconnect |

Дефолты `SensorConfig`: `AccRange::G16`, `GyrRange::DPS2000`, `Odr::HZ800`,
`Filter::NORMAL`, `fifoTime=false`.

## Что проверено и что ограничено

- [x] `pio run -e esp32dev` собирается.
- [x] Прошивка запускается с активным подмножеством датчиков (1–3); есть
  `active_mask`/`failed_mask`, `diag`, `test`, `probe`.
- [x] При отказе датчика при старте или во время записи остальные работают;
  `START`/`LocalStore` считают только активные (два датчика — штатный режим).
- [x] Подробная диагностика реакции датчика (`test`) и runtime-логи молчания
  собираются; проверка на реальном железе — после прошивки.
- [x] Протокол START/DATA/STOP, CRC, WiFi UDP, очередь и повтор отправки.
- [x] Локальная запись в LittleFS (`LocalStore`, кнопка GPIO0, команды
  `save/files/remove/dump`, пакет `FILE_DUMP`), сборка проходит.
- [ ] Реальная запись ~30 с, несколько записей подряд, `--flash-record` по
  WiFi, выгрузка и импорт на железе ещё не проверены (ожидаемый объём для
  2 датчиков ≈0.77 МБ на 30 с).
- [ ] Реальный полный поток двух датчиков (S0+S1) через GUI-конвейер после
  исправлений FIFO/SENSORTIME ещё не прогнан; третий датчик сейчас не
  используется (ранее давал завышенный сырой `|a|` ≈10.2 м/с²).
- [ ] Нет повторной доставки потерянных UDP-пакетов и ACK на DATA.
- [ ] Нет SD-карты; локальная запись живёт на встроенном flash ~1.4 МБ.
