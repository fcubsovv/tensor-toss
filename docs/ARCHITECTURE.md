# Архитектура и поток данных

> [!TIP]
> Здесь карта всего проекта: кто с кем говорит, где лежат файлы, как данные
> превращаются в паспорт тела и что именно проверяется тестами.

## Система в одном взгляде

```mermaid
flowchart TB
    subgraph DEVICE["tensor-toss/ — ESP32"]
        direction LR
        IMU["2–3 × BMI160<br/>SPI + FIFO"] --> REC["Recorder<br/>опрос 20 мс"]
        REC --> Q["MessageBuffer<br/>64 КБ"]
        Q --> SND["Sender<br/>retry send"]
        SND --> SER["USB Serial<br/>921600"]
        SND --> UDP["WiFi UDP<br/>:44444"]
        SND --> FLASH["LocalStore<br/>LittleFS rec_NNN.bin"]
        CMD["commands.cpp"] --> REC
        CMD --> FLASH
    end

    subgraph HOST["host/tensor_toss/ — ноутбук"]
        direction TB
        TR["transport.py<br/>Serial / UDP"] --> LINK["link.py<br/>seq / STOP / START"]
        LINK --> STR["Stream<br/>FIFO → СИ + время"]
        OFF["offline.py<br/>.bin → Stream"] --> STR
        STR --> SESS["session.py<br/>батчи (sid, samples)"]
        SESS --> CLI["live.py<br/>CLI / CSV"]
        IMP["experiment/importer.py"] --> OFF
        IMP --> EXP
        CLI --> IMP
        SESS --> WORK["ui/stream.py<br/>live Link"]
        WORK --> GUI["ui/gui.py<br/>3D + опыты + Import .bin"]
        GUI --> MODEL["model/<br/>Махони, покой, калибровки"]
        GUI --> EXP["experiment/<br/>Calibrate / Throw / Pendulum<br/>контроль активных датчиков"]
        EXP --> STORE["experiment/store.py<br/>reports/…"]
    end

    subgraph CORE["body/ — офлайн-ядро"]
        direction TB
        IO["io/csv.py"] --> FL["core/flight.py<br/>Flight"]
        FL --> ID["identification/<br/>форма I, ЦМ, p_i, C_i"]
        FL --> SEG["experiment/segment.py"]
        SEG --> ID
        FL --> SCALE["scaling/<br/>колебания, маятник, масштаб"]
        ID --> CAMP["experiment/campaign.py"]
        SCALE --> CAMP
        CAMP --> REP["experiment/report.py<br/>summary"]
    end

    SER --> TR
    UDP --> TR
    STORE --> IO
    EXP --> ID
    EXP --> SEG
    EXP --> SCALE
    EXP --> REP
    REP --> OUT["summary.json / summary.md"]
```

<details>
<summary>Почему физика вынесена в отдельный пакет `body/`, а не живёт в GUI?</summary>

`body/` можно запускать без железа, без Tkinter и без serial: на вход подаётся
`Flight` или CSV. Это позволяет проверять формулы на синтетике, повторно
использовать ядро в CLI/скриптах и не смешивать ошибки транспорта с ошибками
модели. Host отвечает только за доставку данных, интерфейс и файлы сессии.

</details>

## Слои и правило зависимостей

| Слой | Путь | Отвечает за | Не содержит |
|---|---|---|---|
| Прошивка | `tensor-toss/` | железо, SPI/FIFO, время ESP32, бинарный поток, команды | физику тела и отчёты |
| Транспорт/устройство | `host/tensor_toss/device/` | разбор пакетов, FIFO-кадров, времени, USB/UDP, offline-`.bin` | GUI и расчёт паспорта |
| Модель host | `host/tensor_toss/model/` | ориентация, покой, калибровки, 3D-алгоритмы | serial и файлы |
| Опыты host | `host/tensor_toss/experiment/` | автоцикл, сессия, импорт `.bin`, вызовы `body` | драйверы железа |
| Интерфейс | `host/tensor_toss/ui/`, `live.py` | CLI, Tkinter, 3D-вид, потоки | физику |
| Офлайн-ядро | `body/` | вся идентификация и отчёты по уже синхронизированным данным | serial, GUI, порты, файлы сессии |

> [!IMPORTANT]
> Физика не смешивается с host: `body/` принимает готовый `Flight` или CSV и
> не знает про serial, Tkinter, WiFi и конкретные порты.

### Зависимости `body/`

```mermaid
flowchart BT
    CORE["core/<br/>constants · tensor · kinematics · model · flight"]
    ID["identification/<br/>inertia · geometry · fit"]
    SC["scaling/<br/>oscillation · inertia · pendulum"]
    EXP["experiment/<br/>segment · campaign · report"]
    IO["io/csv.py"]
    SIM["simulation/flight.py"]
    API["body/__init__.py<br/>публичный фасад"]

    ID --> CORE
    SC --> CORE
    EXP --> CORE
    EXP --> ID
    EXP --> SC
    IO --> CORE
    SIM --> CORE
    API --> CORE
    API --> ID
    API --> SC
    API --> EXP
    API --> IO
    API --> SIM
```

### Зависимости `host/tensor_toss/`

```mermaid
flowchart BT
    CFG["config.py"]
    CSV["io/csv.py"]
    DEV["device/<br/>protocol · bmi160 · timing · transport<br/>→ link → session · offline"]
    MOD["model/<br/>math3d · noise<br/>→ calibration · rest → attitude"]
    EXP["experiment/<br/>store · controller · importer"]
    UI["ui/<br/>stream · frame_average · viewer3d · gui · throw_viewer"]
    CLI["live.py"]

    EXP --> CFG
    EXP --> CSV
    EXP --> DEV
    EXP --> MOD
    UI --> CFG
    UI --> DEV
    UI --> EXP
    UI --> MOD
    CLI --> CFG
    CLI --> CSV
    CLI --> DEV
    CLI -. "ленивый импорт" .-> UI
```

## Дерево репозитория

```text
.
├── README.md                     визитка + быстрый старт
├── AGENTS.md                     правила работы агентов
├── see.py                        CLI Matplotlib-реплея броска (.bin/.csv)
├── docs/                         документация: ARCHITECTURE, BODY, HOST, DATA,
│                                 EXPERIMENTS, FIRMWARE, THEORY,
│                                 THROW_PHYSICS (физика окна/v0/I(t)),
│                                 REPLAY (payload, throw_replay.py, see.py)
├── tensor-toss/                  прошивка ESP32
│   ├── platformio.ini            env esp32dev, monitor 921600
│   ├── scripts/gen_wifi_config.py
│   └── src/
│       ├── main.cpp              setup/loop, Serial + WiFi команды
│       ├── config.h              пины, SPI, очередь, WiFi-порт
│       ├── protocol.h            PacketHeader / StartPayload / StopPayload
│       ├── packet_sink.h         интерфейс приёмника пакетов
│       ├── bmi160/               драйвер + регистры + SensorConfig
│       ├── recorder/             FIFO, очередь, задачи, start/stop
│       ├── commands/             info/set/start/stop/diag/test/probe/save/files/remove/dump
│       ├── storage/              LocalStore: LittleFS-запись и выгрузка
│       └── wifi/                 WifiUdp + UdpReply
├── host/tensor_toss/             приём и автоматизация
│   ├── device/                   protocol, bmi160, timing, transport, link, session, offline
│   ├── model/                    math3d, noise, calibration, rest, attitude
│   ├── experiment/               controller, store, importer, window_report, replay_report
│   ├── io/csv.py                 длинный CSV
│   ├── ui/                       gui, stream, frame_average, viewer3d, throw_viewer (HTML)
│   ├── config.py                 host-дефолты
│   ├── live.py                   CLI
│   ├── __main__.py               python -m tensor_toss
│   └── tests/test_host.py
├── body/                         офлайн-ядро
│   ├── core/                     constants, tensor, kinematics, model, flight
│   ├── identification/           inertia, geometry, fit, motion, tracking
│   ├── scaling/                  oscillation, inertia, pendulum
│   ├── experiment/               segment, windows, campaign, report
│   ├── io/csv.py
│   ├── simulation/flight.py
│   ├── tests/test_body.py
│   └── examples/                 demo.py, from_csv.py
├── modeling/                     исследовательские модели и визуализация
│   ├── visualization/throw_replay.py  визуализация payload реплея (без физики)
│   ├── tests/test_throw_visualization.py
│   └── ...                       ingest/estimation/simulation/geometry (legacy)
├── measurements/                 исходные записи: A/ (2 броска + 2 маятника), reference/throw2.csv
├── reports/                      A/passport/ (итоговый паспорт); сессии <YYYYMMDD_HHMMSS>/ создаются GUI/импортом и игнорируются git
├── templates/                    experiment_log.csv, passport_schema.json, window_config.json
└── personal_tech/                личный PDF/TeX план
```

## Локальная запись без потока host

```
tensor-toss/LocalStore (LittleFS)  ── FILE_DUMP ──▶  host Link.download
        ▲                                              │
        │ save start (WiFi/USB) / кнопка GPIO0         ▼
   Recorder (тот же поток START/DATA/STOP)      device/offline.py → Stream
        ▲                                              │
        │ CLI --flash-record (WiFi/USB) / кнопка GPIO0 ▼
   CLI live.py ── --flash-get / --import ── experiment/importer.py
                                                  → session/raw.csv / source.bin
```

При старте `LocalStore::start()` проверяет свободное место (`~1.08× + 8 КБ`
запаса; при `fifo_time=1` учитывается кадр SENSORTIME) и создаёт следующий
`rec_NNN.bin`; `send()` пишет в буфер 4 КБ и сбрасывает его в файл, а `stop()`
дожидается очереди и `STOP`. `--flash-record` держит link открытым, шлёт
`save start`/`save status`/`save stop` короткими командами по WiFi (или USB),
поток данных пишется в LittleFS и не идёт через WiFi, а `dump` отдаёт чанки по
960 Б в `FILE_DUMP`. Host собирает файл и прогоняет его через тот же
`FifoParser`/`SensorClock`/`SequenceFilter`. Формат `FILE_DUMP` — в
[DATA.md](DATA.md).

## Один отсчёт от датчика до паспорта

```mermaid
sequenceDiagram
    autonumber
    participant IMU as BMI160 (FIFO)
    participant FW as ESP32 Recorder
    participant TR as Transport (USB/UDP)
    participant LK as host Link
    participant ST as Stream + SensorClock
    participant GUI as GUI / Experiment
    participant BODY as body/

    loop каждые 20 мс, пока recording
        FW->>IMU: readSensorTime() + readFifo()
        IMU-->>FW: сырые байты FIFO
        FW->>TR: DATA-пакет (seq, tStart, tEnd, sensorTime, flags)
        TR->>LK: байты потока
        LK->>LK: CRC, фильтр seq/дубликатов
        LK->>ST: Packet
        ST->>ST: FifoParser → СИ, SensorClock → t_us
        ST-->>GUI: batch: (sid, [(t_us, acc, gyro), …])
        GUI->>GUI: запись raw.csv + состояние захвата
        GUI->>BODY: CaptureBuffer → Flight → segment/fit
        BODY-->>GUI: Segment / FlightFit / ScaleResult
        GUI->>GUI: summary.json / summary.md / attempts/*
    end
```

## Синхронизация и устойчивость связи

| Проблема | Механизм в проекте | Где код | Ограничение |
|---|---|---|---|
| Датчики не имеют общего провода времени | `SENSORTIME` 24 бита (25.6 кГц) привязывается к `esp_timer` через `tStartUs`; прошивка перечитывает SENSORTIME/FIFO_LENGTH | `device/timing.py`, `Bmi160.cpp` | опора на `tStartUs`, а не на середину чтения FIFO |
| Переполнение/выбросы 24-битного счётчика | развёртка по модулю $2^{24}$, скользящее окно 64 точки, отбраковка выбросов >5 мс, ресинхронизация после 3 согласованных | `device/timing.py` | опоздавшие пакеты не ломают состояние |
| Уход часов датчика | онлайн-МНК наклона «тики → мкс» по парам `(SENSORTIME, tStartUs)` | `device/timing.py` | наклон ограничен 0.5–2 от номинала |
| Порча FIFO на границах пакетов | `readFifo` читает только целые 13-байтовые кадры, `FIFO_LENGTH` — два одинаковых чтения | `Bmi160.cpp` | хвост остаётся до следующего опроса |
| Пакет пришёл не по порядку | `Link` принимает опоздавшие в окне 4096 seq, дубликаты отбрасывает | `device/link.py` | нет повторной доставки реально потерянных пакетов |
| Потери UDP | прошивка держит пакет в очереди и повторяет отправку; host делает `discover` при простое | `recorder.cpp`, `transport.py` | очередь 64 КБ ≈ 1.8 с при 800 Гц |
| Обрыв USB/перезагрузка | `Link.stop/start_stream` повторяют команды, ждут `# ready`, пересоздают поток | `device/link.py` | старый пакет в полёте может быть потерян |
| Датчик не отвечает при старте | активная маска `sensorMask`, `active_mask`/`failed_mask` в `info`; работают оставшиеся (в т.ч. 2 датчика) | `recorder.cpp`, `commands.cpp` | без активных датчиков запись невозможна |
| Датчик умер во время сессии | прошивка отключает его после `kSensorFailMs`, host — после `DEFAULT_SENSOR_LOST_S`; событие `sensor_lost` | `recorder.cpp`, `experiment/controller.py` | последний активный датчик не отключается; данные до отказа остаются в `raw.csv` |
| Разный набор датчиков в бросках | `Campaign.fit_shape` берёт пересечение `sensor_ids` всех окон (например, 3→2 после отказа) и считает по общим | `body/experiment/campaign.py` | третий датчик из старых бросков не используется; меньше избыточности |
| Маятник измерен не тем датчиком, что задаёт B | `PendulumRecord.sensor_id` + поворот $C_i$ из `shape.sensors.rotations` переводят ось колебания в B | `body/experiment/campaign.py`, `controller.py` | нужна совместимость датчика с формой (его строка в общем наборе) |
| Разные частоты/метки acc и gyro | `CaptureBuffer.flight` выравнивает по объединению метк, затем `flight_from_channels` интерполирует на общую сетку и берёт только активные датчики | `experiment/controller.py`, `body/io/csv.py` | линейная интерполяция сглаживает быстрые пики |

> [!NOTE]
> Подробные формулы времени и протокола — в [DATA.md](DATA.md) и
> [HOST.md](HOST.md); физика синхронизации не влияет на смысл измерений, но
> напрямую влияет на качество `p_i`, `cm` и невязок.

## Форматы данных: кто пишет и кто читает

```mermaid
flowchart LR
    FW["ESP32"] -->|бинарные пакеты| LINK["host Link"]
    LINK -->|CSV --csv / raw.csv| CSV["длинный CSV"]
    LINK -->|batches| GUI["GUI Experiment"]
    GUI -->|"attempts/*_capture.csv, *_window.csv"| CSV
    GUI -->|"attempts/*.json"| JSON["JSON попыток"]
    GUI -->|"summary.json / summary.md"| SUM["сводный отчёт"]
    CSV -->|"load_host_csv"| BODY["body.Flight"]
    BODY -->|"fit_flights"| FIT["форма + геометрия"]
    FIT -->|"scale_inertia"| ABS["абсолютный тензор"]
    ABS --> SUM
    SUM -->|"ручной/будущий экспорт"| PASS["templates/passport_schema.json"]
```

| Артефакт | Кто создаёт | Кто читает | Документ |
|---|---|---|---|
| бинарный поток | прошивка | host `device/` | [DATA.md](DATA.md) |
| длинный CSV `t_us,sensor,…` | `live.py --csv`, GUI `raw.csv`, попытки | `body/io/csv.py` | [DATA.md](DATA.md) |
| `events.jsonl`, `session.json` | `experiment/store.py` | человек/скрипты | [DATA.md](DATA.md) |
| `rec_NNN.bin` | `tensor-toss/storage/local_store.cpp` (LittleFS) | `host/device/offline.py` через `FILE_DUMP` | [DATA.md](DATA.md) |
| `calibration.json` | `Experiment._finish_calibration` | человек, следующие сессии (пока вручную) | [HOST.md](HOST.md) |
| `attempts/*.json` | `Experiment` | человек/разбор | [HOST.md](HOST.md) |
| `summary.json`, `summary.md` | `body/experiment/report.py` | человек, паспорт | [BODY.md](BODY.md) |
| `passport.json`, `report.md`, `viewer.html` | `host/.../window_report.py` (`--analyze-windows`) | человек, 3D-просмотр | [HOST.md](HOST.md) |
| `replay.json`, `report.md`, `viewer.html` | `host/.../replay_report.py` (`--replay`) | человек, авто-3D-просмотр; в payload кадры окон содержат `inertia`/`inertia_valid`, источник `.bin`/`.csv` и `box_scale_source` | [HOST.md](HOST.md), [REPLAY.md](REPLAY.md) |
| PNG/GIF/MP4 реплея окна | `modeling/visualization/throw_replay.py` через `see.py` | человек, покадровый просмотр точного окна | [REPLAY.md](REPLAY.md) |
| `templates/passport_schema.json` | шаблон | ручное заполнение | [DATA.md](DATA.md) |

## Что и как проверяется

| Команда | Что покрывает |
|---|---|
| `PYTHONPATH=. python3 body/tests/test_body.py` | алгебра `I`, Штейнер, форма `I`, ЦМ/`p_i`/`C_i`, общее ускорение, масштаб, трифиляр, крутильный эталон, 4+ оси маятника, сегментация, кампания, отчёт, CSV, два датчика и отказ третьего (пересечение окон, ось маятника в S1), автопоиск/трекинг/траектория |
| `PYTHONPATH=host:. python3 host/tests/test_host.py` | маска активных датчиков, `SensorClock` и выбросы, защита `dt`, фильтр `seq`, декодирование FIFO, полный GUI-сценарий на 2 датчиках, пропавший третий датчик и `sensor_lost`, предупреждение калибровки, импорт `.bin`, загрузка `FILE_DUMP`, CLI `--flash-record` (авто-стоп, повторная запись, Ctrl-C) и `--flash-remove`, офлайн-отчёт `passport.json`/`viewer.html` по окнам, авто-реплей `--replay` из CSV и `.bin` (поля `inertia`/`inertia_valid` в кадрах) и паспорт |
| `PYTHONPATH=. python3 -m unittest modeling.tests.test_throw_visualization -v` | сборка сцены по payload в `throw_replay.py`, $C_i^\top$ и масштаб бокса, fallback старого payload, PNG/GIF без дисплея |
| `python3 see.py measurements/A/throw_001.bin --passport reports/A/passport/passport.json --list-windows` | ручной smoke нового CLI реплея (список окон, `see.py` не требует `PYTHONPATH` из корня) |
| `PYTHONPATH=. python3 body/examples/demo.py` | синтетический полёт → форма → абсолютный паспорт |
| `cd tensor-toss && pio run -e esp32dev` | сборка прошивки |

> [!CAUTION]
> Тесты проверяют математику и программный конвейер на синтетике. Они не
> заменяют проверку реальных логов: шум, клиппинг, дрейф, люфт и потери UDP
> нужно смотреть на железе.

## Куда что добавлять

| Задача | Куда идти | Не трогать |
|---|---|---|
| Новый датчик/пин/частота | `tensor-toss/src/config.h`, `bmi160/` | физику в `body/` |
| Новый пакет/поле протокола | `tensor-toss/src/protocol.h` + `host/.../device/protocol.py` | GUI |
| Новый алгоритм по `Flight` | `body/identification/` или `body/scaling/` | serial/GUI |
| Новый порог сегментации | `body/experiment/segment.py` (dataclass-конфиг) | магические числа в контроллере |
| Новая кнопка/сценарий опыта | `host/.../experiment/controller.py` + `ui/gui.py` | `body/` (если это не физика) |
| Формат отчёта | `body/experiment/report.py` | прошивка |
| Дефолты host | `host/tensor_toss/config.py` | код алгоритмов |

> [!TIP]
> Все потенциально выбираемые числа собраны в явные конфиги:
> `tensor-toss/src/config.h`, `SensorConfig`, `host/tensor_toss/config.py`,
> `FlightSegmentConfig`, `OscillationSegmentConfig` и константы модулей.
