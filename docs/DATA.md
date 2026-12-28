# Форматы данных и протокол

> [!TIP]
> Один экран — все форматы: байты протокола, кадры FIFO, CSV, файлы сессии,
> JSON-отчёт и шаблоны. Всё little-endian, если не сказано иное.

```mermaid
flowchart LR
    PKT["Бинарный пакет<br/>ESP32 → host"] --> FIFO["FIFO-кадры BMI160<br/>сырые int16"]
    PKT -->|"save в LittleFS"| REC["rec_NNN.bin<br/>START / DATA / STOP"]
    REC -->|"dump → FILE_DUMP"| PKT
    FIFO --> SI["СИ: м/с², рад/с<br/>+ t_us"]
    SI --> CSV["Длинный CSV<br/>t_us,sensor,ax,…"]
    SI --> GUI["GUI Experiment"]
    GUI --> SESSION["reports/<body>/<session>/"]
    SESSION --> SUMMARY["summary.json / .md"]
    CSV --> BODY["body.Flight"]
    REC -->|"host --import"| SESSION
```

## Бинарный протокол ESP32 ↔ host

Общий источник истины: `tensor-toss/src/protocol.h` и
`host/tensor_toss/device/protocol.py`.

```text
┌──────────────── PacketHeader (24 байта) ────────────────┬──────────────┬─────────┐
│ magic u16 │ type u8 │ sensor u8 │ seq u32 │ tStart u32   │ payloadLen   │ CRC16   │
│           │         │           │         │ tEnd u32     │ u16          │ u16     │
│           │         │           │         │ sensorTime   │ flags u16    │         │
└─────────────────────────────────────────────────────────┴──────────────┴─────────┘
                                                           payload (0..1024)
```

| Поле `PacketHeader` | Смещение | Размер | Смысл |
|---|---:|---:|---|
| `magic` | 0 | 2 | `0x5AA5` |
| `type` | 2 | 1 | `1=START`, `2=DATA`, `3=STOP`, `4=FILE_DUMP` |
| `sensor` | 3 | 1 | физический номер датчика `0..2` или `0xFF` для START/STOP/FILE_DUMP |
| `seq` | 4 | 4 | сквозной номер пакета с 0 на каждую запись; у `FILE_DUMP` — `offset` чанка |
| `tStartUs` | 8 | 4 | `esp_timer` до чтения SENSORTIME и FIFO, мкс от `start()`; 0 у FILE_DUMP |
| `tEndUs` | 12 | 4 | `esp_timer` после чтения FIFO, мкс; 0 у FILE_DUMP |
| `sensorTime` | 16 | 4 | 24-битный SENSORTIME (39.0625 мкс/тик), 0 для START/STOP/FILE_DUMP |
| `payloadLen` | 20 | 2 | длина payload, ≤ 1024 |
| `flags` | 22 | 2 | бит 0 `FIFO_NEAR_FULL` (прочитано ≥ 900 байт FIFO) |

| Константа | Значение |
|---|---|
| `PKT_MAGIC` | `0x5AA5` |
| `PKT_TYPE_START / DATA / STOP / FILE_DUMP` | `1 / 2 / 3 / 4` |
| `PKT_DUMP_MAX_CHUNK` | `960` байт данных в одном `FILE_DUMP` |
| `PKT_SENSOR_NONE` | `0xFF` |
| `PKT_MAX_SENSORS` | `3` |
| `PKT_MAX_PAYLOAD` | `1024` |
| `PKT_CRC_SIZE` | `2` |
| CRC | CRC-16/CCITT-FALSE: poly `0x1021`, init `0xFFFF`, по header + payload |

### `StartPayload` — 32 байта

| Поле | Смещение | Размер | Смысл |
|---|---:|---:|---|
| `sensorCount` | 0 | 1 | число **активных** датчиков |
| `odrCode` | 1 | 1 | код ODR в регистрах BMI160 |
| `accRange` | 2 | 1 | код `ACC_RANGE` |
| `gyrRange` | 3 | 1 | код `GYR_RANGE` |
| `accFilter` | 4 | 1 | код BWP акселерометра |
| `gyrFilter` | 5 | 1 | код BWP гироскопа |
| `fifoTime` | 6 | 1 | 1, если в FIFO включены кадры SENSORTIME |
| `sensorMask` | 7 | 1 | бит `i` = 1, если физический датчик `i` активен |
| `accLsbPerG` | 8 | 4 | float, LSB на 1 g |
| `gyrLsbPerDps` | 12 | 4 | float, LSB на 1 °/с |
| `odrHz` | 16 | 4 | float, частота выборки |
| `startSensorTime[3]` | 20 | 12 | три u32: SENSORTIME сразу после `flushFifo()` |

> [!NOTE]
> Старые прошивки могли класть в `sensorMask` ноль. Host трактует это как
> непрерывные id `0..sensorCount-1` (`active_sensor_ids`).
> Если третий датчик отсутствует/умер, текущая прошивка кладёт в `START`
> `sensorCount=2`, `sensorMask=0x03` (S0+S1) или, например, `0x05` для
> разреженных S0+S2; `DATA` идут только от активных id, а `Stream`,
> `LocalStore` и `body` работают с этим подмножеством без специального режима.

### `StopPayload` — 12 байт

| Поле | Смещение | Размер | Смысл |
|---|---:|---:|---|
| `packetsEnqueued` | 0 | 4 | сколько пакетов попало в очередь |
| `packetsDropped` | 4 | 4 | сколько не влезло/не отправлено |
| `durationUs` | 8 | 4 | длительность записи по `esp_timer` |

### `FILE_DUMP` — выгрузка локальной записи

| Поле | Смещение | Размер | Смысл |
|---|---:|---:|---|
| заголовок | 0 | 24 | `type=4`, `sensor=0xFF`, `seq=offset`, `tStart=tEnd=sensorTime=0`, `flags=0`, `payloadLen=4+len` |
| `offset` | 24 | 4 | u32 смещение чанка в файле (`/rec_NNN.bin`) |
| данные | 28 | 1..960 | байты файла с этого смещения (последний чанк может быть короче) |
| CRC | 28+len | 2 | обычный CRC-16 по header+payload |

- Полный размер пакета ≤ `24 + 4 + 960 + 2 = 990` байт (помещается в один
  UDP-датаграм `UdpReply` и в буфер Serial).
- Команда `dump NAME OFFSET LENGTH` (`1 ≤ LENGTH ≤ 960`, `OFFSET < size`)
  возвращает ровно один `FILE_DUMP`; при `OFFSET ≥ size` — `ERR bad offset`.
  Host (`Link.download`) запрашивает чанки по 960 байт, проверяет `offset`,
  `seq` и CRC, при таймауте повторяет команду и собирает файл; размер файла
  заранее известен из `files`.
- `FILE_DUMP` не входит в `seq`-поток записи и отдаётся только в покое:
  во время записи/сохранения `dump` отвечает `ERR busy`.

### Жизненный цикл пакетов

```mermaid
sequenceDiagram
    participant H as host
    participant F as ESP32
    H->>F: start (текст)
    F-->>H: START seq=0 (payload 32 Б)
    loop запись
        F-->>H: DATA seq=1… (payload = FIFO одного датчика)
        F-->>H: DATA seq=2… (другой датчик, пакеты вперемешку)
    end
    H->>F: stop (текст)
    F-->>H: STOP seq=N (payload 12 Б)
    F-->>H: OK
```

- `seq` сбрасывается в 0 на каждый `start`; `START` имеет `seq=0`.
- `DATA` одного датчика содержит сырые байты FIFO; кадр BMI160 может быть
  разрезан между пакетами — `FifoParser` склеивает поток по каждому датчику.
- Локальная запись `/rec_NNN.bin` в LittleFS — это тот же поток пакетов
  `START/DATA/STOP` (заголовки, payload, CRC), без `FILE_DUMP` и без ACK;
  при двух активных датчиках в файле только их `DATA`-пакеты. Каждый новый
  `save start` в той же сессии ESP32 создаёт следующий `rec_NNN.bin`
  (`rec_001.bin`, `rec_002.bin`, …); в `send()` пакеты буферизуются по 4 КБ,
  а `STOP` и хвост буфера сбрасываются при остановке до закрытия файла.
- Host ищет `magic`, проверяет длину и CRC; мусор/битые пакеты отбрасываются
  со счётчиками `malformed`/`crc_errors`.

## FIFO BMI160: кадры и СИ

`host/tensor_toss/device/bmi160.py` разбирает FIFO-поток с заголовками.

| Байт-заголовок | Что дальше | Размер | Результат |
|---|---|---|---|
| `0x8C` | 6 × int16 | 13 Б | gyro xyz + acc xyz |
| `0x84` | 3 × int16 | 7 Б | acc xyz |
| `0x88` | 3 × int16 | 7 Б | gyro xyz |
| `0x44` | 3 байта SENSORTIME | 4 Б | пропуск кадра времени |
| `0x40`, `0x48` | 1 байт | 2 Б | skip / config change |
| иначе | — | 1 Б | пропуск байта |

$$
a\,[\text{м/с}^2]=\text{raw}\cdot\frac{9.80665}{\text{LSB/g}},\qquad
\omega\,[\text{рад/с}]=\text{raw}\cdot\frac{\pi/180}{\text{LSB/(°/с)}}.
$$

| Диапазон acc | Код | LSB/g | Диапазон gyro | Код | LSB/(°/с) |
|---|---:|---:|---|---:|---:|
| ±2 g | `0x03` | 16384 | ±125 °/с | `0x04` | 262.4 |
| ±4 g | `0x05` | 8192 | ±250 °/с | `0x03` | 131.2 |
| ±8 g | `0x08` | 4096 | ±500 °/с | `0x02` | 65.6 |
| ±16 g | `0x0C` | 2048 | ±1000 °/с | `0x01` | 32.8 |
| — | — | — | ±2000 °/с | `0x00` | 16.4 |

| ODR, Гц | Код | Фильтр | Код |
|---:|---:|---|---:|
| 25 / 50 / 100 / 200 | `0x06` / `0x07` / `0x08` / `0x09` | `osr4` | `0x00` |
| 400 / 800 / 1600 | `0x0A` / `0x0B` / `0x0C` | `osr2` | `0x01` |
| — | — | `normal` | `0x02` |

> [!IMPORTANT]
> По умолчанию `fifoTime=false`: кадры SENSORTIME в FIFO не добавляются.
> `sensorTime` в заголовке пакета всё равно читается регистром `SENSORTIME`
> перед чтением FIFO и используется для привязки времени.

<details>
<summary>Как вручную проверить пакет из потока?</summary>

1. Найди байты `A5 5A` (little-endian `0x5AA5`).
2. Прочитай 24 байта заголовка: `type`, `sensor`, `seq`, `payloadLen`.
3. Возьми `payloadLen` байт payload и 2 байта CRC.
4. Посчитай CRC-16/CCITT-FALSE по заголовку и payload — должно совпасть.
5. Для `DATA` отдай payload в `FifoParser` выбранного датчика; для `START`/
   `STOP` разбери `StartPayload`/`StopPayload` по таблицам выше.

</details>

## Текстовые команды

| Команда | Ответ | Действие |
|---|---|---|
| `info` | `OK odr=… acc=… gyr=… … recording=… active_mask=0x… [failed_mask=0x…] [ready=0 failed_sensor=N]` | конфиг и состояние |
| `set odr=… acc=… gyr=… acc_filter=… gyr_filter=… fifo_time=0/1` | `OK …` или `ERR …` | применить конфиг к активным датчикам |
| `start` | бинарный `START`-пакет (успех) или `ERR busy` / `ERR sensor …` | начать запись |
| `stop` | `OK` (+ бинарный `STOP`, если шла запись) | остановить запись |
| `discover` | `OK tensor-toss` | найти ESP32 в WiFi |
| `diag` | строки `# diag: …`, `# sensor N …` + `OK` | быстрый срез SPI/пинов/`chip_id` в mode0/mode3 на 1 МГц и 100 кГц |
| `test [N]` | строки `# test: …`, `# sensor N …`, `#   ...` + `OK` | полный тест реакции датчика: пины, регистры, запись/чтение, `SENSORTIME`, FIFO и первый кадр |
| `probe PIN` | строки `# ...` + `OK probe cs=… chip_id=… slow=… cs_pull=… miso_idle=… cs_up=… miso_pd=… miso_pu=…` | проверить произвольный CS-пин без сброса датчика |
| `save start [sec]` | `OK save started file=rec_NNN.bin seconds=…` или `ERR …` | начать локальную запись во flash по USB или WiFi (1..30 с, по умолчанию 30; можно несколько раз за сессию) |
| `save stop` | `OK saved file=… bytes=… duration_ms=… dropped=… enqueued=…` или `ERR …` | остановить локальную запись и получить счётчики пакетов |
| `save status` | `OK saving=0/1 file=… bytes=… elapsed_ms=… failed=0/1 dropped=…` | состояние локальной записи; после авто-стопа `saving=0`, `elapsed_ms` — итоговая длительность, `failed=1` — ошибка записи |
| `files` | `OK free=<bytes> files=name:size,…` | свободное место и файлы LittleFS |
| `remove NAME` | `OK` или `ERR …` | удалить локальный файл |
| `dump NAME OFFSET LENGTH` | бинарный `FILE_DUMP` или `ERR …` | выдать один чанк файла (1..960 Б) |
| `reboot` | `OK rebooting` | перезагрузка ESP32 |

- `set` во время записи → `ERR busy`; `start` при активной записи → `ERR busy`.
- Локальная запись (`save`/кнопка) занимает тот же `Recorder`: во время неё
  `start`, `set`, `diag`, `test`, `probe`, `remove`, `dump` → `ERR busy`;
  `files`/`info`/`save status` доступны. `stop` останавливает и локальную
  запись.
- Команды `save`/`files`/`remove`/`dump` принимаются и по Serial, и по WiFi
  UDP (в ответ хосту идёт только короткий текст, а данные пишутся в flash).
  CLI-режим `--flash-record [SECONDS]` шлёт `stop` + `save start`, опрашивает
  `save status` и по `Ctrl-C` шлёт `save stop`; пакеты потока по WiFi при этом
  не передаются. Повторный запуск без перезагрузки ESP32 создаёт следующий
  `rec_NNN.bin`.
- Если активных датчиков нет, `start`/`set` возвращают
  `ERR sensor N (cs=…, chip_id=0x…) init failed`.
- Успешный `start` не печатает текстовый `OK`: подтверждение — бинарный `START`.

## Длинный CSV host

Пишется `live.py --csv`, GUI `raw.csv` и файлами попыток.

```csv
t_us,sensor,ax_m_s2,ay_m_s2,az_m_s2,gx_rad_s,gy_rad_s,gz_rad_s
123456,0,0.012,-0.004,9.803,0.001,-0.002,0.000
```

| Столбец | Смысл |
|---|---|
| `t_us` | микросекунды общего времени (из `SensorClock`) |
| `sensor` | физический номер датчика (`0..2`, может быть разреженным) |
| `ax_m_s2 … az_m_s2` | ускорение в осях датчика, м/с² |
| `gx_rad_s … gz_rad_s` | угловая скорость в осях датчика, рад/с |

- Неполные строки (нет acc или gyro) пишутся пустыми полями и пропускаются
  при чтении `load_host_csv`.
- `body/io/csv.py` сортирует метки, убирает дубликаты времени, линейно
  интерполирует каждый канал на общую равномерную сетку в пересечении
  интервалов; частота по умолчанию — медианный шаг всех датчиков.
- Старый широкий CSV прошивки (`t_us,s0_ax,…`) и бинарные пакеты 40 байт в
  текущий конвейер не входят.

## Локальная запись и импорт

| Артефакт | Где | Смысл |
|---|---|---|
| `/rec_NNN.bin` | LittleFS ESP32 (раздел `spiffs`, ~1.4 МБ) | поток `START/DATA/STOP`; имя `rec_001.bin`, `rec_002.bin`, … |
| `source.bin` | сессия host (только импорт) | точная копия исходного `.bin` |
| `session.json.source` | сессия host | `kind` = `"flash"` или `"file"`, `name` = имя на устройстве/файл, `file="source.bin"`, `bytes=N` |

- Импорт декодирует `.bin` тем же `Stream`/`FifoParser`/`SensorClock` и
  `SequenceFilter`, что и живой поток; результаты пишутся в `raw.csv` и
  `summary.json`/`summary.md` (пустые опыты, пока их не запустят).
- В `events.jsonl` добавляются `recording_imported` и `recording_decoded`;
  последний содержит `samples`, `packets`, `duration_s`, `crc_errors`,
  `malformed`, `lost`, `duplicates`.
- Размер и свободное место: при 3×800 Гц 30 с ≈1.05 МБ (с запасом
  `1.08× + 8 КБ` ≈1.14 МБ), при 2×800 Гц — ≈0.70 МБ (с запасом ≈0.77 МБ),
  10 с на двух датчиках — ≈0.26 МБ, поэтому в разделе ~1.4 МБ помещается
  несколько последовательных записей; подробности и команды — в
  [FIRMWARE.md](FIRMWARE.md) и [HOST.md](HOST.md).

## Сессия GUI

```text
reports/<body_id>/<YYYYMMDD_HHMMSS>/
├── raw.csv                 непрерывный поток всех активных датчиков
├── events.jsonl            журнал событий (JSON Lines)
├── session.json            конфиг устройства и границы сессии
├── calibration.json        последняя статическая калибровка
├── source.bin              исходный .bin (только для импортированной сессии)
├── attempts/
│   ├── calibration_001_capture.csv
│   ├── throw_001_capture.csv
│   ├── throw_001_window.csv
│   ├── throw_001.json
│   ├── pendulum_001_capture.csv
│   ├── pendulum_001_window.csv
│   └── pendulum_001.json
├── summary.json            машинный сводный отчёт
└── summary.md              человекочитаемый отчёт
```

| Файл | Содержимое |
|---|---|
| `raw.csv` | все пришедшие отсчёты, включая покой до/после опытов; сбрасывается на диск каждые 0.5 с (при импорте — декодированный `.bin`) |
| `source.bin` | исходный локальный `.bin` (копируется при `--import`, `--flash-get`, GUI `Import .bin`) |
| `events.jsonl` | `{time, event, …}`; события: `session_started`, `capture_armed`, `capture_cancelled`, `capture_failed`, `calibration_done`, `throw_done`, `pendulum_done`, `campaign_reset`, `session_closed`, `sensor_lost` (`sensors`, `remaining`, `reason`, `stream_time_us`); при импорте — `recording_imported`, `recording_decoded` |
| `session.json` | `schema="vpv.experiment_session.v1"`, `body_id`, `started_at`, `finished_at`, `device` (стартовые sensor_ids/mask, ODR, диапазоны, фильтры), имена файлов; при импорте — `source` (`kind/name/file/bytes`); при `sensor_lost` стартовая маска не переписывается, текущие id — в `summary.json` |
| `calibration.json` | `captured_at`, `finished_at`, `window_s`, `sensor_ids` (реально откалиброванные), `gyro_bias_rad_s` (по id), `acc_bias_m_s2` (по id), `raw_acc_norm_m_s2` (сырая норма среднего acc в покое, по id), `warnings` (если отклонение нормы от $g$ больше 0.20 м/с²), `files` |
| `*_capture.csv` | полный буфер захвата с момента нажатия кнопки |
| `*_window.csv` | только найденное окно опыта (для throw/pendulum) |
| `throw_XXX.json` | `index`, `label`, `captured_at`, `finished_at`, `sensor_ids`, `markers_s`, `diagnostics`, `shape_diagnostics`, `files` |
| `pendulum_XXX.json` | `index`, `label`, `mass_kg`, `distance_m`, `omega0_rad_s`, `omega0_error_rad_s`, `gamma_rad_s`, `period_s`, `fit_rms`, `axis_in_B`, `moment_kg_m2`, `sigma_kg_m2`, `markers_s`, `diagnostics`, `files` |
| `summary.json` | `schema="vpv.experiment_report.v1"`, `updated_at`, `mass_kg`, `calibration`, `sensor_ids` (живые активные на момент отчёта; история отказов — в `events.jsonl`), `throws`, `pendulums`, `shape`, `shape_error`, `absolute`, `absolute_error` |
| `summary.md` | краткий отчёт: форма, абсолютный тензор, калибровка, броски, маятники |

### `summary.json`: форма и абсолютный тензор

```json
{
  "schema": "vpv.experiment_report.v1",
  "shape": {
    "inertia_trace1": [[...]],
    "principal_moments": [...],
    "principal_axes": [[...]],
    "cm_m": [...],
    "sensor_positions_m": [[...]],
    "sensor_rotations": [[[...]]],
    "diagnostics": {"shape_rank": 5, "shape_condition": 0.0,
                    "shape_residual": 0.0, "rotation_residual": 0.0}
  },
  "absolute": {
    "inertia_kg_m2": [[...]],
    "principal_moments": [...],
    "principal_axes": [[...]],
    "factor": 0.0,
    "relative_error": 0.0,
    "consistency": 0.0,
    "cm_m": [...],
    "equivalent_box_m": {"a": 0.0, "b": 0.0, "c": 0.0},
    "equivalent_ellipsoid_semi_axes_m": {"a": 0.0, "b": 0.0, "c": 0.0}
  }
}
```

> [!NOTE]
> `shape` появляется после первого успешного броска, `absolute` — после
> маятника и формы. Если расчёт не удался, поля `shape_error`/`absolute_error`
> содержат текст ошибки, а соответствующий объект равен `null`.

### Офлайн-отчёты и демо-JSON

- `vpv.window_analysis.v1` (`passport.json` из `--analyze-windows`) и
  `vpv.replay.v1` (`replay.json` из `--replay`) содержат блок `replay` для
  3D-плеера `--view`; при передаче `--passport` в `replay.json` также
  копируется `passport` — исходный паспорт плюс вычисленные
  `principal_moments_trace1`, `absolute_scale_factor_kg_m2`,
  `absolute_principal_moments_kg_m2`.
- В автореплее (`vpv.replay.v1`) кадры окон и `replay.timeline` содержат,
  кроме `q`, `omega`, `position`, `box_sides`, `ratios`, полный тензор формы
  `inertia` (`N×3×3`, $I/\operatorname{tr}I$ в осях B, с внедиагональными
  компонентами). По нему плеер строит скользящий метрический эллипсоид
  инерции (индикатрису $x^T I x=\text{const}$, полуоси $\propto 1/\sqrt{I_i}$);
  при наличии в `passport` массы и `absolute_inertia_kg_m2` общий масштаб
  $k_g^2$, $k_g=(\det(I/m))^{1/6}$, даёт физические метры.
- `vpv.body_passport.v1` (`reports/A/passport/passport.json`) открывается
  `--view` как текстовое окно результатов паспорта.
- `vpv.pendulum_demo.v1` (`reports/A/demo/pendulum_*.json`) содержит
  `plot` (`t_s`, `measured_rad_s`, `model_rad_s`, огибающие), `fit`,
  `dynamic_arm`, `moment`, встроенный `passport` и `source` для 2D-графика
  маятника в `--view`.

## Шаблоны

| Файл | Назначение | Статус |
|---|---|---|
| `templates/experiment_log.csv` | журнал сессий: дата, тело, конфиг, масса, тип опыта, покрытие, качество, оператор | ручное заполнение |
| `templates/passport_schema.json` | расширенный шаблон итогового паспорта тела | **не генерируется автоматически** |
| `templates/window_config.json` | пример разметки окон бросков и покоя для `--analyze-windows` | вход для `host/.../window_report.py` |

> [!WARNING]
> `templates/passport_schema.json` — заготовка для ручного/будущего экспорта.
> Текущий GUI пишет `summary.json` по схеме `vpv.experiment_report.v1`;
> названия полей у них различаются.

### Журнал эксперимента

| Колонка | Пример | Смысл |
|---|---|---|
| `date`, `time` | `2026-12-20`, `18:20` | когда |
| `body_id`, `config` | `B`, `box_120x80x50` | тело и конфигурация |
| `mass_kg` | `0.350` | масса |
| `sensor_setup` | `s0 center,s1 +x5cm` | где датчики |
| `experiment_type` | `static`, `six_position`, `flight`, `pendulum` | тип опыта |
| `surface`, `drop_or_angle`, `fill` | `+z`, `~0.8m`, `30%` | условия |
| `file` | `throw_B_01.csv` | файл/попытка |
| `quality` | `ok`, `clipping`, `bad` | качество |
| `operator`, `notes` | `oleg`, `наклон оси 25°` | кто и комментарий |

## Единицы и соглашения

| Величина | Единицы | Система |
|---|---|---|
| время в пакете/CSV | мкс | `esp_timer` / общее время host |
| ускорение | м/с² | оси датчика, затем `B` после поворотов |
| угловая скорость | рад/с | оси датчика, затем `B` |
| длины, ЦМ, `p_i` | м | `B`, начало — первый активный датчик |
| тензор инерции | кг·м² | `B`, относительно ЦМ |
| форма тензора | безразм. | $\operatorname{tr}=1$ |
| SENSORTIME | тик = 39.0625 мкс | 25.6 кГц, 24 бита |
| маятник: масса, плечо | кг, м | ввод в GUI |
