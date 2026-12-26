# Форматы данных и протокол

> [!TIP]
> Один экран — все форматы: байты протокола, кадры FIFO, CSV, файлы сессии,
> JSON-отчёт и шаблоны. Всё little-endian, если не сказано иное.

```mermaid
flowchart LR
    PKT["Бинарный пакет<br/>ESP32 → host"] --> FIFO["FIFO-кадры BMI160<br/>сырые int16"]
    FIFO --> SI["СИ: м/с², рад/с<br/>+ t_us"]
    SI --> CSV["Длинный CSV<br/>t_us,sensor,ax,…"]
    SI --> GUI["GUI Experiment"]
    GUI --> SESSION["reports/body/session/"]
    SESSION --> SUMMARY["summary.json / .md"]
    CSV --> BODY["body.Flight"]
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
| `type` | 2 | 1 | `1=START`, `2=DATA`, `3=STOP` |
| `sensor` | 3 | 1 | физический номер датчика `0..2` или `0xFF` для START/STOP |
| `seq` | 4 | 4 | сквозной номер пакета с 0 на каждую запись |
| `tStartUs` | 8 | 4 | `esp_timer` до чтения SENSORTIME и FIFO, мкс от `start()` |
| `tEndUs` | 12 | 4 | `esp_timer` после чтения FIFO, мкс |
| `sensorTime` | 16 | 4 | 24-битный SENSORTIME (39.0625 мкс/тик), 0 для START/STOP |
| `payloadLen` | 20 | 2 | длина payload, ≤ 1024 |
| `flags` | 22 | 2 | бит 0 `FIFO_NEAR_FULL` (прочитано ≥ 900 байт FIFO) |

| Константа | Значение |
|---|---|
| `PKT_MAGIC` | `0x5AA5` |
| `PKT_TYPE_START / DATA / STOP` | `1 / 2 / 3` |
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

### `StopPayload` — 12 байт

| Поле | Смещение | Размер | Смысл |
|---|---:|---:|---|
| `packetsEnqueued` | 0 | 4 | сколько пакетов попало в очередь |
| `packetsDropped` | 4 | 4 | сколько не влезло/не отправлено |
| `durationUs` | 8 | 4 | длительность записи по `esp_timer` |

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
| `diag` | строки `# diag: …`, `# sensor N …` | диагностика SPI/датчиков |
| `probe PIN` | `OK probe cs=… chip_id=… slow=… cs_pull=…` | проверить CS-пин |
| `reboot` | `OK rebooting` | перезагрузка ESP32 |

- `set` во время записи → `ERR busy`; `start` при активной записи → `ERR busy`.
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

## Сессия GUI

```text
reports/<body_id>/<YYYYMMDD_HHMMSS>/
├── raw.csv                 непрерывный поток всех активных датчиков
├── events.jsonl            журнал событий (JSON Lines)
├── session.json            конфиг устройства и границы сессии
├── calibration.json        последняя статическая калибровка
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
| `raw.csv` | все пришедшие отсчёты, включая покой до/после опытов; сбрасывается на диск каждые 0.5 с |
| `events.jsonl` | `{time, event, …}`; события: `session_started`, `capture_armed`, `capture_cancelled`, `capture_failed`, `calibration_done`, `throw_done`, `pendulum_done`, `campaign_reset`, `session_closed` |
| `session.json` | `schema="vpv.experiment_session.v1"`, `body_id`, `started_at`, `finished_at`, `device` (sensor_ids, mask, ODR, диапазоны, фильтры), имена файлов |
| `calibration.json` | `captured_at`, `finished_at`, `window_s`, `sensor_ids`, `gyro_bias_rad_s` (по id), `acc_bias_m_s2` (по id), `files` |
| `*_capture.csv` | полный буфер захвата с момента нажатия кнопки |
| `*_window.csv` | только найденное окно опыта (для throw/pendulum) |
| `throw_XXX.json` | `index`, `label`, `captured_at`, `finished_at`, `sensor_ids`, `markers_s`, `diagnostics`, `shape_diagnostics`, `files` |
| `pendulum_XXX.json` | `index`, `label`, `mass_kg`, `distance_m`, `omega0_rad_s`, `omega0_error_rad_s`, `gamma_rad_s`, `period_s`, `fit_rms`, `axis_in_B`, `moment_kg_m2`, `sigma_kg_m2`, `markers_s`, `diagnostics`, `files` |
| `summary.json` | `schema="vpv.experiment_report.v1"`, `updated_at`, `mass_kg`, `calibration`, `sensor_ids`, `throws`, `pendulums`, `shape`, `shape_error`, `absolute`, `absolute_error` |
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

## Шаблоны

| Файл | Назначение | Статус |
|---|---|---|
| `templates/experiment_log.csv` | журнал сессий: дата, тело, конфиг, масса, тип опыта, покрытие, качество, оператор | ручное заполнение |
| `templates/passport_schema.json` | расширенный шаблон итогового паспорта тела | **не генерируется автоматически** |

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
