# Host: приём, визуализация и автоматизация (`host/tensor_toss/`)

> [!NOTE]
> Host — это ноутбук: он принимает бинарный поток, переводит его в СИ,
> синхронизирует датчики, показывает 3D-ориентацию, управляет опытами и
> сохраняет сессию. Физика паспорта живёт в `body/`, а не здесь.

## Дерево и зависимости

```text
host/tensor_toss/
├── config.py             дефолты отчётов/статики/поиска
├── live.py               CLI: живой вывод, --csv, --gui
├── __main__.py           python -m tensor_toss
├── device/
│   ├── protocol.py       пакеты, CRC, START/STOP, маска датчиков
│   ├── bmi160.py         FIFO-кадры → СИ
│   ├── timing.py         SensorClock: SENSORTIME → общее время
│   ├── transport.py      Serial / UDP, discovery, recover
│   ├── link.py           команды, Stream, seq-фильтр, пакеты
│   └── session.py        контекст записи для CLI и GUI
├── model/
│   ├── math3d.py         Vec3, Quat
│   ├── noise.py          шумовая модель, KP/KI, пороги
│   ├── calibration.py    static_bias, Calibration, ZARU
│   ├── rest.py           окно покоя 0.5 с
│   └── attitude.py       фильтр Махони, линейное ускорение
├── experiment/
│   ├── controller.py     Experiment: автоцикл опытов
│   └── store.py          ExperimentStore: reports/body/session
├── io/csv.py             длинный CSV
└── ui/
    ├── gui.py            Tkinter-окно
    ├── stream.py         фоновый поток приёма
    ├── viewer3d.py       3D-отрисовка
    └── frame_average.py  среднее за кадр
```

```mermaid
flowchart LR
    CLI["live.py"] --> SESS["device/session.py"]
    SESS --> LINK["device/link.py"] --> TRANS["transport.py"]
    LINK --> STREAM["Stream<br/>FifoParser + SensorClock"]
    SESS --> BATCH["batches"]
    BATCH --> CLI
    BATCH --> WORK["ui/stream.py"]
    WORK --> GUI["ui/gui.py"]
    GUI --> MODEL["model/attitude.py"]
    GUI --> EXP["experiment/controller.py"]
    EXP --> STORE["experiment/store.py"]
    EXP --> BODY["body/"]
    MODEL --> CAL["calibration.py"] --> NOISE["noise.py"]
    MODEL --> REST["rest.py"]
```

## Запуск CLI

```bash
pip install -r host/requirements.txt
PYTHONPATH=host python3 -m tensor_toss [опции]
```

| Опция | По умолчанию | Смысл |
|---|---|---|
| `--port PORT` | автоопределение | USB serial порт; ищется CH340 (`VID 0x1A86`) |
| `--baud N` | `921600` | скорость serial |
| `--wifi` | выкл. | использовать WiFi UDP вместо USB |
| `--host IP` | broadcast discovery | адрес ESP32 для WiFi; требует `--wifi` |
| `--wifi-port N` | `44444` | UDP-порт ESP32 |
| `--acc-range` | из прошивки | `2g/4g/8g/16g` |
| `--gyro-range` | из прошивки | `125dps/250dps/500dps/1000dps/2000dps` |
| `--odr` | из прошивки | `25/50/100/200/400/800/1600` |
| `--acc-filter`, `--gyr-filter` | из прошивки | `osr4/osr2/normal` |
| `--fifo-time` | выкл. | включить SENSORTIME-кадры в FIFO |
| `--csv PATH` | нет | писать длинный CSV |
| `--refresh HZ` | `5.0` | частота обновления терминала |
| `--gui` | выкл. | открыть Tkinter-окно |
| `--reports-dir DIR` | `reports` | корень отчётов GUI |
| `--body-id ID` | `body` | идентификатор тела в пути отчётов |

Если переданы `--odr`, `--acc-range` и т.п., host перед стартом потока
отправляет `set …`; иначе используются настройки прошивки.

Примеры:

```bash
# USB + CSV
PYTHONPATH=host python3 -m tensor_toss --csv capture.csv

# WiFi без указания IP (broadcast discover)
PYTHONPATH=host python3 -m tensor_toss --wifi

# WiFi с явным IP
PYTHONPATH=host python3 -m tensor_toss --wifi --host 192.168.43.123

# GUI с автоциклом опытов
PYTHONPATH=host:. python3 -m tensor_toss --gui --reports-dir reports --body-id B
```

Терминал печатает последние `acc`/`gyro` по активным датчикам, измеренную
частоту, `lost` и `crc`. При простое печатает `# no data; reconnecting...`,
после восстановления — `# stream resumed`. `Ctrl-C` корректно шлёт `stop` и
печатает сводку `packets/dropped/duration/seq_lost/crc`.

## GUI

```bash
PYTHONPATH=host:. python3 -m tensor_toss --gui --reports-dir reports --body-id B
```

### Элементы окна

| Элемент | Что делает |
|---|---|
| `Sensor: S0/S1/S2` | выбрать датчик для 3D-вида; недоступные (не в маске) отключены |
| `Calibrate (gravity down)` | калибровка выбранного датчика для визуализации: наклон по гравитации |
| `Calibrate body (flat)` | запомнить текущую позу как «тело плашмя на столе» |
| `Mass, kg` | масса тела для маятника/паспорта |
| `Pendulum arm d, m` | расстояние от оси маятника до ЦМ |
| `Calibrate static` | статическая калибровка **для опытов**: ~1 с покоя |
| `Throw` | вооружить захват броска |
| `Pendulum` | вооружить захват колебаний маятника |
| `Reset campaign` | очистить накопленные броски/маятники/калибровку (файлы остаются) |
| Правая панель | `acc/gyro`, `rest`, система `sensor/body (flat)`, линейное ускорение за кадр, углы, кватернион |
| 3D-вид | плата, оси, гравитация `g`, стрелка `a`; мышь вращает камеру |

> [!WARNING]
> Это две разные калибровки:
> - **Calibrate (gravity down) / Calibrate body (flat)** — только для
>   выбранного датчика и 3D-визуализации;
> - **Calibrate static** — для автоцикла опытов: считает смещения всех
>   активных датчиков и сохраняет их в `calibration.json`, после чего они
>   вычитаются из бросков и маятника.

## Поток данных host

```mermaid
sequenceDiagram
    participant W as stream_worker (поток)
    participant Q as queue
    participant G as GUI._pump (30 мс)
    participant E as Experiment
    participant M as AttitudeEstimator
    participant V as Viewer3D

    W->>Q: ("info", StartInfo)
    W->>Q: ("batch", sid, [(t_us, acc, gyro), …])
    G->>Q: get_nowait()
    G->>E: feed(sid, samples) → raw.csv, capture
    G->>M: update(t_us, acc, gyro)
    M-->>G: q, linear_acc_world
    G->>V: render(q_body, frame_avg_acc)
```

- Фоновый поток `ui/stream.py` держит `Session` и кладёт в очередь `info`,
  `status`, `batch`, `error`, `done`.
- GUI обрабатывает очередь в главном потоке (`_pump` каждые 30 мс); все записи
  в файлы идут из главного потока.
- `FrameAverage` интегрирует линейное ускорение трапециями по реальным меткам
  времени и отдаёт среднее за прошедший кадр — частота кадров не фиксирована.

## Декодирование, время и устойчивость

### `Stream.samples`

1. `FifoParser` принимает payload DATA-пакета и склеивает FIFO-кадры по
   каждому датчику (кадр может быть разрезан между пакетами).
2. `SensorClock.sample_times_us` даёт время каждой выборки.
3. Возвращается список `(t_us, Sample)`; GUI/CLI получают батчи.

### `SensorClock`

| Шаг | Что делает |
|---|---|
| развёртка | 24-битный SENSORTIME → непрерывный счётчик по модулю $2^{24}$ |
| опоздавший пакет | если шаг назад ≥ половины диапазона — не меняет состояние, помечается `fresh=False` |
| онлайн-наклон | МНК по парам `(unwrapped, anchor_us)`; наклон ограничен 0.5–2 от номинала 39.0625 мкс/тик |
| привязка | последняя выборка пакета = `tStartUs`; предыдущие отстоят на `ticks_per_sample * slope` |
| fallback | если `sensorTime=0` — шаг по номинальному ODR |

### `Link` и `seq`

| Механизм | Значение/поведение |
|---|---|
| повтор команд | `command`/`stop`/`start_stream` повторяют команду раз в 1 с до ответа |
| `stop` | понимает и текстовый `OK`, и бинарный `STOP`; после `STOP` читает `OK` |
| `start_stream` | при `ERR busy` пытается сначала остановить запись, потом снова `start` |
| дубликаты | `seq` уже в окне принятых → отбрасывается, `stats.duplicates++` |
| опоздавшие | принимаются в окне 4096; `stats.lost` уменьшается, если был пропуск |
| пропуски | скачок `seq` вперёд → `stats.lost += gap` |
| stall/recover | если нет пакетов 0.5 с — `on_stall(True)`, раз в 0.5 с `transport.recover()` |
| конец потока | `PKT_STOP` сохраняет `stop_info` и завершает итератор |

> [!CAUTION]
> Реальной повторной доставки потерянных пакетов нет: `seq`-фильтр только
> честно считает потери и принимает опоздавшие. При длинных обрывах UDP
> данные теряются; для офлайн-измерений предпочтителен USB.

## Ориентация, покой и калибровки

### Шумовая модель (`model/noise.py`)

| Величина | Формула/значение |
|---|---|
| шум gyro | `0.008 °/с/√Гц = 1.396e-4 рад/с/√Гц` |
| шум acc | `180e-6 g/√Гц` |
| полоса | $\sqrt{ODR/2}$ |
| $\sigma_{acc},\sigma_{gyro}$ | плотность × полоса |
| `acc_gate` | $\max(3\sigma_{acc}, 0.10g)$ |
| `rest_acc_std` | $5\sigma_{acc}$ |
| `rest_gyro_std` | $5\sigma_{gyro}$ |
| `KP` | $\sigma_{gyro}/\sigma_{acc}=0.7757\ \text{с}^{-1}$ |
| `KI` | $KP^2/4=0.1504\ \text{с}^{-2}$ |
| порог покоя по gyro | `0.5 °/с` от текущей оценки смещения |

### Окно покоя (`model/rest.py`)

- `SampleWindow`: окно `WINDOW_S = 0.5 с`, статистика среднего и СКО за O(1).
- Разрыв времени > `MAX_GAP_S = 0.25 с` очищает окно (например, после обрыва).
- `steady`: СКО gyro/acc не выше `rest_gyro_std`/`rest_acc_std`.
- `is_resting`: окно заполнено, `steady`, среднее gyro отличается от текущего
  `gyro_bias` не более чем на `0.5 °/с`, $|\,|a_{mean}-b_a|-g\,|\le$ `acc_gate`.

### Фильтр Махони (`model/attitude.py`)

$$
e = v_{meas}\times v_{est},\qquad
\omega = \omega_{gyro}-b+\text{KP}\,e,\qquad
\dot b = -\text{KI}\,e,
$$

$$
q_{k+1}=q_k\otimes\left[\cos\frac{|\omega|dt}{2},
\sin\frac{|\omega|dt}{2}\frac{\omega}{|\omega|}\right].
$$

- `v_meas` — нормированный `acc`; `v_est` — предсказанный «верх» в осях
  датчика; при $|\,|a|-g\,| >$ `acc_gate` инновация обнуляется.
- В покое работает ZARU: `gyro_bias` экспоненциально тянется к среднему gyro
  окна с $\tau=1$ с.
- `linear_acc_world = q.rotate(acc - acc_bias) - g·e_z`.
- `calibrate_gravity`: `static_bias` даёт `gyro_bias = mean_gyro`,
  `acc_bias = mean_acc - up*g` (только вдоль гравитации), начальный `q`
  переводит `up` в `+Z`.
- `calibrate_body_flat`: запоминает `body_offset = q.conjugate()`, далее
  модель показывается как `q_body = q * body_offset`.

> [!WARNING]
> Без магнитометра **yaw не наблюдается**: он интегрируется гироскопом и
> медленно уходит. ZARU уменьшает дрейф в покое, но вращение медленнее
> ~0.5 °/с неотличимо от смещения. Одноточечная калибровка acc убирает только
> продольное смещение; поперечное остаётся.

<details>
<summary>Почему фильтр Махони, а не полный EKF?</summary>

Для 3D-вида нужна простая и предсказуемая оценка наклона: гироскоп
интегрируется точным кватернионным шагом, акселерометр подправляет наклон
через ошибку $e=v_{meas}\times v_{est}$, а коэффициенты `KP`/`KI` выводятся
из шумовых плотностей BMI160 (оптимальный одномерный комплементарный фильтр,
критическое демпфирование контура смещения). Нет матриц ковариации и
настройки под конкретный полёт; для паспорта тела ориентация в мире всё равно
не нужна — важны $\omega$ и относительные оси.

</details>

<details>
<summary>Что происходит, если пакет потерялся?</summary>

`Link` видит скачок `seq`, увеличивает `stats.lost` и продолжает поток.
Если потерянный пакет пришёл позже (в окне 4096), он принимается, а счётчик
уменьшается. Дубликаты отбрасываются. Повторной отправки с ESP32 нет:
поэтому при длинных обрывах UDP в данных остаётся разрыв, а в CSV — пропуск
меток времени; для критичных измерений используй USB.

</details>

## Автоматический цикл опытов

### Кнопки и состояния

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Calibration: Calibrate static
    Calibration --> Idle: ok → calibration.json
    Calibration --> Idle: fail (not still / few samples / gravity)

    Idle --> ThrowArmed: Throw
    ThrowArmed --> ThrowDone: покой → толчок → полёт → удар → покой
    ThrowArmed --> Idle: fail / timeout 6 с / re-arm

    Idle --> PendulumArmed: Pendulum (m, d)
    PendulumArmed --> PendulumDone: движение → колебания → покой
    PendulumArmed --> Idle: fail / timeout 15 с / re-arm

    Idle --> Idle: Reset campaign
```

| Кнопка | Что собирает | Условие завершения | Результат |
|---|---|---|---|
| `Calibrate static` | все активные датчики | `duration_s >= 1.0` | средние/СКО по окну; если шум в пределах `limits_for_odr`, сохраняет смещения |
| `Throw` | все активные датчики | `search_flight` вернул `done` | окно полёта, `throw_XXX_*`, пересчёт формы |
| `Pendulum` | все активные датчики | `search_oscillation` вернул `done` | окно колебаний, `pendulum_XXX_*`, пересчёт масштаба |
| `Reset campaign` | — | сразу | очищает `Campaign`, смещения, отчёты; `raw.csv` не удаляет |

### Как устроен захват

1. Кнопка вызывает `Experiment._arm(kind)`: создаётся `CaptureBuffer`,
   пишется событие `capture_armed`.
2. Каждый пришедший отсчёт пишется в `raw.csv` и (если armed) в буфер.
3. Для throw/pendulum раз в 0.1 с буфер собирается в `Flight`:
   - acc и gyro каждого датчика выравниваются по объединению меток и
     интерполируются;
   - `flight_from_channels` приводит датчики к общей равномерной сетке;
   - вычитаются статические смещения (`_apply_biases`).
4. Запускается `search_flight` / `search_oscillation`.
5. При `done` сохраняются `*_capture.csv`, `*_window.csv`, `*.json`,
   обновляется `Campaign` и `summary.json`/`summary.md`.

> [!IMPORTANT]
> Для маятника `Experiment._finish_pendulum` фитирует
> `fit_oscillation(cal_window.t, cal_window.gyro[0])`, то есть гироскоп
> **первого активного датчика** (строка 0). Если ось маятника не видна этим
> датчиком или он один из разреженного набора — учитывай это.

### Пороги сегментации (по умолчанию)

| Параметр | Throw | Pendulum |
|---|---:|---:|
| окно покоя | 0.20 с | 0.25 с |
| допуск $\lvert\lvert a\rvert-g\rvert$ в покое | 0.15 g | 0.15 g |
| gyro в покое | ≤ 0.10 рад/с | ≤ 0.02 рад/с |
| движение/полёт | $\lvert a\rvert < 0.65g$ 0.04 с | $\lvert\omega\rvert > 0.05$ рад/с 0.05 с |
| подтверждение удара | $\lvert a\rvert > 1.25g$ 0.05 с | — |
| минимум окна | 0.15 с | 1.00 с |
| максимум захвата | 6 с | 15 с |
| обрезка краёв | 0.02 с / 0.02 с | 0 / 0 |
| минимум отсчётов | 5 | 10 |

Подробное состояние и fallback мягкой посадки — в [BODY.md](BODY.md).

## Сессия и отчёты

`ExperimentStore` создаёт `reports/<body_id>/<YYYYMMDD_HHMMSS>/` и пишет:

| Файл | Когда |
|---|---|
| `raw.csv` | постоянно, flush каждые 0.5 с |
| `events.jsonl` | каждое событие, flush сразу |
| `session.json` | при старте и закрытии |
| `calibration.json` | после успешной `Calibrate static` |
| `attempts/calibration_XXX_capture.csv` | после калибровки |
| `attempts/throw_XXX_{capture,window}.csv`, `.json` | после броска |
| `attempts/pendulum_XXX_{capture,window}.csv`, `.json` | после маятника |
| `summary.json`, `summary.md` | после каждого изменения кампании |

Структура полей — в [DATA.md](DATA.md).

## Тесты и ограничения host

```bash
PYTHONPATH=host:. python3 host/tests/test_host.py
```

| Тест | Проверяет |
|---|---|
| `test_protocol_mask` | `StartPayload`, маску, fallback старой прошивки |
| `test_sensor_clock` | привязку, опоздавшие пакеты, переполнение 24 бит |
| `test_link_sequence_filter` | дубликаты, пропуски, опоздавшие seq |
| `test_stream_decoding` | FIFO-кадр → СИ, маску датчиков |
| `test_experiment_workflow` | полный синтетический сценарий: калибровка → бросок → маятник → файлы → отчёт |

> [!WARNING]
> Host пока не делает: 6-позиционную калибровку acc, оценку временных
> сдвигов датчиков, повторную доставку потерянных UDP-пакетов, загрузку
> `calibration.json` из прошлой сессии, клиппинг-флаги, bootstrap/доверительные
> интервалы.
