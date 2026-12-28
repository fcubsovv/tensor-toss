# Host: приём, визуализация и автоматизация (`host/tensor_toss/`)

> [!NOTE]
> Host — это ноутбук: он принимает бинарный поток, переводит его в СИ,
> синхронизирует датчики, показывает 3D-ориентацию, управляет опытами и
> сохраняет сессию. Физика паспорта живёт в `body/`, а не здесь.

## Дерево и зависимости

```text
host/tensor_toss/
├── config.py             дефолты отчётов/статики/поиска/таймаута датчика/flash
├── live.py               CLI: живой вывод, --csv, --gui
├── __main__.py           python -m tensor_toss
├── device/
│   ├── protocol.py       пакеты, CRC, START/STOP, маска датчиков
│   ├── bmi160.py         FIFO-кадры → СИ
│   ├── timing.py         SensorClock: SENSORTIME → общее время
│   ├── transport.py      Serial / UDP, discovery, recover
│   ├── link.py           команды (в т.ч. save/remove), Stream, seq, download
│   ├── offline.py        разбор локального .bin тем же Stream
│   └── session.py        контекст записи для CLI и GUI
├── model/
│   ├── math3d.py         Vec3, Quat
│   ├── noise.py          шумовая модель, KP/KI, пороги
│   ├── calibration.py    static_bias, Calibration, ZARU
│   ├── rest.py           окно покоя 0.5 с
│   └── attitude.py       фильтр Махони, линейное ускорение
├── experiment/
│   ├── controller.py     Experiment: автоцикл опытов
│   ├── store.py          ExperimentStore: reports/<body>/<session>
│   ├── importer.py       импорт .bin → новая сессия reports/<body>/<session>
│   ├── window_report.py  офлайн-паспорт по размеченным окнам + 3D HTML
│   └── replay_report.py  авто-реплей CSV/.bin: окна, траектория, скользящий бокс + 3D HTML
├── io/csv.py             длинный CSV
└── ui/
    ├── gui.py            Tkinter-окно
    ├── stream.py         фоновый поток приёма
    ├── viewer3d.py       3D-отрисовка live-потока
    ├── throw_viewer.py   вставка данных в шаблон офлайн-просмотра
    ├── throw_viewer.html самодостаточный 3D-просмотр окон (Canvas)
    └── frame_average.py  среднее за кадр
```

```mermaid
flowchart LR
    CLI["live.py"] --> SESS["device/session.py"]
    SESS --> LINK["device/link.py"] --> TRANS["transport.py"]
    LINK --> STREAM["Stream<br/>FifoParser + SensorClock"]
    OFFLINE["device/offline.py"] --> STREAM
    CLI --> IMP["experiment/importer.py"] --> OFFLINE
    IMP --> EXP
    SESS --> BATCH["batches"]
    BATCH --> CLI
    BATCH --> WORK["ui/stream.py"]
    WORK --> GUI["ui/gui.py"]
    CLI -->|"--flash-record / --flash-get / --flash-remove"| LINK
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
| `--flash-record [SECONDS]` | `30` при флаге | писать поток на flash ESP32, пока запущен CLI; Ctrl-C шлёт `save stop`; опционально авто-стоп через `1..30` с |
| `--reports-dir DIR` | `reports` | корень отчётов GUI |
| `--body-id ID` | `body` | идентификатор тела в пути отчётов |
| `--flash-list` | — | показать `free=` и файлы локальной записи ESP32, выйти |
| `--flash-get NAME` | — | скачать файл `NAME` из flash, импортировать в новую сессию, выйти |
| `--flash-remove NAME` | — | удалить файл `NAME` из flash ESP32, выйти |
| `--raw-out PATH` | — | вместе с `--flash-get` сохранить сырой `.bin` в `PATH` |
| `--import PATH` | — | импортировать уже скачанный `.bin` в новую сессию, выйти |
| `--analyze-windows CSV` | — | офлайн-фит размеченных окон из CSV и отчёт `passport.json`/`report.md`/`viewer.html`, выйти |
| `--windows-config JSON` | — | конфиг окон и окон покоя для `--analyze-windows` |
| `--out-dir DIR` | — | каталог артефактов для `--analyze-windows` или `--replay` |
| `--replay CSV\|BIN` | — | авто-найти окна полёта в CSV или `.bin`, построить траекторию/бокс и `replay.json`/`report.md`/`viewer.html`, выйти |
| `--passport JSON` | — | необязательный паспорт тела для `--replay`: калибровка acc, геометрия датчиков, имя и масштаб бокса |
| `--inertia-window SECONDS` | `0.2` | окно скользящей аппроксимации отношений моментов инерции для `--replay` (положительное число секунд) |
| `--inertia-method {sliding,smooth}` | `sliding` | метод оценки $I(t)$ в окнах `--replay`: скользящий по умолчанию или опциональный гладкий совместный сплайн |
| `--smooth-knot-s SECONDS` | `0.10` | шаг узлов B-сплайна для `--inertia-method smooth` (положительное число секунд) |
| `--smooth-prior-weight W` | `0.02` | приор амплитуды отклонения от опорного тензора для `--inertia-method smooth` (конечное число $\ge 0$) |

Если переданы `--odr`, `--acc-range` и т.п., host перед стартом потока
отправляет `set …`; иначе используются настройки прошивки.
`--flash-record`, `--flash-list`, `--flash-get`, `--flash-remove`, `--import`,
`--analyze-windows`, `--replay` — взаимоисключающие команды: они не сочетаются
с `--gui`, `--csv` и друг с другом (исключение — `--raw-out` только с
`--flash-get`); для `--analyze-windows` обязательны `--windows-config` и
`--out-dir`, для `--replay` обязателен `--out-dir`, а `--passport`,
`--inertia-window`, `--inertia-method`, `--smooth-knot-s` и
`--smooth-prior-weight` допустимы только с `--replay`
(`--smooth-knot-s` должен быть положительным и конечным,
`--smooth-prior-weight` — конечным и неотрицательным).
`--flash-record` принимает опциональный аргумент `SECONDS` (`1..30`), без
аргумента действует максимум `30` с.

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

# Локальная запись во flash по WiFi: пока CLI запущен, поток идёт в LittleFS;
# Ctrl-C останавливает и сохраняет файл (по умолчанию максимум 30 с)
PYTHONPATH=host:. python3 -m tensor_toss --flash-record --wifi --host 192.168.43.123
PYTHONPATH=host:. python3 -m tensor_toss --flash-record 5 --wifi --host 192.168.43.123
# То же по USB (без --wifi); повторный запуск даёт rec_002.bin без перезагрузки ESP32

# Локальная запись из flash ESP32: список → скачать и импортировать / удалить
PYTHONPATH=host:. python3 -m tensor_toss --flash-list --wifi --host 192.168.43.123
PYTHONPATH=host:. python3 -m tensor_toss --flash-get rec_001.bin --raw-out rec_001.bin \
  --wifi --host 192.168.43.123
PYTHONPATH=host:. python3 -m tensor_toss --flash-remove rec_001.bin \
  --wifi --host 192.168.43.123
# Уже скачанный .bin (или файл, снятый другим способом)
PYTHONPATH=host:. python3 -m tensor_toss --import rec_001.bin --body-id B

# Офлайн-разбор размеченных окон CSV: паспорт + 3D-просмотр
PYTHONPATH=host:. python3 -m tensor_toss --analyze-windows \
  measurements/reference/throw2.csv \
  --windows-config templates/window_config.json \
  --out-dir /tmp/throw2_analysis
# затем открыть /tmp/throw2_analysis/viewer.html в браузере

# Авто-реплей без разметки: окна, траектория ЦМ, скользящий бокс
PYTHONPATH=host:. python3 -m tensor_toss --replay \
  measurements/reference/throw2.csv \
  --passport reports/A/passport/passport.json \
  --out-dir /tmp/throw2_replay
```

Импортированная запись может содержать 2 датчика (в т.ч. с разреженными id):
`raw.csv`, `summary.json` и `load_host_csv` используют реальные `sensor_ids`
из `START`/`DATA`; отдельная настройка не нужна.

Терминал печатает последние `acc`/`gyro` по активным датчикам, измеренную
частоту, `lost` и `crc`. При простое печатает `# no data; reconnecting...`,
после восстановления — `# stream resumed`. `Ctrl-C` корректно шлёт `stop` и
печатает сводку `packets/dropped/duration/seq_lost/crc`.

### Локальные записи ESP32: выгрузка и импорт

```mermaid
sequenceDiagram
    participant CLI as host CLI / GUI Import
    participant L as Link
    participant E as ESP32 LocalStore
    participant O as offline.py
    participant S as Experiment/Store

    CLI->>L: files
    L->>E: files
    E-->>L: OK free=… files=rec_001.bin:…
    CLI->>L: download(rec_001.bin)
    loop offset = 0, 960, …
        L->>E: dump rec_001.bin offset length
        E-->>L: FILE_DUMP(seq=offset, u32 offset + data) + CRC
    end
    L-->>CLI: .bin (проверка offset/размера, ретраи)
    CLI->>O: iter_recording(.bin)
    O-->>S: START/DATA/STOP → Stream/FifoParser/SensorClock
    S-->>CLI: reports/<body>/<session>/raw.csv, source.bin, summary
```

- `--flash-record [SECONDS]` открывает link (по WiFi с `--wifi`/`--host`,
  либо USB), шлёт `stop`, затем `save start N` (`N` по умолчанию и максимум
  `30` с). Пока CLI запущен, он раз в 0.25 с опрашивает `save status` и
  печатает прогресс; ESP32 пишет поток `START/DATA/STOP` в LittleFS, а по
  WiFi идут только короткие команды/ответы — сами данные потоком не
  передаются и не теряются при просадках WiFi. `Ctrl-C` отправляет
  `save stop`, дожидается `OK saved` и печатает имя файла; без `Ctrl-C`
  запись остановится сама через `SECONDS` (авто-стоп виден по
  `saving=0`, `failed=1` — ошибка записи). Повторный запуск команды без
  перезагрузки ESP32 создаёт следующий `rec_NNN.bin`.
- `--flash-list` печатает `# free=N bytes` и строки `name<TAB>size`.
- `--flash-get NAME` сначала шлёт `stop` (останавливает возможную живую
  запись/поток на ESP32), запрашивает `files`, затем чанками по 960 байт
  скачивает `NAME` во временный файл. Каждый чанк — отдельный `FILE_DUMP`;
  при таймауте команда повторяется (0.25 с, общий таймаут 8 с), проверяются
  `offset`, `seq`, длина и CRC. После выгрузки файл импортируется как
  сессия с `source.kind="flash"`, `source.name=NAME`; `--raw-out PATH` ещё и
  копирует исходный `.bin` в указанное место. При ошибке временный файл
  удаляется, код возврата 1.
- `--flash-remove NAME` шлёт `stop` и `remove NAME` по текущему link
  (USB или WiFi), освобождая место в LittleFS.
- `--import PATH` делает то же самое для уже лежащего `.bin`
  (`source.kind="file"`). Импорт использует тот же `Stream` (`FifoParser` +
  `SensorClock`) и `SequenceFilter`, что и live-поток, затем `Experiment.feed`
  пишет `raw.csv`, `summary.json`, `summary.md` и копирует исходник в
  `source.bin`. Опыты (`Throw`/`Pendulum`) при импорте не запускаются
  автоматически: это офлайн-подготовка сессии, а не управление опытом.
- В GUI кнопка `Import .bin` делает то же для выбранного файла и показывает
  путь новой сессии в строке статуса; отдельных кнопок локальной записи во
  flash в GUI нет — для этого используется CLI-режим `--flash-record`.
- Для CLI-операций с ESP32 нужен свободный порт/канал: закрой GUI или
  используй другой канал (`--wifi`); одновременные CLI и GUI на одном ESP32
  будут перехватывать UDP-peer друг у друга.
- Файл `source.bin`, `session.json.source`, события `recording_imported`/
  `recording_decoded` и поля `raw_acc_norm_m_s2`/`warnings` — в
  [DATA.md](DATA.md).

### Офлайн-отчёт по окнам бросков и 3D-просмотр

`--analyze-windows` берёт длинный CSV (`--csv`, `raw.csv` или
`measurements/reference/throw2.csv`) и JSON-конфиг с вручную размеченными
окнами:

```json
{
  "title": "throw2 · окна свободного полёта",
  "rest_windows_s": [[2.04, 2.32], [5.48, 5.81]],
  "windows": [
    {"label": "Бросок 2", "start_s": 2.69, "end_s": 3.09, "include": true},
    {"label": "Бросок 4", "start_s": 6.38, "end_s": 6.94, "include": false,
     "note": "низкая угловая скорость — исключено из фита"}
  ]
}
```

- `rest_windows_s` — окна покоя для медианной оценки `gyro_bias` (если пусто,
  смещение gyro равно нулю); `acc_bias` принимается нулевым.
- В фит `fit_flights` попадают только окна с `include: true`; остальные
  остаются в отчёте и просмотрщике со своей невязкой формы относительно
  общего $I/\operatorname{tr}I$ и примечанием.
- `window_report.py` вызывает физику `body` (`load_host_csv`, `fit_flights`,
  `shape_system`, `orientations`), не дублируя её в host. Для каждого окна
  считается невязка системы $R(t)I\omega=L_0$ и сохраняются кадры
  кватернионов (w,x,y,z) и $\omega_B$ (до `MAX_REPLAY_FRAMES=600`).
- Артефакты в `--out-dir`: `passport.json` (`vpv.window_analysis.v1`: источник
  и SHA-256, калибровка, окна, тензор, главные оси/моменты, ЦМ, `p_i`, `C_i`,
  диагностика, ограничения), `report.md` (таблицы и формулы),
  `config.json` (копия использованной разметки) и `viewer.html` —
  самодостаточный файл без сети и CDN. Пример конфига —
  `templates/window_config.json`.

Что умеет `viewer.html`:

| Элемент | Что показывает |
|---|---|
| шкала времени и список окон | все окна бросков (зелёные — в фите, красные — исключены), клик переключает окно |
| 3D-сцена | корпуса S0/S1 с измеренными $p_i$ и $C_i$, ЦМ, главные оси $I_1,I_2,I_3$, эллипсоид инерции $x^T I x=1$ (условный масштаб), мировые оси и сетка |
| векторы | $\omega$ (оранжевый) и $L=R\,I\omega$ (голубой); в свободном полёте $L$ почти неподвижен в инерциальной системе |
| воспроизведение | пуск/пауза, скорость 0.1–2×, скраббер, цикл; ЛКМ вращает камеру, ПКМ / Shift+ЛКМ / средняя кнопка двигает её параллельно экрану, колесо — масштаб, `R`/двойной клик — сброс |
| переключатели | эллипсоид, главные оси, корпуса, оси датчиков, векторы, сетка мира, подписи |

> [!NOTE]
> Ориентация в каждом окне интегрируется от его начала (начальный кадр
> совпадает с B), поэтому yaw не привязан к внешней системе. Абсолютный
> масштаб $I$ в кг·м² свободный полёт не даёт — это по-прежнему задача
> маятника/трифиляра/крутильного эталона.

### Авто-реплей: `--replay`

`--replay CSV|BIN --out-dir DIR [--passport JSON] [--inertia-window SECONDS]
[--inertia-method {sliding,smooth}] [--smooth-knot-s SECONDS]
[--smooth-prior-weight W]`
не требует размеченных окон: принимает длинный CSV host или запись `.bin`
(декодируется тем же `iter_recording` + `CaptureBuffer`; legacy
`modeling/experiments/transform_to_csv.py` не используется). В `.bin`
`CaptureBuffer.flight()` выравнивает acc/gyro каждого датчика по объединению
меток, а `flight_from_channels` интерполирует все датчики на общую сетку в
пересечении их диапазонов; ранний обрыв одного датчика обрезает запись,
live-логика `sensor_lost` здесь не применяется. Физика автопоиска и
трекинга остаётся в `body/`, а
`replay_report.py` только оркестрирует пайплайн и сохраняет `replay.json`
(`vpv.replay.v1`, аддитивно: `source.name/kind`, `box_scale_source`,
`inertia`/`inertia_valid` в кадрах окон), `report.md` и `viewer.html`.
Визуализация payload в Matplotlib (`see.py`, `throw_replay.py`) и контракт
полей описаны в [REPLAY.md](REPLAY.md), физика — в
[THROW_PHYSICS.md](THROW_PHYSICS.md).

- `detect_flights` (`body/experiment/windows.py`) находит опоры/покои по
  gyro и норме acc, сканирует качество формы, грубо оценивает $\rho_0$ по
  одному датчику, выделяет участки с малым внешним ускорением и уточняет
  окна общим фитом; несовместимые по форме окна остаются в отчёте как
  исключённые.
- `prepare_motion` и `trajectory_window` (`body/identification/motion.py`)
  считают $a_{ext}$ в осях B, привязывают ориентацию к гравитации по
  последнему покою/квазипокою перед окном и интегрируют положение ЦМ от
  нулевой скорости; при отсутствии опоры траектория помечается как условная.
- `track_flight_inertia` (`body/identification/tracking.py`) оценивает
  скользящую форму $I(t)/\operatorname{tr}I$ с регуляризацией к общему
  тензору и строит пропорциональный бокс единичного объёма
  (`box_sides_from_axis_moments`): бокс ориентирован по фиксированным осям
  B (датчика S0) и вращается вместе с датчиками, стороны берутся из
  диагональных компонент $I_{xx},I_{yy},I_{zz}$ в B (внедиагональные
  компоненты в бокс не входят). Сырой симметричный тензор по кадрам лежит
  в `InertiaTrack.inertia` и попадает в payload как `frames[].inertia` с
  маской `inertia_valid` (невалидные кадры заполнены ближайшим валидным).
  Ширина окна по умолчанию 0.2 с, задаётся `--inertia-window SECONDS` и
  записывается в `processing.inertia_tracking.window_s`.
- `--inertia-method smooth` (по умолчанию остаётся `sliding`) включает
  опциональную гладкую совместную оценку $I(t)$ по всему окну
  (`track_flight_inertia_smooth`): опорный тензор — базовая форма, ищутся
  кубические B-сплайны trace-free отклонений от неё с шагом
  `--smooth-knot-s` (по умолчанию 0.1 с), а `--smooth-prior-weight`
  (по умолчанию 0.02) задаёт приор амплитуды отклонения от опоры.
  Записываются `processing.inertia_tracking.method="smooth"` /
  `knot_spacing_s` / `deviation_weight`, `replay.smooth_prior_weight`, а
  также `windows[].shape_change` с диагностикой изменения формы (включая
  `deviation_weight` и `n_invalid`); фоновая дорожка вне окон остаётся
  скользящей.
- `--passport JSON` (схема `vpv.body_passport.v1`) применяет покомпонентную
  калибровку acc (`scale_s`, `bias_sensor_m_s2`) и подставляет геометрию
  $p_i,C_i$ (несовпадение числа датчиков с записью — ошибка `ValueError`);
  без паспорта используются сырой acc и геометрия из самих окон.
  `box_scale_source="passport"` ставится только если в паспорте реально
  применены валидные `equivalent_box_m.a,b,c`; иначе источник `default` и
  масштаб `0.12` м.
- Кадры окон в payload теперь несут `inertia` (симметричный $I/\operatorname{tr}I$ в B)
  и `inertia_valid`; `viewer.html` остался без изменений и эти поля не
  использует. Для просмотра тензора и точного окна в Matplotlib есть
  `python3 see.py ...` (см. [REPLAY.md](REPLAY.md)).
- Автоматический `viewer.html` проигрывает всю шкалу записи: окна бросков
  выделены на таймлайне и в списке; камера вращается ЛКМ, двигается
  ПКМ / Shift+ЛКМ / средней кнопкой и масштабируется колесом (`R` или
  двойной клик сбрасывает вид). Внутри окон рисуются точные траектория
  ЦМ, бокс в осях B с меняющимися сторонами (вращается вместе с корпусами
  датчиков, а не по собственным векторам $I$), корпуса S0/S1, вектор
  $\omega$, сетка мира, опора окна и невязка формы; окна вне фита видны и
  помечены. Вне
  окон броска тело и бокс дорисовываются приближённо: ориентация по
  гироскопу, движение ЦМ — интегрирование акселерометра с привязкой к
  границам окон и удержанием на найденных участках покоя; на траектории
  бросков в окнах это не влияет.

## GUI

```bash
PYTHONPATH=host:. python3 -m tensor_toss --gui --reports-dir reports --body-id B
```

### Элементы окна

| Элемент | Что делает |
|---|---|
| `Sensor: S0/S1/S2` | выбрать датчик для 3D-вида; отсутствующие в маске или потерянные (`sensor_lost`) отключены |
| `Calibrate (gravity down)` | калибровка выбранного датчика для визуализации: наклон по гравитации |
| `Calibrate body (flat)` | запомнить текущую позу как «тело плашмя на столе» |
| `Mass, kg` | масса тела для маятника/паспорта |
| `Pendulum arm d, m` | расстояние от оси маятника до ЦМ |
| `Calibrate static` | статическая калибровка **для опытов**: ~1 с покоя |
| `Throw` | вооружить захват броска |
| `Pendulum` | вооружить захват колебаний маятника |
| `Reset campaign` | очистить накопленные броски/маятники/калибровку (файлы остаются) |
| `Import .bin` | выбрать скачанный `.bin` и импортировать его в новую сессию (тот же конвейер, что `--import`) |
| Правая панель | `acc/gyro`, `rest`, система `sensor/body (flat)`, линейное ускорение за кадр, углы, кватернион |
| 3D-вид | плата, оси, гравитация `g`, стрелка `a`; мышь вращает камеру |

> [!NOTE]
> Локальная запись во flash запускается не из GUI, а CLI-режимом
> `--flash-record` (по USB или WiFi): см. раздел «Локальные записи ESP32»
> ниже. GUI и CLI нельзя использовать одновременно на одном ESP32.

> [!WARNING]
> Это две разные калибровки:
> - **Calibrate (gravity down) / Calibrate body (flat)** — только для
>   выбранного датчика и 3D-визуализации;
> - **Calibrate static** — для автоцикла опытов: считает смещения всех
>   активных датчиков (если один не прислал данных за окно, он исключается с
>   событием `sensor_lost`, остальные калибруются) и сохраняет их в
>   `calibration.json`, после чего они вычитаются из бросков и маятника.
>   Дополнительно для каждого датчика пишется сырой `raw_acc_norm_m_s2`
>   (норма среднего `acc` в покое); если она отличается от $g$ больше чем на
>   `RAW_GRAVITY_WARN_M_S2 = 0.20` м/с², в `warnings` и строке статуса
>   появляется предупреждение. Это не исправляет масштаб/поперечное смещение —
>   одной позы для этого мало.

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
- CLI-режим `--flash-record` использует тот же `Link` (`save_start`,
  `save_status`, `save_stop`), но не запускает `Stream`/live-поток: пакеты
  пишет сам ESP32 в LittleFS.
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
| окно | последние `FIT_WINDOW = 64` хороших пар `(unwrapped, anchor_us)` |
| онлайн-наклон | МНК по окну; наклон ограничен 0.5–2 от номинала 39.0625 мкс/тик; выбросы в окно не попадают |
| привязка | последняя выборка пакета = `tStartUs`; предыдущие отстоят на `ticks_per_sample * slope` |
| выброс вперёд | `abs(anchor - predicted) > MAX_RESIDUAL_US = 5 мс` → `outliers++`, время по `anchor_us`, модель не меняется |
| назад/повтор | SENSORTIME меньше/равен последнему: если `anchor_us` совпадает с моделью (реально опоздавший пакет) — вернуть его старую метку; иначе выброс/сброс → `outliers++`, время по `anchor_us` |
| ресинхронизация | после `RESYNC_CONSECUTIVE = 3` согласованных выбросов подряд (новый наклон совпадает со старым) окно и модель пересобираются на новой шкале |
| fallback | если `sensorTime=0` — шаг по номинальному ODR |

> [!NOTE]
> В реальных логах S1/S2 каждый 17-й пакет давал `SENSORTIME` на ~256 тиков
> меньше (≈−10 мс). Новый `SensorClock` распознаёт такой backward-выброс по
> расхождению с `anchor_us` и ставит метку по `esp_timer`, не ломая
> монотонность и наклон. Прошивка дополнительно защищает чтение SENSORTIME
> и FIFO (см. [FIRMWARE.md](FIRMWARE.md)).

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
| `Calibrate static` | все живые активные датчики | `duration_s >= 1.0` | средние/СКО по окну; если шум в пределах `limits_for_odr`, сохраняет смещения |
| `Throw` | все живые активные датчики (минимум 1) | `search_flight` вернул `done` | окно полёта, `throw_XXX_*`, пересчёт формы |
| `Pendulum` | все живые активные датчики (минимум 1) | `search_oscillation` вернул `done` | окно колебаний, `pendulum_XXX_*`, пересчёт масштаба |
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
> `fit_oscillation(cal_window.t, cal_window.gyro[0])` — гироскоп первого
> живого активного датчика в окне, — но сохраняет его `sensor_id` в
> `PendulumRecord`. При пересчёте масштаба `Campaign.fit_absolute` переводит
> ось из осей этого датчика в `B` через $C_i$ из формы, поэтому маятник можно
> снять вторым датчиком (например, если первый отказал) без ручной поправки.
> Если датчика нет в общем наборе формы, появится понятная ошибка вместо
> молчаливо неверного масштаба.

### Работа с двумя датчиками и отказом датчика

```mermaid
flowchart LR
    ST["START: sensorMask"] --> LIVE["Experiment.sensor_ids"]
    LIVE --> NW{"нет данных > sensor_lost_s?"}
    NW -->|нет| CAP["CaptureBuffer.flight(активные id)"]
    NW -->|да| DROP["_mark_sensors_lost:<br/>sensor_lost, sensor_ids -= sid"]
    DROP --> CAP
    CAP --> SEG["Calibrate / Throw / Pendulum"]
    SEG --> CAMP["Campaign: пересечение<br/>sensor_ids всех бросков"]
    CAMP --> REP["summary.json / .md"]
```

- Прошивка уже исключает датчик, не ответивший при старте, из `sensorMask`
  (например, при `S2` без ответа `sensor_count=2`, `sensor_mask=0x03`).
  Host получает `sensor_ids=(0,1)` и работает с ними без настройки.
- Если датчик был объявлен активным, но замолчал, `Experiment.feed` ведёт
  `_last_seen_us` и через `DEFAULT_SENSOR_LOST_S = 1.0` с (поле
  `ExperimentConfig.sensor_lost_s`) исключает его, пишет событие
  `sensor_lost` (`sensors`, `remaining`, `reason`, `stream_time_us`) и
  обновляет `summary.json`. Длинная общая пауза потока (например, разрыв
  записи) не считается отказом одного датчика: шкала liveness сдвигается.
- `CaptureBuffer.flight(required_ids=...)` берёт **только** активные id;
  сырые данные потерянного датчика до отказа остаются в `raw.csv`.
  Калибровка и последующие броски/маятники идут по оставшимся; форма
  считается по пересечению наборов датчиков всех бросков (см.
  [BODY.md](BODY.md)). В GUI радио-кнопки потерянных датчиков гаснут.
- При двух исправных датчиках (штатный сценарий, если третий отсутствует)
  форма, ЦМ, относительное положение/поворот второй платы и абсолютный
  масштаб восстанавливаются полностью; третий датчик давал бы только
  избыточность/контроль невязок. Подробнее — [THEORY.md](THEORY.md) и
  [BODY.md](BODY.md).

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
| `source.bin`, `session.json.source` | при импорте локальной записи (`--import`, `--flash-get`, GUI `Import .bin`) |
| события `recording_imported`/`recording_decoded` | при импорте: параметры источника, число samples/packets, длительность, потери/CRC |

Структура полей — в [DATA.md](DATA.md).

## Тесты и ограничения host

```bash
PYTHONPATH=host:. python3 host/tests/test_host.py
```

| Тест | Проверяет |
|---|---|
| `test_protocol_mask` | `StartPayload`, маску, fallback старой прошивки |
| `test_sensor_clock` | привязку, опоздавшие пакеты, переполнение 24 бит |
| `test_sensor_clock_outliers`, `test_sensor_clock_real_torn_pattern`, `test_sensor_clock_backward_reset` | выбросы SENSORTIME, паттерн «каждый 17-й пакет −256 тиков», сброс счётчика и ресинхронизация |
| `test_attitude_time_guard` | защита Махони/оценщика от скачков и разрывов `dt` (нет «раскрутки») |
| `test_link_sequence_filter` | дубликаты, пропуски, опоздавшие seq |
| `test_link_command_diagnostics` | склейка длинных текстовых ответов устройства (диагностика) |
| `test_stream_decoding` | FIFO-кадр → СИ, маску датчиков |
| `test_experiment_workflow` | полный синтетический сценарий на 2 датчиках: калибровка → бросок → маятник → файлы → отчёт |
| `test_two_sensors_with_missing_third` | прошивка объявила 3 датчика, третий молчит: `sensor_lost`, калибровка и бросок на оставшихся 2 |
| `test_calibration_warning` | предупреждение при сырой норме ускорения, далёкой от $g$ |
| `test_recording_import` | `iter_recording`/`import_recording`: `raw.csv`, `source.bin`, `session.json.source`, события |
| `test_flash_download` | `files`, повтор потерянного `FILE_DUMP`, сборка чанков, ошибка отсутствующего файла |
| `test_flash_link_commands` | `Link`: `save start/status/stop`, `failed`, `dropped/enqueued`, `remove` |
| `test_flash_record_cli` | `--flash-record`: запись до авто-стопа, повторный запуск → `rec_002.bin`, Ctrl-C → `save stop`, `--flash-remove`, валидация флагов |
| `test_window_report_export` | синтетические 2 окна → `passport.json`/`report.md`/`viewer.html`, `include=false`, валидация конфига и CLI |
| `test_replay_report_export` | авто-реплей двух синтетических бросков → окна/траектория/скользящий бокс, полная временная дорожка с приближёнными промежутками, `replay.json`/`report.md`/`viewer.html`, паспорт с калибровкой и геометрией, CLI `--replay`/`--inertia-window`, `inertia`/`inertia_valid` в кадрах |
| `test_replay_report_bin_source` | авто-реплей из `.bin` → `source.kind="bin"`, `box_scale_source`, `inertia`/`inertia_valid`, ошибка на неизвестное расширение |
| `test_replay_report_passport_without_box_and_visualization` | паспорт без `equivalent_box_m` → `box_scale_source="default"` и 0.12 м; payload проходит `modeling.visualization.throw_replay.build_replay_scene`; пустой/битый `.bin` → `ValueError` |
| `test_replay_report_smooth_inertia` | `inertia_method="smooth"`/`smooth_knot_s`/`smooth_prior_weight` в `build_replay_report` и `write_replay_report`, `processing.inertia_tracking`, `windows[].shape_change`, `inertia`/`inertia_valid`, CLI-флаги и ошибки неверного метода/шага/приора; метод по умолчанию остаётся `sliding` |

> [!WARNING]
> Host пока не делает: 6-позиционную калибровку acc, оценку временных
> сдвигов датчиков, повторную доставку потерянных UDP-пакетов, загрузку
> `calibration.json` из прошлой сессии, клиппинг-флаги, bootstrap/доверительные
> интервалы. Управление локальной записью во flash — только CLI-режим
> `--flash-record [SECONDS]` (по WiFi/USB, стоп по Ctrl-C или авто-стоп до
> 30 с); GUI-кнопок записи во flash нет. Импорт не запускает сегментацию
> опытов автоматически — для этого есть `body`/GUI-сценарий.
