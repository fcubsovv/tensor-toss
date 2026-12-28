# VPV: паспорт твёрдого тела по 2–3 IMU

**Одно электронное ядро · 2–3 BMI160 · свободный полёт + колебания → паспорт тела**

> [!NOTE]
> Мы восстанавливаем по измерениям не «картинку», а физический паспорт тела:
> положение ЦМ, тензор инерции (сначала форма, потом абсолютный масштаб),
> главные оси/моменты, эквивалентную геометрию и диагностику жёсткости.
> При отказе одного датчика все опыты продолжают работать на оставшихся
> (два датчика — штатный режим, если третьего нет).

```mermaid
flowchart LR
    subgraph HW["Железо"]
        S["2–3 × GY-BMI160"] -->|SPI + FIFO| ESP["ESP32"]
    end
    subgraph HOSTS["host/tensor_toss"]
        APP["CLI / GUI"] --> RAW["raw.csv + события"]
        APP --> EXP["автоцикл опытов"]
    end
    subgraph BODY["body — офлайн-ядро"]
        SEG["сегментация"] --> ID["форма I, ЦМ, p_i"]
        SEG --> SCALE["масштаб: маятник / трифиляр"]
        ID --> REPORT["summary.json / summary.md"]
        SCALE --> REPORT
    end
    ESP -->|"USB serial / WiFi UDP"| APP
    APP -->|"WiFi/USB: save start/stop/status"| ESP
    ESP -->|"кнопка GPIO0 / записи до 30 с"| FLASH["LittleFS rec_NNN.bin"]
    FLASH -->|"--flash-get / --import"| APP
    EXP --> SEG
    RAW -->|"load_host_csv"| SEG
    REPORT --> PASSPORT["паспорт тела"]
```

<details>
<summary>Почему 2–3 IMU и почему паспорт — не «ещё один график»?</summary>

- Один IMU даёт форму тензора и ЦМ относительно себя.
- Второй датчик даёт базовую линию и взаимный поворот относительно первого,
  а третий (если он есть) — резервную проверку жёсткости и невязок без
  внешней линейки.
- При отсутствии/отказе третьего датчика прошивка и host автоматически
  оставляют активные S0/S1 (или любые два), а кампания считает форму и ЦМ по
  общим датчикам; отдельного «двухдатчикового» режима включать не нужно.
- Паспорт — это числовая модель, по которой можно предсказать новое
  вращение и сравнить тела/конфигурации. Поэтому в конце появляются
  `summary.json`, `summary.md` и шаблон `templates/passport_schema.json`.

</details>

## Паспорт тела A

Собран по реальным записям: 94 г, два BMI160 (S0+S1), 25 валидных окон
свободного полёта (13 в `throw_001`, 12 в `throw_002`) и два маятника.

| Величина | Значение |
|---|---|
| ЦМ в системе A (ось S0), м | (0.009673, 0.024404, 0.056307), \|c\| = 62.13 мм |
| Положение S1, м | (0.049966, 0.023209, 0.054822), \|p1\| = 77.72 мм |
| Главные моменты формы (tr I = 1) | (0.207975, 0.340489, 0.451536) |
| Абсолютные главные моменты, кг·м² | (1.873e-4, 3.066e-4, 4.066e-4) |
| Масштаб λ, кг·м² | 9.004647e-4 |
| Относительная погрешность масштаба | 4.5% |

- Отчёт: [`reports/A/passport/report.md`](reports/A/passport/report.md)
- Машинный паспорт: [`reports/A/passport/passport.json`](reports/A/passport/passport.json)
- Исходные данные: [`measurements/A/`](measurements/A/) и
  [`measurements/reference/throw2.csv`](measurements/reference/throw2.csv)

## Документация

| Документ | Что отвечает | Начни здесь, если… |
|---|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | слои, дерево файлов, поток данных, синхронизация, тесты | хочешь увидеть проект целиком |
| [THEORY.md](docs/THEORY.md) | вся физика и математика: формулы, наблюдаемость, ошибки, ограничения | нужна теория и вывод формул |
| [FIRMWARE.md](docs/FIRMWARE.md) | ESP32: SPI/FIFO, задачи, пакеты, команды, WiFi, диагностика | собираешь/прошиваешь железо |
| [HOST.md](docs/HOST.md) | host: CLI, GUI, фильтр Махони, автоцикл опытов, отчёты | принимаешь данные и снимаешь опыты |
| [BODY.md](docs/BODY.md) | офлайн-ядро: модули, API, алгоритмы, сегментация, тесты | разбираешь CSV или меняешь физику |
| [DATA.md](docs/DATA.md) | бинарный протокол, FIFO-кадры, CSV, JSON, файлы сессии | нужен формат байтов/файлов |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | BOM, питание, тела, протоколы съёмки, журнал, чек-лист | готовишь реальную сессию |

## Быстрый старт

### Без железа — проверить всё

```bash
pip install -r host/requirements.txt
PYTHONPATH=. python3 body/tests/test_body.py
PYTHONPATH=host:. python3 host/tests/test_host.py
PYTHONPATH=. python3 body/examples/demo.py
```

### Демонстрация результатов (`dialog`-меню)

```bash
./demo.sh              # меню: T1/T2, по броску серий 1–5, два маятника, паспорт
./demo.sh --list       # список отчётов и путей JSON
./demo.sh --check      # проверить готовые JSON (без открытия окон)
./demo.sh --open s5    # сразу открыть элемент (t1 t2 s1..s5 p1 p2 passport)
python3 scripts/build_demo.py  # пересобрать reports/A/demo/
```

Готовые JSON лежат в [`reports/A/demo/`](reports/A/demo/): полные
автореплеи T1/T2, по одному характерному броску из серий 1–5, 2D-графики
двух маятников с результатами и встроенным паспортом. Пункт «Паспорт тела A»
открывает [`reports/A/passport/passport.json`](reports/A/passport/passport.json).
Для окон просмотра нужен Tkinter и графический дисплей.

### Прошивка

```bash
cd tensor-toss
pio run -e esp32dev
pio run -e esp32dev -t upload
```

### Приём и визуализация

```bash
# USB serial: живой вывод в терминал
PYTHONPATH=host python3 -m tensor_toss

# WiFi UDP: ESP32 ищется broadcast-запросом discover
PYTHONPATH=host python3 -m tensor_toss --wifi

# GUI с 3D-видом и автоциклом опытов
PYTHONPATH=host:. python3 -m tensor_toss --gui --reports-dir reports --body-id B
```

### Локальная запись во flash и импорт

```bash
# CLI по WiFi (или USB): пишет поток в flash ESP32, пока процесс запущен
# (до 30 с; Ctrl-C останавливает и сохраняет файл); данные через WiFi не идут
PYTHONPATH=host:. python3 -m tensor_toss --flash-record --wifi --host 192.168.43.123

# повторный запуск без перезагрузки ESP32 создаёт rec_002.bin и т.д.
PYTHONPATH=host:. python3 -m tensor_toss --flash-record 5 --wifi --host 192.168.43.123

# список / скачивание + импорт / удаление / импорт готового .bin
PYTHONPATH=host:. python3 -m tensor_toss --flash-list --wifi --host 192.168.43.123
PYTHONPATH=host:. python3 -m tensor_toss --flash-get rec_001.bin --raw-out rec_001.bin \
  --wifi --host 192.168.43.123
PYTHONPATH=host:. python3 -m tensor_toss --flash-remove rec_001.bin \
  --wifi --host 192.168.43.123
# уже скачанный .bin (или кнопка Import .bin в GUI)
PYTHONPATH=host:. python3 -m tensor_toss --import rec_001.bin --body-id B
```

### Офлайн-разбор CSV

```bash
PYTHONPATH=. python3 body/examples/from_csv.py capture.csv
```

### Офлайн-паспорт по окнам бросков и 3D-просмотр

```bash
PYTHONPATH=host:. python3 -m tensor_toss --analyze-windows \
  measurements/reference/throw2.csv \
  --windows-config templates/window_config.json \
  --out-dir /tmp/throw2_analysis

# авто-реплей без ручной разметки окон (опционально --passport JSON)
PYTHONPATH=host:. python3 -m tensor_toss --replay \
  measurements/reference/throw2.csv \
  --passport reports/A/passport/passport.json \
  --out-dir /tmp/throw2_replay

# открыть сохранённый replay.json / passport.json / JSON маятника
PYTHONPATH=host:. python3 -m tensor_toss --view /tmp/throw2_replay/replay.json
```

Оба режима пишут JSON с блоком `replay` и сводку `report.md`; физика
окон, траектории и скользящей формы живёт в `body/`, а host отвечает только
за CSV/паспорт, формат отчёта и запись файлов. `--view` открывает
Tkinter-плеер на общем с live-видом `Canvas3D`: плавное воспроизведение
(~60 кадров/с), окна бросков на шкале времени и в списке, вращение тела по
$\omega_B$, корпуса датчиков S0/S1, ЦМ, главные оси, эллипсоид инерции,
векторы $\omega$ и $L$, пуск/пауза,
скорость 0.1–2×, скраббер, цикл и переключатели слоёв. В автореплее по
умолчанию вместо бокса показан скользящий метрический эллипсоид инерции —
индикатриса $x^\top I(t)x=\text{const}$: по полному
$I(t)/\operatorname{tr}I$ на каждом кадре берутся главные оси, полуоси
$\propto 1/\sqrt{I_i}$; общий масштаб $k_g^2$ ($k_g=(\det(I/m))^{1/6}$)
берётся из абсолютного тензора и массы паспорта, без паспорта масштаб
условный. Бокс остаётся переключателем. В длинных записях на сцене видны траектории
только предыдущего, текущего и следующего бросков. Переключатель
«Аналитика» (`A`) включает полупрозрачную прогностическую модель броска:
по начальным $q,\omega,v$ окна и тензору $I$ из паспорта (либо форме фита)
строятся парабола ЦМ и свободное вращение по уравнениям Эйлера; старт модели
сдвинут вбок, чтобы не перекрывать экспериментальную траекторию. Если в
отчёте есть блок `passport`, справа выводятся и результаты паспорта. `--view` также
открывает `vpv.body_passport.v1` (окно паспорта) и `vpv.pendulum_demo.v1`
(2D-график маятника + результаты); ЛКМ вращает камеру, ПКМ / Shift+ЛКМ /
средняя кнопка двигает её параллельно экрану, колесо меняет масштаб (до
12×), `F` или «за телом» включает слежение камеры за телом в автореплее,
`R` или двойной клик сбрасывает вид.

`--analyze-windows` сохраняет `passport.json`, `report.md` и копию разметки
`config.json`. В ручном режиме каждое окно интегрируется от собственного
начала (начальный кадр совпадает с B).

`--replay` сам находит окна свободного полёта, оценивает скользящую форму
$I(t)/\operatorname{tr}I$ (скользящий метрический эллипсоид инерции по
полному $I(t)$ и пропорциональный бокс постоянного объёма в фиксированных
осях датчика B=S0; окно по умолчанию 0.2 с, настраивается
`--inertia-window SECONDS`),
восстанавливает траекторию ЦМ от последней опоры и сохраняет `replay.json`
и `report.md`. Плеер проигрывает всю запись, выделяя окна бросков; вне окон
тело и форма двигаются приближённо (гироскоп + интегрирование
акселерометра с привязкой к границам окон и покою) и на траектории бросков
не влияют. `--passport` подставляет калибровку acc, геометрию датчиков и
масштаб, а результаты паспорта попадают в отчёт и окно плеера; без него
используется сырой acc и геометрия, оценённая по самим окнам.

## Карта репозитория

```text
tensor-toss/              прошивка ESP32 (PlatformIO, Arduino)
  src/
    bmi160/               драйвер BMI160, регистры, конфиг
    recorder/             SPI/FIFO, очередь, задачи, пакеты
    commands/             текстовые команды info/set/start/stop/diag/test/probe/save/dump
    storage/              локальная запись потока в LittleFS и выгрузка
    wifi/                 WiFi UDP транспорт и discovery
    main.cpp              Serial/WiFi loop, setup, reboot
    protocol.h            бинарный протокол (общий с host)
    config.h              пины, частота SPI, очередь, WiFi-порт
  scripts/gen_wifi_config.py  генерация wifi_config.h из env

host/tensor_toss/         приём на ноутбуке
  device/                 protocol, bmi160 FIFO, timing, transport, link, session, offline
  model/                  math3d, noise, calibration, rest, attitude (Махони)
  experiment/             controller, store, importer, reporting, window_report, replay_report, demo_report
  io/csv.py               длинный CSV
  ui/                     Tkinter GUI, live 3D-вид, Canvas3D, плеер replay, паспорт и маятник (--view)
  config.py               host-дефолты
  live.py                 CLI

body/                     офлайн-ядро (чистая физика, без serial/GUI)
  core/                   constants, tensor, kinematics, numeric, model, flight
  identification/         inertia, geometry, fit, motion, tracking
  scaling/                oscillation, inertia, pendulum
  experiment/             segment, windows (автопоиск), replay, campaign, report
  io/csv.py               load/write CSV, общая сетка
  simulation/flight.py    синтетический свободный полёт
  tests/, examples/

docs/                     эта документация
measurements/             исходные измерения тела A и reference/throw2.csv
  A/                      throw_001.bin, throw_002.bin, два маятника, series/ (41 запись серий)
reports/                  итоговые отчёты (A/passport/, A/demo/) и сессии GUI/импорта
scripts/build_demo.py     сборка демо-JSON в reports/A/demo/
demo.sh                   dialog-меню демонстрации готовых отчётов
templates/                шаблоны журнала, паспорта и разметки окон
personal_tech/            личный технический план (PDF + TeX)
```

## Что уже работает

| Часть | Состояние | Проверка |
|---|---|---|
| Прошивка ESP32 | SPI/FIFO с защитой от порчи кадров/SENSORTIME, до 3 датчиков (2 штатно при отсутствии третьего), автоисключение отказавших, USB + WiFi UDP, команды, диагностика, локальная запись ~30 с в LittleFS с буфером 4 КБ и несколькими записями подряд | `pio run -e esp32dev` |
| Host CLI/GUI | приём, CSV, live 3D-вид, калибровки (с предупреждением о сырой норме ускорения), автоцикл `Calibrate static` / `Throw` / `Pendulum` на активных датчиках (в т.ч. двух), отбрасывание замолчавшего датчика, локальные отчёты, CLI-режим `--flash-record` по WiFi/USB (запись в LittleFS без потока данных через WiFi, Ctrl-C — стоп), несколько записей за сессию ESP32, CLI `--flash-list`/`--flash-get`/`--flash-remove`/`--import`, офлайн-паспорт по окнам и авто-реплей `--replay` с траекторией, скользящим эллипсоидом/боксом и Python 3D-плеером `--view`; `demo.sh` с готовыми реплеями, маятниками и паспортом | `host/tests/test_host.py` |
| Офлайн-ядро | форма `I`, ЦМ, `p_i`, `C_i` на 2–3 (и даже 1) датчиках, автопоиск окон, скользящая форма/бокс/эллипсоид инерции, траектория ЦМ, маятник, трифиляр, крутильный эталон, совместный масштаб, сегментация, кампания с общими датчиками, отчёт | `body/tests/test_body.py` |
| Синтетика | полный GUI-сценарий и физические тесты на синтетических полётах | оба теста + `demo.py` |

## Что пока не сделано / ограничения

> [!WARNING]
> Паспорт тела A собран по реальным логам (два датчика, S0+S1). Основная
> проверка кода — синтетика, тесты и сборка прошивки; 30-секундная
> запись/выгрузка из flash, CLI-режим `--flash-record` по WiFi и несколько
> записей подряд ещё требуют контрольного прогона на железе.

| Область | Ограничение | Где подробнее |
|---|---|---|
| Железо | третий датчик (S2) не используется: комплект работает как 2 IMU (S0+S1); локальная запись через `--flash-record`, WiFi-триггер и выгрузка на железе не проверены | [EXPERIMENTS.md](docs/EXPERIMENTS.md), [FIRMWARE.md](docs/FIRMWARE.md) |
| Связь | UDP не гарантирует доставку; повторной доставки потерянных пакетов нет | [ARCHITECTURE.md](docs/ARCHITECTURE.md), [HOST.md](docs/HOST.md) |
| Калибровка | статика убирает смещение gyro и только продольное смещение acc; нет 6-позиционной | [THEORY.md](docs/THEORY.md), [HOST.md](docs/HOST.md) |
| Модель | нет аэродинамики, временных сдвигов, bootstrap/доверительных интервалов | [THEORY.md](docs/THEORY.md), [BODY.md](docs/BODY.md) |
| Паспорт | удары, качение, сыпучие тела описаны физически, но не реализованы в ядре | [THEORY.md](docs/THEORY.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md) |

## Личный план

`personal_tech/VPV_personal_tech.pdf` (и исходник `.tex` рядом) оставлен как
отдельный документ и не входит в эту систему md-документации.
