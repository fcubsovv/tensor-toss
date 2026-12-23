# VPV: паспорт твёрдого тела по трём IMU

**Одно электронное ядро · три BMI160 · свободный полёт + колебания → паспорт тела**

> [!NOTE]
> Мы восстанавливаем по измерениям не «картинку», а физический паспорт тела:
> положение ЦМ, тензор инерции (сначала форма, потом абсолютный масштаб),
> главные оси/моменты, эквивалентную геометрию и диагностику жёсткости.

```mermaid
flowchart LR
    subgraph HW["Железо"]
        S["3 × GY-BMI160"] -->|SPI + FIFO| ESP["ESP32"]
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
    EXP --> SEG
    RAW -->|"load_host_csv"| SEG
    REPORT --> PASSPORT["паспорт тела"]
```

<details>
<summary>Почему именно три IMU и почему паспорт — не «ещё один график»?</summary>

- Один IMU даёт форму тензора и ЦМ относительно себя.
- Второй и третий дают относительные расстояния и повороты, проверку
  жёсткости и диагностику невязок без внешней линейки.
- Паспорт — это числовая модель, по которой можно предсказать новое
  вращение и сравнить тела/конфигурации. Поэтому в конце появляются
  `summary.json`, `summary.md` и шаблон `templates/passport_schema.json`.

</details>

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

### Офлайн-разбор CSV

```bash
PYTHONPATH=. python3 body/examples/from_csv.py capture.csv
```

## Карта репозитория

```text
tensor-toss/              прошивка ESP32 (PlatformIO, Arduino)
  src/
    bmi160/               драйвер BMI160, регистры, конфиг
    recorder/             SPI/FIFO, очередь, задачи, пакеты
    commands/             текстовые команды info/set/start/stop/diag/probe
    wifi/                 WiFi UDP транспорт и discovery
    main.cpp              Serial/WiFi loop, setup, reboot
    protocol.h            бинарный протокол (общий с host)
    config.h              пины, частота SPI, очередь, WiFi-порт
  scripts/gen_wifi_config.py  генерация wifi_config.h из env

host/tensor_toss/         приём на ноутбуке
  device/                 protocol, bmi160 FIFO, timing, transport, link, session
  model/                  math3d, noise, calibration, rest, attitude (Махони)
  experiment/             controller (автоцикл опытов), store (сессия)
  io/csv.py               длинный CSV
  ui/                     Tkinter GUI, 3D-вид, фоновый поток
  config.py               host-дефолты
  live.py                 CLI

body/                     офлайн-ядро (чистая физика, без serial/GUI)
  core/                   constants, tensor, kinematics, model, flight
  identification/         inertia, geometry, fit
  scaling/                oscillation, inertia, pendulum
  experiment/             segment, campaign, report
  io/csv.py               load/write CSV, общая сетка
  simulation/flight.py    синтетический свободный полёт
  tests/, examples/

docs/                     эта документация
templates/                шаблоны журнала и паспорта
personal_tech/            личный технический план (PDF + TeX)
microcontroller/, get_info.py  legacy-прототип (не текущий поток)
```

## Что уже работает

| Часть | Состояние | Проверка |
|---|---|---|
| Прошивка ESP32 | SPI/FIFO, 3 датчика, активное подмножество, USB + WiFi UDP, команды, диагностика | `pio run -e esp32dev` |
| Host CLI/GUI | приём, CSV, 3D-вид, калибровки, автоцикл `Calibrate static` / `Throw` / `Pendulum`, локальные отчёты | `host/tests/test_host.py` |
| Офлайн-ядро | форма `I`, ЦМ, `p_i`, `C_i`, маятник, трифиляр, крутильный эталон, совместный масштаб, сегментация, кампания, отчёт | `body/tests/test_body.py` |
| Синтетика | полный GUI-сценарий и физические тесты на синтетических полётах | оба теста + `demo.py` |

## Что пока не сделано / ограничения

> [!WARNING]
> Реальные логи полного трёхдатчикового комплекта через новый конвейер ещё не
> прогонялись: основная проверка сейчас — синтетика и сборка прошивки.

| Область | Ограничение | Где подробнее |
|---|---|---|
| Железо | полный набор датчиков требует проверки/ремонта; S2 ранее не отвечал | [EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Связь | UDP не гарантирует доставку; повторной доставки потерянных пакетов нет | [ARCHITECTURE.md](docs/ARCHITECTURE.md), [HOST.md](docs/HOST.md) |
| Калибровка | статика убирает смещение gyro и только продольное смещение acc; нет 6-позиционной | [THEORY.md](docs/THEORY.md), [HOST.md](docs/HOST.md) |
| Модель | нет аэродинамики, временных сдвигов, bootstrap/доверительных интервалов | [THEORY.md](docs/THEORY.md), [BODY.md](docs/BODY.md) |
| Паспорт | удары, качение, сыпучие тела описаны физически, но не реализованы в ядре | [THEORY.md](docs/THEORY.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md) |

## Личный план

`personal_tech/VPV_personal_tech.pdf` (и исходник `.tex` рядом) оставлен как
отдельный документ и не входит в эту систему md-документации.
