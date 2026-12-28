# 3D-реплей бросков: пайплайн, payload и визуализация

> [!NOTE]
> Документ описывает **реализацию** нового пути реплея: загрузка `.bin`/`.csv`,
> оркестрация в `host/`, контракт `vpv.replay.v1`, модуль
> `modeling/visualization/throw_replay.py` и CLI `see.py`.
> Физические определения (окна, опоры, $v_0$, $I(t)$, бокс) — в
> [THROW_PHYSICS.md](THROW_PHYSICS.md). Старый HTML-просмотрщик остался без
> изменений и описан в [HOST.md](HOST.md).

## 1. Границы и архитектура

Правило разделения:

| Слой | Где | Отвечает за |
|---|---|---|
| Физика | `body/` | автопоиск окон (`experiment/windows.py`), кинематика/траектория (`identification/motion.py`), скользящая форма (`identification/tracking.py`), опциональная гладкая форма (`identification/tracking_smooth.py`), форма/геометрия (`identification/fit.py`, `geometry.py`, `inertia.py`) |
| Оркестрация и данные | `host/tensor_toss/experiment/replay_report.py`, `device/offline.py`, `experiment/controller.py` | декодирование `.bin`/CSV, паспорт, вызовы `body`, `replay.json`/`report.md`/`viewer.html`, `report`+`payload` |
| Моделирование/визуализация | `modeling/visualization/throw_replay.py` | только чтение payload, валидация сцены и отрисовка Matplotlib; без импортов host/body и без физики |

Новый путь `see.py` **не использует** legacy-модули `modeling/estimation/`,
`modeling/simulation/` и `modeling/visualization/playback_mpl.py`. Они
остаются в репозитории для исследований и совместимости старых рецептов из
`modeling/README.md`.

```mermaid
flowchart TD
    SRC[".bin или .csv"] --> LOAD["_load_source_flight<br/>host replay_report.py"]
    BIN["device/offline.py<br/>iter_recording → CaptureBuffer"] --> LOAD
    CSV["load_host_csv<br/>host CSV"] --> LOAD
    PAS["passport JSON (опц.)"] --> CAL["_apply_passport<br/>acc calibration + C_i"]
    LOAD --> CAL
    CAL --> DET["body.detect_flights<br/>окна + общий fit + gyro bias"]
    DET --> BODY["_profile_body<br/>форма из fit, геометрия из fit/паспорта"]
    BODY --> MOT["body.prepare_motion<br/>omega, a_ext, orientation"]
    MOT --> LOOP["по каждому окну:<br/>track_flight_inertia + trajectory_window"]
    LOOP --> FR["_replay_frames<br/>q, box_q, position, inertia, inertia_valid"]
    FR --> PAY["payload vpv.replay.v1<br/>report + replay"]
    PAY --> HTML["ui/throw_viewer.render_html<br/>viewer.html (без изменений)"]
    PAY --> NEW["modeling/visualization/throw_replay.py<br/>build_replay_scene → Matplotlib"]
    NEW --> SEE["see.py<br/>show / --still / --out"]
```

## 2. Загрузка данных и паспорт

`_load_source_flight(path)` выбирает ветку по расширению:

| Источник | Что происходит | `source.kind` |
|---|---|---|
| `.bin` | `iter_recording(path)` из `host/tensor_toss/device/offline.py` (тот же `FifoParser` + `SensorClock` + `SequenceFilter`, что у live/import) отдаёт события `batch`; каждый отсчёт добавляется в `CaptureBuffer.add(sid, t_us, acc, gyro)`. `capture.flight()` сначала выравнивает acc/gyro каждого датчика по объединению их меток, затем `flight_from_channels` интерполирует все датчики на общую равномерную сетку в **пересечении** их временных диапазонов. Если один датчик перестал писать раньше, запись обрывается по его последней метке (live-логика `sensor_lost` здесь не применяется). Legacy `modeling/experiments/transform_to_csv.py` не используется. | `bin` |
| `.csv` | `body.io.csv.load_host_csv(str(path))` — длинный формат `t_us,sensor,ax_m_s2,...,gz_rad_s`; сортировка по времени внутри датчика, удаление дубликатов меток, линейная интерполяция на общий равномерный шаг в пересечении диапазонов датчиков. | `csv` |
| иное | `ValueError` с указанием `.csv`/`.bin`. | — |

SHA-256 считается по сырым байтам исходного файла. `source.csv` и
`source.name` оба содержат имя файла (поле `csv` сохранено для
совместимости старых payload/HTML), `source.sensor_ids` — реальные id
датчиков.

**Про «плохие» метки времени.** В новом host-пути CSV читается через
`load_host_csv`, который молча сортирует строки датчика по времени и
отбрасывает нечисловые строки; отдельного предупреждения в `replay_report`
нет. Legacy-путь `modeling/ingest/` (не вызывается из `see.py`) для
non-monotonic/FIFO-burst меток добавляет предупреждающие пометки в
`metadata`/`notes` (`_is_fifo_burst_timestamps`, сортировка в
`multi_throw_splitter`). Если нужен строгий контроль меток — проверяйте CSV
до запуска реплея или используйте `.bin`.

### 2.1 Паспорт тела

`_load_passport` принимает JSON со схемой `vpv.body_passport.v1` (или без
поля `schema`). Используются:

- `calibration.accel_scale_bias`: если `applied=true` и заданы `scale_s`
  (вектор на датчик или `M` значений) и `bias_sensor_m_s2` (`M×3`), к
  `acc` применяется `apply_acc_calibration`: $(a-b_a)\oslash s$; иначе acc
  сырой;
- `sensor_mounting.rotations_A_to_sensor`, `...positions_m_in_A`,
  `cm_in_A_m`: если заданы все три, число датчиков обязано совпадать с
  числом датчиков записи (CSV/.bin); при несовпадении выбрасывается
  `ValueError` (fallback на фит не происходит). При совпадении геометрия
  тела и $C_i$ подставляются из паспорта (`geometry_source="passport"`),
  а если хотя бы одно из трёх полей отсутствует — остаётся геометрия из
  общего фита окон (`geometry_source="fit_from_windows"`). Тензор формы
  всегда берётся из фита;
- `mass_kg` (в `Body` при паспортной геометрии);
- `equivalent_box_m.a,b,c`: если все конечны и положительны, масштаб бокса
  равен $\sqrt[3]{abc}$ и помечается как применённый, иначе остаётся
  `0.12` м;
- `name` (заголовок отчёта), `acc_note` (примечание к калибровке acc);
  `body_id` только читается в профиль и в отчёт/payload не попадает.

`processing.box_scale_source` и `replay.box_scale_source` равны `passport`
только когда передан паспорт и в нём реально применены валидные
`equivalent_box_m.a,b,c`; во всех остальных случаях — `default` (включая
паспорт без `equivalent_box_m`: масштаб тогда остаётся `0.12` м, но
источник `default`). В отчёте сохраняются `processing.gyro_bias_rad_s`,
`gyro_bias_method`, `acc_calibration`, `rest_windows_s`,
`inertia_tracking` (`method` = `sliding`/`smooth`, `window_s/prior_weight` и
для `smooth` — `knot_spacing_s`, `deviation_weight`), `detection` (диагностика
`detect_flights`). При `smooth` в каждое окно `report.windows[]` добавляется
`shape_change` — словарь диагностики `SmoothInertiaTrack.diagnostics`
(включая `deviation_weight` и `n_invalid`; см.
[THROW_PHYSICS.md](THROW_PHYSICS.md), §5.3).

## 3. Стадии конвейера и контракт payload

`build_replay_report(csv_path, *, passport_path=None, detect_config=None,
track_window_s=0.2, prior_weight=0.05, inertia_method="sliding",
smooth_knot_s=0.10, smooth_prior_weight=0.02)` возвращает `(report, payload)`:

1. `_load_source_flight` → `Flight` + `source_kind`;
2. `_load_passport` + `_apply_passport` → калиброванный `Flight` и
   возможные $C_i$;
3. `detect_flights(flight, config, rotations=rotations)` → окна, общий
   `FlightFit`, `gyro_bias`, `rest_windows_s`, диагностика;
4. `_profile_body(fit.body, profile)` → `Body` и `geometry_source`;
5. `prepare_motion(flight, body, gyro_bias)` → `MotionModel` по всей записи;
6. для каждого обнаруженного окна (включая исключённые):
   - `window_flight = calibrated_flight.between(start_s, end_s)`;
   - `track = track_flight_inertia(window_flight, body, gyro_bias,
     window_s=track_window_s, prior_weight=prior_weight)` для
     `inertia_method="sliding"` (по умолчанию) или
     `track_flight_inertia_smooth(window_flight, body, gyro_bias,
     knot_spacing_s=smooth_knot_s, deviation_weight=smooth_prior_weight)`
     для `inertia_method="smooth"` (опорный тензор — базовая форма,
     `smooth_prior_weight` — приор амплитуды отклонения от него);
   - `traj = trajectory_window(motion, start_s, end_s,
     rest_windows_s=..., previous_window_end_s=...)`;
   - `_replay_frames(...)` → кадры окна (до `MAX_REPLAY_FRAMES=600`,
     прореживание `_frame_indices`);
   - запись в `report.windows` (`index`, `label="Бросок N"`, `start_s`,
     `end_s`, `duration_s`, `samples`, `mean_omega_rad_s`,
     `max_omega_rad_s`, `shape_residual`, `included`, `quality`, `note`,
     `anchor_kind`, `anchor_span_s`, `release_velocity_m_s`,
     `path_extent_m`, `box_sides_median`, `moment_ratios_median`);
7. `_build_timeline` — фоновая дорожка всей записи (~40 Гц, до 1200
   кадров) с точными кадрами внутри окон и приближёнными промежутками;
8. `payload = {"report": report, "replay": {...}}`.

`report` содержит `schema="vpv.replay.v1"`, `generated_at`, `title`,
`source`, `processing`, `fit` (`included_labels`, `shape_valid`, `body` от
`body_report_payload`, `diagnostics`), `windows`, `limitations`.
`payload["replay"]`: `mode="auto"`, `inertia_method` (и `smooth_knot_s`,
`smooth_prior_weight` для `smooth`), `max_frames`, `box_scale_m`,
`box_scale_source`, `windows` (кадры) и `timeline`. `payload` также содержит
`report` (добавляется в `build_replay_report`, а `see.py` страхует
`payload.setdefault("report", report)`).

### 3.1 Кадры окна

Каждый элемент `replay.windows[i]` — словарь с массивами одинаковой длины
`n` (порядок — кадры после прореживания):

| Поле | Формат / смысл |
|---|---|
| `t` | время от начала окна, с, 5 знаков; `t[0]=0` |
| `q` | `[w,x,y,z]` тела в мире, 6 знаков, hemisphere-выравнивание |
| `omega` | $\omega_B$ в рад/с, 4 знака |
| `position` | ЦМ в мире относительно начала окна, м, 5 знаков |
| `box_q` | кватернион бокса (`R_WB @ axes`, оси $B$), 6 знаков |
| `box_sides` | стороны единичного объёма (до масштаба), 4 знака |
| `ratios` | спроецированная диагональ $I_B$ / max, 4 знака |
| `inertia` | **новое поле**: сырой $I/\operatorname{tr}I$ в $B$, `n×3×3`, 6 знаков |
| `inertia_valid` | **новое поле**: `n` булевых флагов измерения (false — заполнено ближайшим валидным) |
| `residual` | невязка скользящего окна, 4 знака |

### 3.2 Аддитивная совместимость

Схема остаётся `vpv.replay.v1`; новые поля добавлены без изменения смысла
старых:

- `source.name`, `source.kind` (`"csv"`/`"bin"`);
- `processing.box_scale_source`, `replay.box_scale_source`;
- `processing.inertia_tracking.method`, `knot_spacing_s` и
  `deviation_weight` (для `smooth`), `replay.inertia_method`,
  `replay.smooth_knot_s`, `replay.smooth_prior_weight`,
  `windows[].shape_change` (для `smooth`);
- в кадрах — `inertia` и `inertia_valid`.

Старые payload без этих полей читаются `throw_replay.py`:

- нет `inertia` → `inertia_body=None`, `principal_moments=None`,
  `inertia_valid` весь `False`, на графике моментов выводится надпись
  «inertia missing in payload», в HUD — fallback-строка; остальная сцена
  рисуется;
- есть `inertia`, но нет `inertia_valid` → все кадры считаются валидными;
- нет `box_scale_m` → масштаб `0.12` м (`DEFAULT_BOX_SCALE_M` в
  `throw_replay.py`), источник `default`;
- есть `box_scale_m`, но нет `box_scale_source` → масштаб берётся из
  `box_scale_m`, источник `default` (условная подпись), сцена строится;
- `viewer.html` не менялся и новые поля игнорирует.

## 4. Новый модуль `modeling/visualization/throw_replay.py`

Модуль чистый: из внешних/проектных зависимостей импортирует только
`numpy` и `modeling.geometry.mesh_builder` (`BOX_FACES`, `_UNIT_CORNERS`,
`build_morphing_box_frames`, `quat_to_rotmat`), а `matplotlib` — лениво.
Публичные имена реэкспортированы из `modeling/visualization/__init__.py`.

### 4.1 Типы

```python
@dataclass(frozen=True)
class SensorPose:
    sensor_id: int
    offset_body_m: np.ndarray          # p_i - c
    rotation_sensor_to_body: np.ndarray # C_i.T

@dataclass(frozen=True)
class ReplayWindowScene:
    window_index: int
    label: str
    t_s: np.ndarray
    position_cm_world_m: np.ndarray
    rotation_body_world: np.ndarray
    rotation_box_world: np.ndarray
    box_sides: np.ndarray              # V=1
    box_sides_scaled: np.ndarray       # * box_scale_m
    box_vertices_world_m: np.ndarray   # (n, 8, 3)
    box_faces: np.ndarray
    inertia_body: np.ndarray | None    # (n, 3, 3) или None для старого payload
    inertia_valid: np.ndarray
    principal_moments: np.ndarray | None
    omega_body: np.ndarray
    residual: np.ndarray
    velocity0_world_m_s: np.ndarray
    anchor_kind: str
    anchor_span_s: tuple[float, float] | None
    box_scale_m: float
    box_scale_source: str              # passport | default | override
    sensor_poses: tuple[SensorPose, ...]
    sensor_positions_world_m: np.ndarray
    sensor_rotations_world: np.ndarray
    included: bool
    quality: str | None
    note: str
    metadata: dict[str, Any] = field(default_factory=dict)
```

### 4.2 Функции

| Функция | Назначение |
|---|---|
| `list_replay_windows(payload)` | лёгкие описания окон из `report.windows` + длина кадров для `--list-windows` |
| `default_window_index(payload)` | индекс первого `included` окна, иначе 0; ошибка при пустом списке |
| `build_replay_scene(payload, window_index=None, box_scale_m=None)` | валидация и сборка `ReplayWindowScene`; `box_scale_m` — ручное переопределение (`box_scale_source="override"`) |
| `render_throw_replay(scene_or_payload, window_index=None, output_path=None, fps=30, stride=1, show=False, title=None, show_v0=True)` | Matplotlib-анимация, возвращает `FuncAnimation`; `.gif` через pillow, `.mp4` через `ffmpeg`; при `output_path` и `show=False` фигура закрывается после сохранения |
| `save_throw_still(scene_or_payload, frame_index, output_path, *, window_index=None, title=None, show_v0=True, dpi=130)` | один PNG-кадр без дисплея |

Валидация: конечные массивы нужных форм, положительные `box_sides` и
`box_scale_m`, ненулевые кватернионы, `inertia` формы `(n,3,3)`,
`inertia_valid` формы `(n,)`, индекс окна в диапазоне.

### 4.3 Что показывает 3D-сцена

- серую дугу ЦМ (`CM arc`) и бирюзовый след до текущего кадра (`trail`);
- деформирующийся полупрозрачный бокс (`box_sides_scaled`, `box_q`),
  вращающийся вместе с датчиками/осями $B$; пол — сетка на нижней границе
  сцены, мировые оси X/Y/Z в начале координат, стрелка гравитации `g` вниз
  в углу;
- стрелку $v_0$ из первой точки ЦМ: направление — `release_velocity_m_s`
  (единичный вектор), длина **визуальная** $0.32\cdot$ характерного размера
  сцены, не физический масштаб скорости; подпись `v0`, а при
  `anchor_kind=="none"` — `v0 (cond.)`. Численное $\|v_0\|$ — в HUD;
- корпуса датчиков в точках
  $x_i^W(t)=x_{\rm CM}^W(t)+R_{WB}(t)(p_i-c)$ с ориентацией
  $R_{WB}(t)C_i^\top$; полуразмеры визуальной коробки
  `SENSOR_HALF_DIMS_M=(0.035, 0.022, 0.005)` м (полные 0.07×0.044×0.010 м),
  это заглушка, а не измерение. Цвета из фиксированной палитры, подписи
  `S<id>`;
- HUD: время, $\|\omega\|$, $\|v_0\|$, `anchor` (+ `CONDITIONAL` для
  `none`, span для rest/quasi), строка бокса (для `passport` — размеры в
  метрах с масштабом; иначе относительные стороны $V=1$ с пометкой
  `conditional`), метка/качество/`included` окна, число невалидных кадров
  инерции или fallback-строка для старого payload.

### 4.4 Боковые графики и невалидные кадры

Четыре панели синхронизированы курсором времени:

1. $\|\omega_B\|$, рад/с;
2. стороны бокса $a,b,c$ (единичный объём, до масштаба);
3. главные моменты $\lambda_j(I(t))/\operatorname{tr}I(t)$ (из полного
   `inertia`, включая внедиагональные компоненты); невалидные кадры
   помечаются красными крестиками и полупрозрачными вертикальными
   полосами, в легенде — `invalid`; при отсутствии `inertia` выводится
   текстовая заглушка;
4. невязка скользящего окна.

Окно воспроизводится **только целиком и точно**: `render_throw_replay`
берёт кадры `replay.windows[window_index]` (уже прореженные до 600), без
приближённых промежутков и без `replay.timeline`. `--stride N` прореживает
эти кадры дополнительно, `fps` задаёт частоту анимации (не физическое
время). Промежутки между окнами и полная шкала остаются только в старом
`viewer.html`.

## 5. CLI `see.py`

Запуск из корня репозитория:

```bash
python3 see.py [SOURCE] [опции]
# или, если зависимости в .venv:
.venv/bin/python see.py [SOURCE] [опции]
```

`see.py` лежит в корне и импортирует `host.tensor_toss...` и `modeling...`;
Python добавляет каталог скрипта в `sys.path`, поэтому `PYTHONPATH` не
нужен. Для скриптов/команд вида `python3 -m tensor_toss` по-прежнему нужно
`PYTHONPATH=host:.`.

| Опция | По умолчанию | Смысл |
|---|---|---|
| `SOURCE` (позиционная) | `measurements/A/throw_001.bin` | вход `.bin` или `.csv` |
| `--passport JSON` | нет | паспорт тела (калибровка acc, геометрия, масштаб бокса, имя) |
| `--window N` | первое `included` окно | индекс окна (0-based) |
| `--list-windows` | — | вывести окна (звёздочка `*` — окно по умолчанию) и выйти |
| `--out FILE.gif\|mp4` | нет | сохранить анимацию |
| `--still FILE.png` | нет | сохранить один кадр (несовместим с `--out` и `--show`) |
| `--frame K` | `0` | индекс кадра для `--still` |
| `--fps N` | `30` | частота анимации |
| `--stride N` | `1` | брать каждый N-й кадр |
| `--track-window-s S` | default host (`0.2`) | окно скользящей формы, передаётся в `build_replay_report` |
| `--prior-weight W` | default host (`0.05`) | вес регуляризации к общему тензору |
| `--inertia-method {sliding,smooth}` | `sliding` | метод оценки $I(t)$ в окнах: скользящий (по умолчанию) или гладкая совместная оценка |
| `--smooth-knot-s S` | `0.10` | шаг узлов B-сплайна для `--inertia-method smooth` |
| `--smooth-prior-weight W` | default host (`0.02`) | приор амплитуды отклонения от опорного тензора для `--inertia-method smooth` (конечное $\ge 0$) |
| `--show` | включается по умолчанию без `--out`/`--still` | открыть интерактивное окно Matplotlib |

Примеры:

```bash
# окно по умолчанию (первое включённое) с паспортом
python3 see.py measurements/A/throw_001.bin \
  --passport reports/A/passport/passport.json

# список окон и |v0|/anchor
python3 see.py measurements/A/throw_001.bin --passport reports/A/passport/passport.json --list-windows

# конкретное окно и PNG-кадр
python3 see.py measurements/A/throw_001.bin --passport reports/A/passport/passport.json \
  --window 1 --still /tmp/throw_w1.png --frame 100

# GIF/MP4 с прореживанием и настройкой скользящего окна
python3 see.py measurements/A/throw_001.bin --passport reports/A/passport/passport.json \
  --window 0 --out /tmp/throw_w0.gif --fps 20 --stride 2 \
  --track-window-s 0.15 --prior-weight 0.1

# опциональная гладкая совместная оценка I(t) по всему окну
python3 see.py measurements/A/throw_001.bin --passport reports/A/passport/passport.json \
  --inertia-method smooth --smooth-knot-s 0.10 --smooth-prior-weight 0.02 \
  --list-windows
```

Ошибки (нет файла, неизвестное расширение, нет окон, неверный паспорт,
неподдерживаемый формат вывода, несовместимые флаги `--still` с `--out`
или `--show`) печатаются в stderr, код возврата `2`. Интерактивный
`--show` требует GUI-бэкенд Matplotlib; `--still` и `--out` работают без
дисплея (тесты используют Agg).

## 6. Изменённые/добавленные файлы и legacy-статус

Новый путь реплея:

- добавлен `modeling/visualization/throw_replay.py`, экспорт в
  `modeling/visualization/__init__.py`, тест
  `modeling/tests/test_throw_visualization.py`;
- `see.py` переписан под новый CLI;
- `body/identification/tracking.py` — в `InertiaTrack` добавлено сырое поле
  `inertia` (поведение скользящего метода сохранено);
- `body/identification/tracking_smooth.py` — опциональная гладкая совместная
  оценка `track_inertia_smooth`/`track_flight_inertia_smooth`,
  `SmoothInertiaTrack`; тест `body/tests/test_tracking_smooth.py`;
- `host/tensor_toss/experiment/replay_report.py` — чтение `.bin`, `source.kind/name`,
  `box_scale_source`, поля кадров `inertia`/`inertia_valid`;
- `host/tensor_toss/live.py` — `--replay` принимает CSV или `.bin`;
- тесты `body/tests/test_body.py`, `host/tests/test_host.py` расширены;
- документация: этот файл, [THROW_PHYSICS.md](THROW_PHYSICS.md),
  обновления [README.md](../README.md), [ARCHITECTURE.md](ARCHITECTURE.md),
  [HOST.md](HOST.md), [BODY.md](BODY.md),
  [modeling/README.md](../modeling/README.md).

Legacy-слои `modeling/estimation/`, `modeling/simulation/`,
`modeling/ingest/` и `modeling/visualization/playback_mpl.py` не входят в
новый конвейер `see.py`; их физика (включая `fit_time_varying_inertia`) и
старые рецепты сохранены для исследовательских задач и обратной
совместимости. `viewer.html` (`host/tensor_toss/ui/throw_viewer.py` +
`throw_viewer.html`) не изменялся: он по-прежнему рисует HTML-сцену по
`report`/`replay.windows`/`timeline`, но не использует новые поля
`inertia`/`inertia_valid`.

## 7. Тесты и фактическая проверка

Команды выполнялись из корня проекта с `.venv/bin/python` (в системном
Python окружения не было `numpy`):

```bash
PYTHONPATH=. .venv/bin/python body/tests/test_body.py
PYTHONPATH=host:. .venv/bin/python host/tests/test_host.py
PYTHONPATH=. .venv/bin/python -m unittest modeling.tests.test_throw_visualization -v
```

Результат на момент проверки:

- `body/tests/test_body.py`: 10 тестов, `ALL TESTS PASSED` (включая
  `test_auto_detect_track_trajectory` с проверкой `InertiaTrack.inertia`,
  симметрии, следа 1, совпадения диагонали с `ratios` и nearest-valid
  заполнения);
- `host/tests/test_host.py`: 20 тестов, `ALL HOST TESTS PASSED` (включая
  `test_replay_report_export` для CSV, `test_replay_report_bin_source` для
  `.bin`, контракт `inertia`/`inertia_valid`, паспорт без `equivalent_box_m`,
  интеграцию с `build_replay_scene` и ошибки на пустой/битый `.bin`);
- `modeling/tests/test_throw_visualization.py`: 6 тестов, `OK` (сцена,
  масштаб, $C_i^\top$, `v0`/anchor, fallback старого payload без
  `inertia`/`box_scale_source`, PNG и GIF без дисплея).

Ручной smoke:

```bash
.venv/bin/python see.py measurements/A/throw_001.bin \
  --passport reports/A/passport/passport.json --list-windows
```

дал 14 окон, все включены; окно 0 — 457 кадров, `anchor=rest`, $\|v_0\|=2.700$ м/с;
окно 1 — `quasi`; окно 11 — `none` (условная траектория). Команда
`--still /tmp/vpv_still.png --frame 100 --window 0` успешно записала PNG
(~211 КБ). Временные артефакты (`/tmp/...`) не являются частью
репозитория.

## 8. Ограничения и направления развития

| Ограничение | Детали |
|---|---|
| Бокс в фиксированных осях $B$ | строится по диагонали $I_{xx},I_{yy},I_{zz}$, а не по собственным осям главных моментов; внедиагональные компоненты видны в `inertia` и на графике главных моментов, но не в форме бокса |
| Масштаб бокса условен | 0.12 м (`default`) без валидного `equivalent_box_m` в паспорте; с паспортом берётся только геометрическое среднее $\sqrt[3]{abc}$, точные габариты `a,b,c` паспорта не используются по отдельности |
| Нет стрелки $v_0$ в HTML | `viewer.html` показывает числовые `|v0|`/компоненты, но не 3D-стрелку; стрелка есть только в Matplotlib-реплее |
| Точный реплей только в окнах | `throw_replay.py` не проигрывает промежутки между окнами; полная шкала с приближёнными промежутками осталась в `viewer.html` (`replay.timeline`) |
| Форма $I(t)$ квазистатическая | `track_inertia_shape` решает регуляризованную задачу в скользящем окне с опорой на общий тензор, а не полный TV-решатель с $\dot I\omega$ (он остался в legacy `modeling/estimation/state_space_tv.py`) |
| Параметры трекинга | в `see.py` доступны `--track-window-s`, `--prior-weight`, `--inertia-method {sliding,smooth}`, `--smooth-knot-s` и `--smooth-prior-weight`; в host CLI `--replay` есть `--inertia-window SECONDS` (соответствует `track_window_s`), `--inertia-method`, `--smooth-knot-s` и `--smooth-prior-weight`; `prior_weight` там не вынесен и остаётся 0.05 |
| Гладкая оценка `smooth` | опциональна (`inertia_method="smooth"`); опорный тензор — базовая форма, ищутся гладкие trace-free отклонения от него с приором `deviation_weight` (по умолчанию 0.02); предполагает постоянный мировой $L_0$ и не заменяет скользящий метод по умолчанию; при слабой вращательной возбудимости часть компонент смещается к опоре (см. [THROW_PHYSICS.md](THROW_PHYSICS.md), §5.3) |
| Экспорт | `.gif` требует `pillow`, `.mp4` — `ffmpeg` в PATH; `--show` требует GUI-бэкенд |
| Ранний обрыв датчика в `.bin` | `flight_from_channels` режет общую сетку по пересечению диапазонов датчиков; live-логика `sensor_lost` в офлайн-реплее не применяется |
| Старый payload | без `inertia` график главных моментов и HUD показывают fallback-сообщение; маска валидности пустая |
