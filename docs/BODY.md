# Офлайн-ядро `body/`

> [!NOTE]
> `body/` — чистая физика и алгоритмы над уже синхронизированными данными.
> На вход — `Flight` или CSV; на выход — форма тензора, ЦМ, геометрия,
> абсолютный масштаб, отчёты. Никакого serial, GUI, портов и Tkinter здесь нет.
> Модель работает с любым числом активных датчиков ≥1: два датчика — штатный
> режим (форма, ЦМ, относительное положение/поворот, масштаб), третий даёт
> дополнительную избыточность и контроль невязок.

## Слои и зависимости

```mermaid
flowchart BT
    CORE["core/<br/>constants · tensor · kinematics · numeric · model · flight"]
    ID["identification/<br/>inertia · geometry · fit<br/>motion · tracking"]
    SC["scaling/<br/>oscillation · inertia · pendulum"]
    EXP["experiment/<br/>segment · windows · replay · campaign · report"]
    IO["io/csv.py"]
    SIM["simulation/flight.py"]

    ID --> CORE
    SC --> CORE
    EXP --> CORE
    EXP --> ID
    EXP --> SC
    IO --> CORE
    SIM --> CORE
```

```text
body/
├── __init__.py              публичный фасад `from body import ...`
├── core/
│   ├── constants.py         STANDARD_GRAVITY
│   ├── tensor.py            I: главные оси, поворот, Штейнер, бокс/эллипсоид, эллипсоид инерции
│   ├── kinematics.py        skew, Wahba, интегрирование ориентации
│   ├── numeric.py           общие runs/odd_window/rms и параметры Савицкого–Голея
│   ├── model.py             Body, SensorArray
│   └── flight.py            Flight
├── identification/
│   ├── inertia.py           форма I_C по моментам импульса
│   ├── geometry.py          ЦМ и p_i по Ривальсу
│   ├── fit.py               fit_flights: мульти-окна, C_i, смещения
│   ├── motion.py            a_ext, привязка к гравитации, траектория ЦМ
│   └── tracking.py          скользящая форма I(t), бокс единичного объёма
├── scaling/
│   ├── oscillation.py       ось, фит колебания, физический маятник
│   ├── inertia.py           трифиляр, крутильный эталон, scale_inertia
│   └── pendulum.py          pendulum_scale: λ и ЦМ по 4+ осям
├── experiment/
│   ├── segment.py           автовыделение полёта и колебаний
│   ├── windows.py           автопоиск окон полёта и опор по всей записи
│   ├── replay.py            кадры окон и полная временная дорожка 3D-реплея
│   ├── campaign.py          накопление бросков/маятников
│   └── report.py            summary.json / summary.md
├── io/csv.py                длинный CSV ↔ Flight
├── simulation/flight.py     синтетический полёт
├── tests/test_body.py
└── examples/{demo,from_csv}.py
```

<details>
<summary>Почему форма считается по `gyro[0]`, а не по всем датчикам сразу?</summary>

После оценки/применения поворотов $C_i$ все датчики жёсткого тела видят одну
и ту же $\omega_B$. Первый активный датчик задаёт систему тела $B$ и начало
координат; его гироскоп уже содержит всю информацию для уравнения Эйлера.
Остальные датчики нужны для геометрии, оценки $C_i$ и диагностики
`rotation_residual`, а не для дублирования формы. Поэтому при отказе любого
датчика форма и ЦМ продолжают считаться по первому из оставшихся, а при двух
датчиках сохраняются и относительные $p_i$, $C_i$.

</details>

## Публичный API

```python
from body import (
    Body, SensorArray, Flight,
    fit_flights, fit_oscillation, physical_pendulum,
    scale_inertia, pendulum_scale, trifilar_moment,
    torsion_constant, torsion_moment,
    Campaign, PendulumRecord,
    search_flight, search_oscillation,
    detect_flights, DetectConfig,
    prepare_motion, trajectory_window, integrate_motion,
    track_flight_inertia, box_sides_from_ratios, box_sides_from_axis_moments,
    inertia_ellipsoid_semiaxes, metric_inertia_ellipsoid_semiaxes,
    replay_frames, replay_timeline, window_orientation,
    ReplayFrames, ReplayTimeline,
    analytic_throw, AnalyticThrow,
    load_host_csv, write_host_csv,
    orientations, shape_residual, shape_system,
    simulate_flight,
)
```

| Группа | Имена | Назначение |
|---|---|---|
| Данные | `Flight`, `Body`, `SensorArray`, `Principal` | контейнеры с валидацией форм |
| Форма/геометрия | `fit_flights`, `FlightFit`, `orientations`, `shape_system`, `shape_residual` | форма `I_C`, ЦМ, `p_i`, `C_i`, диагностика; интегрирование $R(t)$ и система $R(t)I\omega=L_0$ для невязок/3D-реплея |
| Колебания | `fit_oscillation`, `axis_from_gyro`, `physical_pendulum`, `Oscillation`, `AxisMoment` | ось, частота, момент маятника |
| Масштаб | `scale_inertia`, `pendulum_scale`, `trifilar_moment`, `torsion_constant`, `torsion_moment` | абсолютный `I_C` |
| Сегментация | `search_flight`, `search_oscillation`, конфиги | окна опытов |
| Авто-реплей | `detect_flights`, `DetectConfig`, `prepare_motion`, `trajectory_window`, `integrate_motion`, `track_flight_inertia`, `box_sides_from_ratios`, `box_sides_from_axis_moments`, `inertia_ellipsoid_semiaxes`, `metric_inertia_ellipsoid_semiaxes`, `apply_acc_calibration` | окна полёта, опоры, траектория ЦМ, приближённое движение вне окон, скользящая форма, эллипсоид инерции и пропорциональный бокс |
| Кадры реплея | `replay_frames`, `replay_timeline`, `window_orientation`, `ReplayFrames`, `ReplayTimeline` | выборка и интерполяция кадров окна, полная дорожка записи с приближёнными промежутками |
| Аналитика броска | `analytic_throw`, `AnalyticThrow` | прогноз свободного полёта по начальным $q,\omega,v$ и тензору $I$: точная парабола ЦМ и свободное вращение по уравнениям Эйлера (RK4) |
| Кампания | `Campaign`, `PendulumRecord` | накопление и пересчёт |
| Отчёт | `build_report`, `format_markdown`, `jsonable` | `summary.json/.md` |
| CSV | `load_host_csv`, `write_host_csv`, `flight_from_channels` | обмен с host |
| Синтетика | `simulate_flight` | тесты и демо |

## Модель данных

```mermaid
classDiagram
    class Flight {
        t: ndarray (N,)
        gyro: ndarray (M,N,3)
        acc: ndarray (M,N,3)
        sensor_ids: tuple[int] | None
        n_sensors: int
        between(start, end)
    }
    class Body {
        inertia: ndarray (3,3)
        mass: float | None
        cm: ndarray (3,)
        sensors: SensorArray | None
        principal()
        inertia_about(point)
        offsets_from_cm()
        scaled(factor)
        rotated(R)
    }
    class SensorArray {
        rotations: ndarray (M,3,3)  # C_i: B -> S_i
        positions: ndarray (M,3)    # p_i в B, p_0=0
        to_body(v, i)
        to_sensor(v, i)
    }
    class FlightFit {
        body: Body
        diagnostics: dict
    }
    class Oscillation {
        omega0, omega0_error, gamma, rms
        axis: ndarray | None
        period
    }
    class AxisMoment {
        axis: ndarray
        moment: float
        sigma: float
        label: str
    }
    class ScaleResult {
        body: Body
        factor: float
        relative_error: float | None
        consistency: float | None
    }
    Flight --> FlightFit
    FlightFit --> Body
    Body --> SensorArray
```

| Объект | Поля/формы | Единицы/соглашения |
|---|---|---|
| `Flight` | `t (N,)`, `gyro (M,N,3)`, `acc (M,N,3)`, `sensor_ids` | `t` в секундах, данные в осях датчиков |
| `Body` | `inertia (3,3)`, `mass`, `cm (3,)`, `sensors` | `I` относительно ЦМ в `B`, симметризуется в `__post_init__` |
| `SensorArray` | `rotations (M,3,3)`, `positions (M,3)` | `C_i: B→S_i`; `v_B = v_S @ C_i` |
| `Principal` | `moments (3,)`, `axes (3,3)` | моменты по возрастанию, столбцы — оси, знак фиксирован |
| `Oscillation` | `omega0`, `omega0_error`, `gamma`, `rms`, `axis` | рад/с; `axis=None` для скалярного сигнала |
| `AxisMoment` | `axis`, `moment`, `sigma`, `label` | `axis` единичная, момент относительно ЦМ |
| `ScaleResult` | `body`, `factor`, `relative_error`, `consistency` | `factor=λ`; `consistency` — разброс/невязка |
| `Segment` | `start`, `end`, `markers`, `diagnostics` | индексы `[start, end)` в исходном `Flight` |
| `SegmentSearch` | `state: pending/done/failed`, `segment`, `reason` | результат поиска окна |

## Алгоритмы

### 1. Форма тензора: `identification/inertia.py`

| Шаг | Код | Формула |
|---|---|---|
| интегрирование ориентации | `core.kinematics.orientations` | $q_{k+1}=q_k\otimes \exp(\frac12(\omega_k+\omega_{k+1})\Delta t)$ |
| матрица момента | `shape_system` | $R(t)G(\omega)\theta$, центрирование по времени |
| мульти-окна | `identify_shape` | каждый блок делится на норму, затем `vstack` |
| решение | `np.linalg.svd` | последний правый сингулярный вектор |
| нормировка | `from_components` | знак по $\operatorname{tr}>0$, затем $\operatorname{tr}=1$ |

Диагностика: `shape_rank` (порог $10^{-3}s_0$), `shape_condition = s0/s[-2]`,
`shape_residual`.

### 2. Геометрия: `identification/geometry.py`

```mermaid
flowchart LR
    W["ω(t)"] --> EPS["ε = Savgol(ω, окно 0.04 с, poly 3)"]
    EPS --> M["M = [ε]× + [ω]×²"]
    M --> RHO["ρ_i: МНК a_i = M ρ_i"]
    M --> POS["p_i: МНК (a_i − a_0) = M p_i"]
    RHO --> CM["c = mean(p_i − ρ_i)"]
    POS --> CM
    M --> COND["geometry_condition, cm_residual,<br/>position_residual"]
```

- Окно Савицкого–Голея по умолчанию `DEFAULT_SAVGOL_TIME_S = 0.04` с,
  `polyorder=3`, минимум 5 отсчётов.
- `identify_geometry` принимает список `(t, gyro_body, acc_body)`; для `M=1`
  `positions=0`, `cm=-ρ_0`; для `M=2` оцениваются `p_1` (вектор между
  датчиками в `B`) и `cm`, а `ρ_i` находятся из $a_i=M(\omega,\varepsilon)\rho_i$.
  Полный 3D-набор `p_i` требует вращений по разным осям (матрица $M$ должна
  быть невырожденной); третий датчик даёт не только избыточность, но и
  диагностику замыкания `position_residual`.
- В `fit_flights` окно Савицкого–Голея вычисляется из медианного шага времени:
  нечётное, ≥ 5.

### 3. Сборка `fit_flights`

| Этап | Что делает |
|---|---|
| проверки | одинаковое число датчиков и одинаковые `sensor_ids` во всех окнах |
| смещения | `gyro_bias`, `acc_bias` формы `(M,3)` в осях датчиков |
| повороты | если `rotations=None`: Wahba по объединённым `ω_ref` и `ω_i` |
| приведение к `B` | `v_B = (v_S - bias_S) @ C_i` |
| форма | `identify_shape` по `gyro[0]` (первый активный датчик) |
| геометрия | `identify_geometry` по всем датчикам |
| диагностика | `rotation_residual` = СКО `gyro_i - gyro_0` после приведения |

> [!IMPORTANT]
> Система тела `B` — оси **первого активного датчика** (строка 0 `Flight`),
> начало координат — сам этот датчик. `p_0 = 0`.

### 4. Колебания и маятник: `scaling/oscillation.py`

| Функция | Что делает |
|---|---|
| `axis_from_gyro` | SVD матрицы `omega_B(t)` → единичная ось; знак по максимальной компоненте |
| `fit_oscillation` | проекция на ось, FFT-пик + МНК начальных амплитуд, затем `curve_fit` затухающей синусоиды с `offset` и `drift` |
| `Oscillation` | $\omega_0=\sqrt{\omega_d^2+\gamma^2}$, `period`, ошибка $\omega_0$ из ковариации |
| `physical_pendulum` | $I_O=mgd/\omega_0^2$, $I_C=I_O-md^2$, `sigma` из ошибки $\omega_0$ и `distance_error` |

$$
\alpha(t)=e^{-\gamma t}(A\cos\omega_d t+B\sin\omega_d t)+c_0+c_1t.
$$

Ограничения: минимум 10 отсчётов; нужна 3-осевая `omega` для определения оси;
момент должен быть положительным.

### 5. Абсолютный масштаб: `scaling/inertia.py`, `pendulum.py`

| Функция | Входы | Выход/поведение |
|---|---|---|
| `scale_inertia` | `shape: Body`, `AxisMoment[]`, `mass` | взвешенный МНК по $\lambda$; `relative_error`, `consistency` |
| `trifilar_moment` | периоды/массы тела и платформы, `R`, `L`, `offset` | $I_C(n)$ с вычитанием платформы и $m e^2$ |
| `torsion_constant` | `period_ref`, `inertia_ref` | $\kappa=4\pi^2 I_{ref}/T_{ref}^2$ |
| `torsion_moment` | `period`, `kappa` | $I=\kappa T^2/(4\pi^2)$ |
| `pendulum_scale` | `shape`, `mass`, `PendulumAxis[]` (≥4), `cm0` | нелинейный МНК по $\lambda,c$; `consistency` = СКО уравнения |

`pendulum_scale` перебирает старты: `cm0`, ноль, среднее pivots и 8 углов
bbox pivots; границы $\lambda\ge0$; `max_nfev=2000`.

### 6. Сегментация: `experiment/segment.py`

#### Бросок

```mermaid
stateDiagram-v2
    [*] --> Rest: ищем rest_mask
    Rest --> Launch: low_acc 0.04 с после rest_end
    Launch --> Flight: ждём rest 0.25 с после launch+0.15 с
    Flight --> Impact: high_acc >1.25g 0.05 с без возобновления low_acc
    Flight --> SoftImpact: нет пика → конец последнего low_acc
    Impact --> Done: start=launch+trim, end=impact−trim
    SoftImpact --> Done
    Done --> [*]
    Rest --> Failed: таймаут 6 с
    Launch --> Failed: таймаут 6 с
    Flight --> Failed: таймаут 6 с
```

| Маска/событие | Условие |
|---|---|
| `rest_mask` | медиана по датчикам: $\lvert\lvert a\rvert-g\rvert \le 0.15g$ и $\lvert\omega\rvert \le 0.10$ рад/с |
| `low_acc_mask` | $\lvert a\rvert < 0.65g$ |
| `high_acc_mask` | $\lvert a\rvert > 1.25g$ |
| `rest_window_s` | 0.20 с |
| `flight_confirm_s` | 0.04 с |
| `min_flight_s` | 0.15 с |
| `landing_confirm_s` | 0.05 с |
| `settle_window_s` | 0.25 с |
| `trim_start_s`, `trim_end_s` | 0.02 с, 0.02 с |
| `max_capture_s` | 6.0 с |
| `min_samples` | 5 |

> [!TIP]
> Мягкая посадка без пика >1.25g: `impact` = конец последнего
> низкоускоренного участка перед покоем, иначе `settle_start`. Все пороги —
> поля `FlightSegmentConfig`.

#### Колебания

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Motion: |ω| > 0.05 рад/с 0.05 с
    Motion --> Oscillating: ищем rest 0.25 с после motion+1.0 с
    Oscillating --> Done: rest найден
    Oscillating --> DoneOpen: прошло 15 с → конец записи, settled=false
    Motion --> Failed: нет движения за 15 с
```

| Параметр | Значение |
|---|---|
| `motion_gyro_min_rad_s` | 0.05 |
| `rest_gyro_max_rad_s` | 0.02 |
| `rest_acc_tolerance_g` | 0.15 |
| `rest_window_s` | 0.25 |
| `motion_confirm_s` | 0.05 |
| `min_oscillation_s` | 1.00 |
| `max_capture_s` | 15.0 |
| `trim_start_s`, `trim_end_s` | 0 / 0 |
| `min_samples` | 10 |

### 7. Кампания и отчёт: `experiment/campaign.py`, `report.py`

| Метод `Campaign` | Что делает |
|---|---|
| `set_calibration` | копирует смещения по физическим id датчиков |
| `add_flight` / `add_pendulum` | добавляет окно/запись |
| `fit_shape` | берёт **общие** датчики всех бросков (`_common_sensor_ids`), вырезает из каждого окна только их (`_subset_flight`) и вызывает `fit_flights`; если один датчик выбыл между бросками (3→2), старые и новые окна считаются по оставшимся |
| `fit_absolute` | берёт моменты всех маятников, при необходимости переводит ось из `sensor_id` в `B` через $C_i$ формы, затем `scale_inertia` с `effective_mass()` |
| `effective_mass` | явная масса, иначе масса последнего маятника |

`PendulumRecord(label, fit, mass_kg, distance_m, sensor_id=None).moment()` →
`AxisMoment` в осях датчика (или в `B`, если `sensor_id=None`).
`fit_absolute` для записи с `sensor_id` находит строку этого датчика в общем
наборе формы, берёт `shape.sensors.rotations[row]` ($C_i$) и поворачивает
ось в `B` (`axis_B = axis_sensor @ C_i`); если датчика нет в форме — ошибка.

`build_report` формирует `summary.json` (`vpv.experiment_report.v1`):
`shape` (тензор tr=1, главные моменты/оси, ЦМ, `p_i`, `C_i`, диагностика),
`absolute` (абсолютный тензор, главные моменты/оси, `factor`,
`relative_error`, `consistency`, эквивалентная геометрия), `throws`,
`pendulums`, `calibration`, `sensor_ids`, ошибки. `jsonable` превращает
`numpy`/NaN в строгий JSON; `format_markdown` — краткий `summary.md`.

### 8. Автопоиск, скользящий бокс и траектория

| Модуль/функция | Что делает |
|---|---|
| `experiment/windows.py` · `detect_flights` | ищет окна покоя/квазипокоя, сканирует качество формы скользящей ковариацией, по первому датчику устойчиво оценивает `rho0` с триммингом, выделяет участки с $\lvert a_0-M\rho_0\rvert<0.55g$, уточняет окна общим `fit_flights` и помечает несовместимые `included=false` |
| `identification/tracking.py` · `track_flight_inertia` | в скользящем окне (по умолчанию ~0.2 с, параметр `window_s` / `--inertia-window`) решает $(C(t)+\lambda I)c=\lambda c_{ref}$, $\lambda=w\operatorname{tr}C/6$, $w=0.05$; сохраняет полный сырой тензор формы $I/\operatorname{tr}I$ в B (`InertiaTrack.inertia`, включая внедиагональные компоненты); для бокса берутся диагональные моменты $I_{xx},I_{yy},I_{zz}$ в фиксированных осях B (S0), проецируются в допустимую область $I_{\max}\le 0.92(I_1+I_2)$ с сохранением порядка осей; бокс вращается по датчикам, собственные векторы тензора для ориентации бокса не используются. Метрический эллипсоид инерции (индикатриса) в плеере строится по полному $I(t)$: оси — собственные векторы, полуоси $\propto 1/\sqrt{I_i}$, общий масштаб $k_g^2$ |
| `box_sides_from_axis_moments` | стороны бокса вдоль фиксированных осей B: $a_i\propto\sqrt{6(I_j+I_k-I_i)}$, нормировка $abc=1$; порядок осей сохраняется |
| `box_sides_from_ratios` | тот же расчёт для отсортированных главных моментов (диагностика/совместимость): $a_i\propto\sqrt{6(I_j+I_k-I_i)}$ с нормировкой $abc=1$; вырожденная/отрицательная оценка даёт изотропный бокс или проекцию к опорной форме |
| `inertia_ellipsoid_semiaxes` | полуоси безразмерной индикатрисы $x^T I x=1$: $1/\sqrt{I_i}$ (в отличие от `equivalent_ellipsoid` однородного тела); требует положительных моментов |
| `metric_inertia_ellipsoid_semiaxes` | полуоси классического метрического эллипсоида инерции (индикатрисы $x^T I x=\text{const}$) в метрах: $a_i=k_g^2/k_i\propto I_i^{-1/2}$, где $k_i=\sqrt{I_i/m}$, $k_g=(k_1k_2k_3)^{1/3}=(\det(I/m))^{1/6}$; объём совпадает с эллипсоидом радиусов инерции $r^T (I/m)^{-1}r=1$; требует положительных моментов и массы |
| `identification/motion.py` · `prepare_motion` | приводит `gyro`/`acc` всех датчиков в B, считает $a_{ext}$ как среднее $a_i-M(\omega)\rho_i$ (Савицкий–Голей $\dot\omega$, 0.04 с), интегрирует относительную ориентацию |
| `trajectory_window` | выбирает последнюю опору перед окном: строгий покой или квазипокой ($\lvert a_{ext}\rvert\approx g$, малое $\lvert\omega\rvert$); привязывает ориентацию к $+z$ по $a_{ext}$ в опоре и интегрирует $R a_{ext}-g e_z$ методом трапеций от $v=0$; при отсутствии опоры `anchor_kind="none"` и траектория условна |
| `integrate_motion` | интегрирует мировое ускорение ЦМ методом трапеций; заданные начальные/конечные позиция и скорость выполняются гладкой полиномиальной поправкой (при только конечной опоре — интегрирование назад). Используется для приближённого движения вне окон броска: gyro-ориентация + акселерометр + удержание на найденном покое. |
| `experiment/replay.py` · `replay_frames` / `replay_timeline` / `window_orientation` | готовит кадры одного окна и полную временную дорожку записи: внутри окон — точные траектория и скользящая форма, вне окон — приближённое движение с привязкой к границам соседних окон и удержанием на покое; `window_orientation` интегрирует ручное окно по $\omega_B$. Бокс идёт по осям B, поэтому `box_q == q`. |
| `experiment/replay.py` · `analytic_throw` | прогноз свободного полёта по старту броска: ЦМ движется по точной параболе $r_0+v_0t-\frac{g t^2}{2}e_z$, ориентация и $\omega_B$ интегрируются по уравнениям Эйлера $I\dot\omega=(I\omega)\times\omega$ (RK4, шаг $\le 1/240$ с) с тензором $I$ из паспорта или формы фита; масштаб $I$ на вращение не влияет |
| `apply_acc_calibration` | покомпонентно применяет к `acc` паспортные `(a-b)/s` в осях датчиков |

Скользящая форма в коротком окне обычно возбуждает не все три оси, поэтому
регуляризация к общему тензору обязательна. Бокс и траектория зависят только
от `Flight` и восстановленного тела; host лишь вызывает эти функции.

### 9. CSV и синтетика

| Модуль | Детали |
|---|---|
| `io/csv.py` | `HOST_CSV_HEADER`, `flight_from_channels`, `load_host_csv`, `write_host_csv`; сортировка, уникальные метки, интерполяция на общую сетку, частота по медианному шагу или `fs` |
| `simulation/flight.py` | Эйлер RK4, $a_i=\varepsilon\times\rho_i+\omega\times(\omega\times\rho_i)$ (+ `external_acc`), повороты, смещения, шум, `seed`; возвращает `Flight` |

## Как использовать

```python
from body import AxisMoment, fit_flights, load_host_csv, scale_inertia

flight = load_host_csv("capture.csv")
fit = fit_flights(flight)
print(fit.body.principal().moments)      # форма I, tr=1
print(fit.body.cm, fit.body.sensors.positions)
print(fit.diagnostics)

scale = scale_inertia(
    fit.body,
    [AxisMoment([0, 1, 0], 0.0042, sigma=1e-5)],
    mass=0.35,
)
print(scale.body.principal().moments)    # абсолютный I_C
```

```python
from body import Campaign, PendulumRecord, fit_oscillation

campaign = Campaign(mass_kg=0.35)
campaign.set_calibration(gyro_bias, acc_bias)
campaign.add_flight(flight)
fit = campaign.fit_shape()
record = PendulumRecord("p1", fit_oscillation(t, omega), 0.35, 0.12, sensor_id=0)
campaign.add_pendulum(record)
scale = campaign.fit_absolute(fit.body)
```

Запуск проверок и примеров:

```bash
PYTHONPATH=. python3 body/tests/test_body.py
PYTHONPATH=. python3 body/examples/demo.py
PYTHONPATH=. python3 body/examples/from_csv.py capture.csv
```

## Тесты `body/tests/test_body.py`

| Тест | Что проверяет |
|---|---|
| `test_tensor_algebra` | Штейнер, главные оси, поворот, `SensorArray`, эквивалентный бокс/эллипсоид, индикатриса и метрический эллипсоид инерции, радиусы инерции |
| `test_flight_fit` | форма `I`, ЦМ, `p_i`, автооценка `C_i`, общее ускорение, вырожденный спин |
| `test_scale_methods` | фит колебаний, ось, маятник, трифиляр, крутильный эталон, `scale_inertia`, `pendulum_scale` по 4+ осям |
| `test_csv_and_full_passport` | CSV → `Flight` → форма → масштаб → бокс |
| `test_segmentation` | окно броска, pending/fail, окно колебаний |
| `test_campaign_and_report` | накопление с физическими id, форма, масштаб, `summary.md` |
| `test_two_sensor_campaign_and_axis_frame` | два датчика; отказ третьего между бросками (пересечение 3→2), ЦМ/`p_1`, ось маятника из S1 переводится в `B` через $C_1$ |
| `test_host_csv_writer_roundtrip` | запись/чтение длинного CSV |
| `test_auto_detect_track_trajectory` | синтетическая запись покой→толчок→полёт→покой: автоокно и опоры, форма/ЦМ/`p_1`, траектория от покоя, скользящий бокс единичного объёма в осях B, полный тензор `inertia` в кадрах и временной дорожке, настраиваемое окно формы, проекция некорректных моментов, метрический эллипсоид инерции |

## Ограничения `body/`

| Чего нет | Что это значит |
|---|---|
| 6-позиционная калибровка acc | смещение acc оценивается только вдоль гравитации |
| Оценка временных сдвигов | синхронизация ограничена `SENSORTIME`/интерполяцией |
| Аэродинамическая модель | сопротивление даёт систематику в абсолютных `ρ_i`/`cm` |
| Удары, качение, сыпучее | физика описана в [THEORY.md](THEORY.md), алгоритмов в ядре нет |
| Bootstrap/доверительные интервалы | есть только точечные диагностики и `sigma` фита |
| Клиппинг-флаги | нет автоматического исключения насыщенных окон |
| Трифиляр с неизвестным `e` | `offset` задаётся явно |
| Два датчика вместо трёх | относительных `p_i` меньше (одна база), нет третьего независимого контроля замыкания/жёсткости; при чистом вращении вокруг одной оси геометрия и форма вырождены |
| Реальные логи | синтетика и тесты покрывают код; реальные логи тела A разобраны в `reports/A/passport/` |
