# Анализ серий `throw_*.bin`: параметры тела, I(t) и пики для моделирования

> [!NOTE]
> Программа анализирует все записи `throw_*.bin` (41 файл, серии 1–5) и
> собирает короткий отчёт `report.md` только о том, что нужно для
> моделирования тела и его движения по IMU: параметры инерции/геометрии,
> их изменение с наполнением, критерии лучшей серии, `I(t)` и моменты пиков.
> Полные расчёты, статистика и покадровые кривые остаются в `results.json`,
> CSV, `traces/*.npz` и PNG. Старый отчёт
> `reports/A/throw_series_report.md` не перезаписывается; новые результаты
> лежат в `reports/A/series_analysis/`.

## Запуск

Из корня репозитория, без `PYTHONPATH`:

```bash
# Полный анализ: JSON, CSV, PNG и report.md (~15 с)
.venv/bin/python analysis/throw_series.py scan

# Только пересобрать report.md из results.json
.venv/bin/python analysis/throw_series.py report

# Краткое сравнение из results.json
.venv/bin/python analysis/throw_series.py compare --series 1,2

# Фильтры сканирования
.venv/bin/python analysis/throw_series.py scan \
  --series 2,3 --files throw_205.bin,throw_301.bin \
  --out-dir reports/A/series_analysis/subset

# Тесты
PYTHONPATH=host:. .venv/bin/python body/tests/test_series_analysis.py
```

## Модули и границы

| Файл | Ответственность |
|---|---|
| `body/experiment/series.py` | чистая логика: поиск файлов, номер серии и номинальные массы, проверка формы, счётчики насыщения, метрики `I(t)`, каналы кривых, нормировка на сетку 0–1, описательная статистика |
| `analysis/throw_series.py` | CLI и оркестрация: загрузка `.bin` через `host...replay_report._load_source_flight`, `detect_flights`, `prepare_motion`, `trajectory_window`, sliding/smooth треки, pooled-фиты, статистика (scipy), запись JSON/CSV |
| `analysis/series_plots.py` | PNG-графики (Matplotlib, Agg, 150 dpi) |
| `analysis/series_markdown.py` | русский `report.md` из `results.json` (без пересчёта физики) |
| `body/tests/test_series_analysis.py` | синтетические проверки метрик и smoke-тест на `throw_101.bin` |

Повторяются только существующие функции ядра: `detect_flights`,
`fit_flights`, `prepare_motion`, `trajectory_window`,
`track_flight_inertia`, `track_flight_inertia_smooth`; физика не дублируется.

## Выходы `reports/A/series_analysis/`

| Файл | Содержимое |
|---|---|
| `report.md` | сфокусированный русский отчёт: параметры тела, почему последние серии лучшие, `I(t)` и моменты пиков, приложения |
| `results.json` | всё машинночитаемое: источники, окна, фиты, метрики, пики, серии, сравнения, качество, пути к NPZ (NaN → `null`) |
| `files_summary.csv` | по строке на файл: источники, насыщение, форма, метрики и моменты пиков основного окна |
| `windows_summary.csv` | все окна: границы, качество, валидность, насыщение, опора, `|v0|`, метрики и пики обоих методов |
| `curves_sliding.csv`, `curves_smooth.csv` | кривые `series, metric, comp, normalized_t, mean, std, n` на 101 точке |
| `traces/<stem>_<method>.npz` | покадровые массивы основного окна: `t_s`, `t_abs_s`, `inertia`, `inertia_valid`, `principal_moments`, `box_sides`, `ratios`, `omega_body`, `omega_norm`, `residual`, `condition`, `valid` |
| `shape_series_comparison.png` | моменты/отношения по сериям: среднее ± СКО по файлам |
| `peaks_timing.png` | нормированные моменты пиков `|ω|`, отклонения `I`, `|dI/dt|`, экстремумов `λ` и бокса (медиана, min–max) |
| `inertia_change_vs_mass.png` | `tensor_rms_rel`, `principal_moment_rel`, `box_side_rel_range_max` против массы |
| `curves_principal_<method>.png`, `curves_diag_<method>.png` | среднее ± СКО по нормированному времени окна |
| `curves_per_file_series{1..5}.png` | пер-файловые `λ1, λ2, λ3(t)` в основном окне |
| `residual_omega_v0_vs_series.png` | невязки, `|v0|`, `⟨|ω|⟩`, изменение формы по сериям |
| `box_sides_change.png` | стороны бокса и их размах внутри окна (вспомогательный) |
| `correlations.png`, `data_quality.png` | корреляции с номинальной массой; насыщение/длительности/валидность (вспомогательные, в отчёт не встроены) |

## Определения и правила

- **Серия** — первая цифра числового суффикса имени (`throw_101` → 1).
  **Номинальные массы** (кг): 1→0.093, 2→0.123, 3→0.213, 4→0.303, 5→0.446.
  Это постановка/старый отчёт, а не измерение в файле; абсолютный масштаб
  `I` из свободного полёта не восстанавливается (`tr I = 1`).
- **Валидность.** `included` — окно вошло в общий fit `detect_flights`;
  `valid_shape = quality == "ok"` и главные моменты конечны, положительны,
  `λ1 + λ2 > λ3`. Файлы серии 1 с `invalid_shape` имеют `included=True`, но
  физически невалидны и в pooled/кривые не входят.
- **Основное окно** — первое окно с `included=True` и `valid_shape=True`.
  Кривые, pooled-фиты серий, корреляции и сводки по файлам используют его;
  все окна (включая исключённые и `invalid_shape`) есть в `windows_summary.csv`.
- **Без паспорта.** `acc` сырой, `gyro bias` — авто из `detect_flights`,
  повороты `C_i` и геометрия — из `fit_flights`; оси B = оси S0. Это
  отличается от старого отчёта (S0, acc из паспорта, ручные окна, repaired CSV).
- **Sliding:** `track_flight_inertia`, окно 0.2 с, `prior_weight=0.05`.
  **Smooth:** `track_flight_inertia_smooth`, B-сплайн с шагом узлов 0.10 с,
  `deviation_weight=0.02`, постоянный мировой момент `L0`.
- **Метрики `I(t)` по валидным кадрам:**
  `tensor_rms_rel = RMS(I−mean I)/RMS(I)`;
  `component_range_rel_max = max_c(max−min)/RMS(I)`;
  `principal_moment_rel = max_j range(λ_j)/mean(λ)`;
  `shape_rate_rel_per_s = RMS(||dI/dt||_F)/RMS(||I||_F)`;
  `principal_slope_rel_max_per_s` — максимальный относительный наклон `λ_j(t)`;
  `world_momentum_rel_std = std(||R I ω||)/mean(||R I ω||)`;
  `axes_*_deg` — углы между собственными векторами (`arccos|dot|`, 0–90°);
  `box_side_rel_range_max` — максимальный относительный размах стороны бокса
  единичного объёма (аналог `max_box_side_rel` smooth).
- **Пики `I(t)` и `|ω|`:** в `track_metrics` добавлен блок `peaks` (при
  плоском развороте — ключи `<method>_peaks_*`):
  `omega {max, t_s, t_norm}`; `principal[3]` и `diag[6]`, `box[3]` —
  `{min, t_min_s, t_min_norm, max, t_max_s, t_max_norm}`;
  `tensor_deviation {max, max_rel, t_s, t_norm}` — максимум нормы
  `||I(t) − mean I||_F`; `rate {max, max_rel_per_s, t_s, t_norm}` — максимум
  `||dI/dt||_F` (конечные разности по соседним валидным кадрам, время —
  середина интервала). Всё считается по валидным кадрам; `t = 0` — первый
  отсчёт окна (`track.t[0]`), `t_norm = t_s / duration ∈ [0, 1]`;
  `max_rel`/`max_rel_per_s` нормированы на `RMS(||I||_F)`. Пики
  агрегируются по файлам серии (mean/std/min/max/median) в `results.json`.
- **Покадровые следы (`traces/*.npz`)** сохраняются для основного валидного
  окна каждого файла и каждого метода (`body.experiment.series.track_trace`):
  `t_s` (от начала окна), `t_abs_s` (шкала записи), `inertia (N,3,3)`,
  `inertia_valid`, `principal_moments (N,3)`, `box_sides (N,3)`,
  `ratios (N,3)`, `omega_body (N,3)`, `omega_norm`, `residual`, `condition`,
  `valid`. Пути перечислены в `trace_files` записи файла и в `outputs.traces_dir`.
- **Кривые** интерполируются линейно на 101 точку нормированного времени
  окна `[0, 1]`; для серии считаются mean и std (ddof=1) по файлам.
- **Статистика:** дельты средних к серии 1, Pearson/Spearman с номинальной
  массой, Kruskal–Wallis/ANOVA по 5 сериям, попарные Mann–Whitney U/Welch t
  остаются в `results.json` и CSV, но в `report.md` не выводятся. Выборки
  малы (5–9 файлов на серию), p-значения не скорректированы на
  множественность — это описательный анализ.

## Ограничения

- Только форма `I/tr I`; стороны бокса пропорциональные, единичного объёма,
  в осях B, не метры.
- Номинальные массы не измерены; `acc` не откалиброван без паспорта.
- Автопоиск окон эвристический; расхождения со старым ручным отбором
  сохранены в `results.json` (`comparisons.old_report_files`), файлы 111 и
  118 формально валидны, но далеки от кластера серии 1. В `report.md` это
  не выводится.
- Smooth предполагает постоянный `L0` и гладкое изменение формы; для
  сыпучего наполнителя это эффективная мера нестационарности. Углы осей при
  близких `λ` вырождены.
- При нескольких валидных включённых окнах в файле кривые/pooled берут
  первое; остальные смотрите в `windows_summary.csv`.
