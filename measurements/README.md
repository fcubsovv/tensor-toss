# Измерения

Здесь лежат только исходные записи, использованные в паспорте тела A
(масса 94 г, два датчика S0+S1).

| Файл | Что это | Где используется |
|---|---|---|
| `A/throw_001.bin` | серия бросков T1, поток START/DATA/STOP из flash | 13 окон свободного полёта |
| `A/throw_002.bin` | серия бросков T2, поток START/DATA/STOP из flash | 12 окон свободного полёта (T2_04 исключено) |
| `A/pendulum_161mm.csv` | маятник, ось 1 | `ω0`, ось и масштаб |
| `A/pendulum_2_160mm.csv` | маятник, ось 2 | `ω0`, ось и масштаб |
| `A/series/throw_101.bin` … `A/series/throw_507.bin` | 41 запись серий `throw_1**` … `throw_5**` | анализ формы в [`../reports/A/throw_series_report.md`](../reports/A/throw_series_report.md) |
| `reference/throw2.csv` | старая независимая запись бросков | сверка формы и геометрии |

Числа `161` и `160` мм в именах маятников — только исходные имена файлов:
в паспорте плечо `d` найдено кинематически по акселерометрам.

## Воспроизведение

Из `.bin` можно заново получить сессию с `raw.csv` (сессия создаётся в
`reports/A/<timestamp>/`):

```bash
PYTHONPATH=host:. python3 -m tensor_toss --import measurements/A/throw_001.bin --body-id A
PYTHONPATH=host:. python3 -m tensor_toss --import measurements/A/throw_002.bin --body-id A
```

Разметка окон и результаты — в [`../reports/A/passport/`](../reports/A/passport/),
методика — в [`../reports/A/passport/report.md`](../reports/A/passport/report.md).

```bash
# окна одного броска (CSV — из шага --import выше)
PYTHONPATH=host:. python3 -m tensor_toss --analyze-windows \
  reports/A/<timestamp>/raw.csv \
  --windows-config reports/A/passport/windows_throw_001.json \
  --out-dir /tmp/throw_001_analysis

# независимая сверка по старой записи
PYTHONPATH=host:. python3 -m tensor_toss --analyze-windows \
  measurements/reference/throw2.csv \
  --windows-config templates/window_config.json \
  --out-dir /tmp/throw2_analysis
```
