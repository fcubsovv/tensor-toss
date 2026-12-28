# Отчёты

- `A/passport/` — итоговый паспорт базового тела A (94 г, 2 IMU):
  - `report.md` — человекочитаемый отчёт с методикой и бюджетом ошибок;
  - `passport.json` — машинный паспорт `vpv.body_passport.v1`;
  - `details.json` — промежуточные числа, чувствительности и SHA-256 исходников;
  - `windows_throw_001.json`, `windows_throw_002.json` — разметка окон для
    `--analyze-windows`;
  - `windows_config.json` — объединённая разметка T1+T2 для справки.
- `A/demo/` — готовые JSON для `./demo.sh`: полные автореплеи T1/T2,
  по одному броску серий 1–5, 2D-графики двух маятников и `index.json`;
  пересобираются `python3 scripts/build_demo.py`.
- `A/throw_series_report.md` — сводный отчёт по 41 записи серий 1–5.

Сессии вида `reports/<body_id>/<YYYYMMDD_HHMMSS>/` создаются GUI, `--import`
и `--flash-get`; они не коммитятся (см. `.gitignore`), а исходные измерения
лежат в [`../measurements/`](../measurements/).
