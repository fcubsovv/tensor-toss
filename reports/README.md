# Отчёты

- `A/passport/` — итоговый паспорт базового тела A (94 г, 2 IMU):
  - `report.md` — человекочитаемый отчёт с методикой и бюджетом ошибок;
  - `passport.json` — машинный паспорт `vpv.body_passport.v1`;
  - `details.json` — промежуточные числа, чувствительности и SHA-256 исходников;
  - `windows_throw_001.json`, `windows_throw_002.json` — разметка окон для
    `--analyze-windows`;
  - `windows_config.json` — объединённая разметка T1+T2 для справки.

Сессии вида `reports/<body_id>/<YYYYMMDD_HHMMSS>/` создаются GUI, `--import`
и `--flash-get`; они не коммитятся (см. `.gitignore`), а исходные измерения
лежат в [`../measurements/`](../measurements/).
