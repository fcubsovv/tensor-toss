"""Пример: CSV host --csv -> форма I_C, ЦМ, положения датчиков, диагностика.

Запуск:
    PYTHONPATH=. python3 body/examples/from_csv.py capture.csv
"""
from __future__ import annotations

import sys

import numpy as np

from body import fit_flights, load_host_csv


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 body/examples/from_csv.py capture.csv")
    fit = fit_flights(load_host_csv(sys.argv[1]))
    print("Главные моменты (tr=1):", np.round(fit.body.principal().moments, 4))
    print("ЦМ в B, м:", np.round(fit.body.cm, 4))
    print("Датчики в B, м:\n", np.round(fit.body.sensors.positions, 4))
    print("Диагностика:", fit.diagnostics)


if __name__ == "__main__":
    main()
