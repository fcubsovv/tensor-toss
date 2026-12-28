#!/usr/bin/env python3
"""Собрать готовые JSON-артефакты демо-меню в reports/A/demo/.

Запуск из корня репозитория:
    python3 scripts/build_demo.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "host"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tensor_toss.experiment.demo_report import build_pendulum_report
from tensor_toss.experiment.importer import import_recording
from tensor_toss.experiment.replay_report import build_replay_report
from tensor_toss.experiment.reporting import write_json_atomic

PASSPORT = ROOT / "reports/A/passport/passport.json"
DETAILS = ROOT / "reports/A/passport/details.json"
OUT_DIR = ROOT / "reports/A/demo"

THROWS = (
    {
        "tag": "t1",
        "file": "throw_001.json",
        "bin": "measurements/A/throw_001.bin",
        "title": "T1 · throw_001.bin — весь поток, автоокна",
        "description": "T1 целиком (30 с): авто-поиск окон и общая форма",
    },
    {
        "tag": "t2",
        "file": "throw_002.json",
        "bin": "measurements/A/throw_002.bin",
        "title": "T2 · throw_002.bin — весь поток, автоокна",
        "description": "T2 целиком (30 с): авто-поиск окон и общая форма",
    },
    {
        "tag": "s1",
        "file": "series_1_throw_115.json",
        "bin": "measurements/A/series/throw_115.bin",
        "title": "Серия 1 (93 г) · throw_115.bin",
        "description": "Серия 1, пустой контейнер 93 г",
    },
    {
        "tag": "s2",
        "file": "series_2_throw_202.json",
        "bin": "measurements/A/series/throw_202.bin",
        "title": "Серия 2 (123 г) · throw_202.bin",
        "description": "Серия 2, +30 г бобов (123 г)",
    },
    {
        "tag": "s3",
        "file": "series_3_throw_305.json",
        "bin": "measurements/A/series/throw_305.bin",
        "title": "Серия 3 (213 г) · throw_305.bin",
        "description": "Серия 3, +120 г (213 г)",
    },
    {
        "tag": "s4",
        "file": "series_4_throw_404.json",
        "bin": "measurements/A/series/throw_404.bin",
        "title": "Серия 4 (303 г) · throw_404.bin",
        "description": "Серия 4, +210 г (303 г)",
    },
    {
        "tag": "s5",
        "file": "series_5_throw_501.json",
        "bin": "measurements/A/series/throw_501.bin",
        "title": "Серия 5 (446 г) · throw_501.bin",
        "description": "Серия 5, +353 г риса/бобов (446 г), самая воспроизводимая",
    },
)

PENDULUMS = (
    {
        "tag": "p1",
        "file": "pendulum_161mm.json",
        "csv": "measurements/A/pendulum_161mm.csv",
        "label": "pendulum_161mm",
        "title": "Маятник 1 · pendulum_161mm",
        "description": "Маятник 1: график ω(t), d, I_C, λ",
    },
    {
        "tag": "p2",
        "file": "pendulum_2_160mm.json",
        "csv": "measurements/A/pendulum_2_160mm.csv",
        "label": "pendulum_2_160mm",
        "title": "Маятник 2 · pendulum_2_160mm",
        "description": "Маятник 2: график ω(t), d, I_C, λ",
    },
)


def write_compact(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vpv_demo_") as tmp:
        tmp_root = Path(tmp)
        for index, item in enumerate(THROWS):
            source = ROOT / item["bin"]
            session_root = tmp_root / f"throw_{index}"
            imported = import_recording(
                source,
                reports_dir=str(session_root),
                body_id="A",
                source_kind="file",
            )
            raw_csv = imported.session_dir / "raw.csv"
            report, _ = build_replay_report(raw_csv, passport_path=PASSPORT)
            report["title"] = item["title"]
            report["demo"] = {
                "tag": item["tag"],
                "description": item["description"],
                "source_bin": item["bin"],
                "kind": "replay",
            }
            target = OUT_DIR / item["file"]
            write_compact(target, report)
            print(
                f"{item['tag']}: {target.relative_to(ROOT)} "
                f"({len(report['windows'])} окон, "
                f"{target.stat().st_size / 1024:.0f} КиБ)"
            )

    for item in PENDULUMS:
        report = build_pendulum_report(
            ROOT / item["csv"], PASSPORT, DETAILS, label=item["label"],
        )
        report["title"] = item["title"]
        report["demo"] = {
            "tag": item["tag"],
            "description": item["description"],
            "source_bin": item["csv"],
            "kind": "pendulum",
        }
        target = OUT_DIR / item["file"]
        write_compact(target, report)
        print(
            f"{item['tag']}: {target.relative_to(ROOT)} "
            f"({target.stat().st_size / 1024:.0f} КиБ)"
        )

    index = {
        "schema": "vpv.demo_index.v1",
        "title": "VPV · демонстрация экспериментальных результатов",
        "items": [
            {
                "tag": item["tag"],
                "kind": "replay",
                "title": item["title"],
                "description": item["description"],
                "file": item["file"],
            }
            for item in THROWS
        ] + [
            {
                "tag": item["tag"],
                "kind": "pendulum",
                "title": item["title"],
                "description": item["description"],
                "file": item["file"],
            }
            for item in PENDULUMS
        ] + [
            {
                "tag": "passport",
                "kind": "passport",
                "title": "Паспорт тела A — итоговые результаты",
                "description": "Масса, форма и абсолютный тензор, маятники, валидация",
                "file": "../passport/passport.json",
            },
        ],
    }
    write_json_atomic(OUT_DIR / "index.json", index)
    print(f"index: {(OUT_DIR / 'index.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
