#!/usr/bin/env bash
# Демонстрационное меню VPV: готовые replay/pendulum/passport JSON.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DEMO_DIR="reports/A/demo"
PASSPORT_JSON="reports/A/passport/passport.json"

usage() {
    cat <<'EOF'
Использование:
  ./demo.sh              интерактивное меню (dialog; fallback — текстовое)
  ./demo.sh --open TAG   открыть один отчёт: t1 t2 s1 s2 s3 s4 s5 p1 p2 passport
  ./demo.sh --list       показать список отчётов и пути JSON
  ./demo.sh --check      проверить наличие и парсинг всех артефактов
  ./demo.sh --build      пересобрать reports/A/demo/ скриптом scripts/build_demo.py
  ./demo.sh --help       эта справка

Для окон просмотра нужен графический дисплей (Tkinter).
EOF
}

item_file() {
    case "$1" in
        t1) echo "$DEMO_DIR/throw_001.json" ;;
        t2) echo "$DEMO_DIR/throw_002.json" ;;
        s1) echo "$DEMO_DIR/series_1_throw_115.json" ;;
        s2) echo "$DEMO_DIR/series_2_throw_202.json" ;;
        s3) echo "$DEMO_DIR/series_3_throw_305.json" ;;
        s4) echo "$DEMO_DIR/series_4_throw_404.json" ;;
        s5) echo "$DEMO_DIR/series_5_throw_501.json" ;;
        p1) echo "$DEMO_DIR/pendulum_161mm.json" ;;
        p2) echo "$DEMO_DIR/pendulum_2_160mm.json" ;;
        passport) echo "$PASSPORT_JSON" ;;
        *) return 1 ;;
    esac
}

item_title() {
    case "$1" in
        t1) echo "T1 · throw_001.bin — весь поток (автоокна)" ;;
        t2) echo "T2 · throw_002.bin — весь поток (автоокна)" ;;
        s1) echo "Серия 1 (93 г) · throw_115.bin" ;;
        s2) echo "Серия 2 (123 г) · throw_202.bin" ;;
        s3) echo "Серия 3 (213 г) · throw_305.bin" ;;
        s4) echo "Серия 4 (303 г) · throw_404.bin" ;;
        s5) echo "Серия 5 (446 г) · throw_501.bin" ;;
        p1) echo "Маятник 1 · pendulum_161mm (график + результаты)" ;;
        p2) echo "Маятник 2 · pendulum_2_160mm (график + результаты)" ;;
        passport) echo "Паспорт тела A — все итоговые результаты" ;;
        *) return 1 ;;
    esac
}

list_items() {
    local tag
    for tag in t1 t2 s1 s2 s3 s4 s5 p1 p2 passport; do
        printf '%-9s %-48s %s\n' "$tag" "$(item_title "$tag")" "$(item_file "$tag")"
    done
}

open_tag() {
    local tag="$1"
    local path
    path="$(item_file "$tag")" || {
        echo "error: unknown demo tag: $tag" >&2
        return 2
    }
    if [[ ! -f "$path" ]]; then
        echo "error: missing artifact $path (run ./demo.sh --build)" >&2
        return 1
    fi
    if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
        echo "error: нет графического дисплея (DISPLAY/WAYLAND_DISPLAY)" >&2
        return 1
    fi
    PYTHONPATH="$ROOT/host:$ROOT" python3 -m tensor_toss --view "$ROOT/$path"
}

check_items() {
    local tag path missing=0
    for tag in t1 t2 s1 s2 s3 s4 s5 p1 p2 passport; do
        path="$(item_file "$tag")"
        if [[ ! -f "$ROOT/$path" ]]; then
            echo "MISSING $tag $path" >&2
            missing=1
        fi
    done
    if [[ "$missing" -ne 0 ]]; then
        return 1
    fi
    PYTHONPATH="$ROOT/host:$ROOT" python3 - "$ROOT" <<'PY'
import sys
from pathlib import Path
from tensor_toss.ui.report_view import load_view_report

root = Path(sys.argv[1])
items = {
    "t1": "reports/A/demo/throw_001.json",
    "t2": "reports/A/demo/throw_002.json",
    "s1": "reports/A/demo/series_1_throw_115.json",
    "s2": "reports/A/demo/series_2_throw_202.json",
    "s3": "reports/A/demo/series_3_throw_305.json",
    "s4": "reports/A/demo/series_4_throw_404.json",
    "s5": "reports/A/demo/series_5_throw_501.json",
    "p1": "reports/A/demo/pendulum_161mm.json",
    "p2": "reports/A/demo/pendulum_2_160mm.json",
    "passport": "reports/A/passport/passport.json",
}
for tag, rel in items.items():
    report = load_view_report(root / rel)
    print(f"OK {tag:8s} {report.get('schema')}  {rel}")
PY
}

interactive_menu() {
    if ! command -v dialog >/dev/null 2>&1; then
        echo "dialog не найден — текстовое меню (0 — выход):"
        local PS3="Выбор: "
        local choice
        select choice in \
            "T1 · throw_001.bin (весь поток)" \
            "T2 · throw_002.bin (весь поток)" \
            "Серия 1 · throw_115.bin" \
            "Серия 2 · throw_202.bin" \
            "Серия 3 · throw_305.bin" \
            "Серия 4 · throw_404.bin" \
            "Серия 5 · throw_501.bin" \
            "Маятник 1 · pendulum_161mm" \
            "Маятник 2 · pendulum_2_160mm" \
            "Паспорт тела A"
        do
            [[ -z "$choice" ]] && break
            case "$REPLY" in
                1) open_tag t1 ;;
                2) open_tag t2 ;;
                3) open_tag s1 ;;
                4) open_tag s2 ;;
                5) open_tag s3 ;;
                6) open_tag s4 ;;
                7) open_tag s5 ;;
                8) open_tag p1 ;;
                9) open_tag p2 ;;
                10) open_tag passport ;;
                *) break ;;
            esac
        done
        return
    fi

    local choice err
    err="$(mktemp)"
    trap 'rm -f "$err"' RETURN
    while true; do
        if ! choice=$(dialog --stdout \
            --title "VPV · демонстрация результатов" \
            --backtitle "VPV · паспорт твёрдого тела, свободный полёт и маятники" \
            --cancel-label "Выход" \
            --menu "\nВыберите отчёт для просмотра (Tk-окно откроется поверх терминала):" \
            24 96 12 \
            t1 "$(item_title t1)" \
            t2 "$(item_title t2)" \
            s1 "$(item_title s1)" \
            s2 "$(item_title s2)" \
            s3 "$(item_title s3)" \
            s4 "$(item_title s4)" \
            s5 "$(item_title s5)" \
            p1 "$(item_title p1)" \
            p2 "$(item_title p2)" \
            passport "$(item_title passport)"); then
            break
        fi
        if ! open_tag "$choice" 2>"$err"; then
            local message
            message="$(cat "$err" 2>/dev/null || true)"
            [[ -z "$message" ]] && message="Не удалось открыть отчёт $choice"
            dialog --title "Ошибка" --msgbox "$message" 14 84 || true
        fi
    done
}

command="${1:-}"
case "$command" in
    "")
        interactive_menu
        ;;
    --open)
        [[ $# -eq 2 ]] || { usage >&2; exit 2; }
        open_tag "$2"
        ;;
    --list)
        list_items
        ;;
    --check)
        check_items
        ;;
    --build)
        PYTHONPATH="$ROOT/host:$ROOT" python3 "$ROOT/scripts/build_demo.py"
        ;;
    --help|-h)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
