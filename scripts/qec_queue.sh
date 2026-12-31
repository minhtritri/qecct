#!/usr/bin/env bash
# Điều khiển queue chạy nền; không cần nhớ đường dẫn experiment mới nhất.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
ACTION="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
EXPERIMENT_ROOT="$PROJECT_ROOT/Final_Results_QECCT/experiments"
if [[ $# -gt 0 && "$1" != --* ]]; then
    RUN_DIR="$1"
    shift
elif [[ "$ACTION" == start ]]; then
    RUN_DIR="$EXPERIMENT_ROOT/$(date +%Y%m%d_%H%M%S)"
elif [[ -f "$EXPERIMENT_ROOT/LATEST" ]]; then
    RUN_DIR="$(cat "$EXPERIMENT_ROOT/LATEST")"
else
    echo 'Chưa có queue. Chạy: bash scripts/qec_queue.sh start'
    exit 1
fi
PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo 'Cần cài môi trường trước: uv sync --extra ml'
    exit 1
fi
if [[ "$ACTION" == start || "$ACTION" == resume ]]; then
    mkdir -p "$RUN_DIR"
    RUN_DIR="$(cd "$RUN_DIR" && pwd)"
    mkdir -p "$EXPERIMENT_ROOT"
    printf '%s\n' "$RUN_DIR" > "$EXPERIMENT_ROOT/LATEST"
    COMMAND=("$PYTHON" "$PROJECT_ROOT/scripts/run_qec_experiments.py" "$ACTION" --output-dir "$RUN_DIR" "$@")
    # Giữ máy thức khi queue chạy; màn hình vẫn được phép tắt.
    if [[ -x /usr/bin/caffeinate ]]; then
        COMMAND=(/usr/bin/caffeinate -i "${COMMAND[@]}")
    fi
    # Tách process group để queue vẫn sống khi terminal/phiên khởi động đóng.
    "$PYTHON" - "$RUN_DIR/launcher.log" "${COMMAND[@]}" <<'PY'
import subprocess
import sys
with open(sys.argv[1], 'ab') as log:
    child = subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
print(f'Đã khởi chạy nền, PID launcher: {child.pid}')
PY
    echo "Experiment: $RUN_DIR"
    echo 'Xem tiến độ: bash scripts/qec_queue.sh status'
else
    "$PYTHON" "$PROJECT_ROOT/scripts/run_qec_experiments.py" "$ACTION" --output-dir "$RUN_DIR" "$@"
fi
