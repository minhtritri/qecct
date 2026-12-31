#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

RNN_RUN_DIR="Final_Results_QECCT/rnn/toric/Code_L_4/noise_model_independent/repetition_1/20261028_215024"
RNN_LOG="$RNN_RUN_DIR/logging.txt"
READY_MARKER="Đã ghi các chỉ số đánh giá cuối vào evaluation_final.csv"

echo "Đang chờ RNN hoàn tất: $RNN_RUN_DIR"
while ! grep -Fq "$READY_MARKER" "$RNN_LOG"; do
    sleep 30
done

echo "RNN đã hoàn tất; tự khởi chạy GNN trên MPS."
export UV_CACHE_DIR="/private/tmp/qec-uv-cache"

set +e
uv run --extra ml python vendor/dqec_paper/Main.py \
    --architecture gnn \
    --device mps \
    --steps 100000 \
    --steps-per-epoch 5000 \
    --batch_size 128 \
    --test_batch_size 512 \
    --eval-samples 10000 \
    --workers 4 \
    --eval-every-epochs 5 \
    --code_L 4 \
    --noise_type independent \
    --repetitions 1
STATUS=$?
set -e

echo "Tiến trình GNN kết thúc với mã: $STATUS"
exit "$STATUS"
