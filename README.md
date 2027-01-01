# Quantum Error Correction (QEC) — Multi-Stabilizer Neural Decoder Benchmark

Hệ thống huấn luyện, đánh giá và so sánh công bằng các kiến trúc **Neural Decoder** (**QECCT Transformer**, **ECC_GNN**, **ECC_RNN**) với các bộ giải mã cổ điển chuẩn (**MWPM** và **BP-OSD**) trên **4 họ mã Stabilizer** có cấu trúc Tanner graph khác biệt:

1. **Toric Code (`toric`)**: $L=4$ `[[32, 2, 4]]`, $L=6$ `[[72, 2, 6]]` — lưới 2D biên tuần hoàn, check weight 4.
2. **Rotated Surface Code (`surface`)**: $d=3$ `[[9, 1, 3]]`, $d=5$ `[[25, 1, 5]]`, $d=7$ `[[49, 1, 7]]` — lưới 2D biên mở, check weight 2 & 4.
3. **Triangular 6.6.6 Color Code (`color`)**: $d=3$ `[[7, 1, 3]]` (Steane), $d=5$ `[[19, 1, 5]]`, $d=7$ `[[37, 1, 7]]` — self-dual CSS hypergraph, check weight 4 & 6, mỗi qubit nối tới 3 checks.
4. **Bivariate Bicycle qLDPC (`bb`)**: `[[18, 4, 4]]`, `[[36, 4, 4]]`, `[[72, 12, 6]]`, `[[90, 8, 10]]`, `[[108, 8, 10]]`, `[[144, 12, 12]]` (Bravyi et al., Nature 2024) — non-local, check weight 6, độ bậc qubit 3.

> **Lưu ý kỹ thuật quan trọng:** Dự án đã phát hiện và khắc phục lỗi dấu $(-1)^w$ trong hàm mất mát logic `diff_GF2_mul` của mã nguồn QECCT gốc (AAAI 2024) tại `vendor/dqec_paper/Main.py` (`bin_fun(-z_pred)` → `bin_fun(z_pred)`), vốn tự triệt tiêu trên các mã trọng số chẵn nhưng gây đảo ngược dự đoán logic trên mọi mã khoảng cách lẻ (`surface d=3,5`, `color d=3,5`).

---

## 1. Cấu trúc thư mục dự án

```text
QEC/
├── vendor/dqec_paper/
│   ├── Codes.py                 # Code Registry cho 4 họ mã (toric, surface, color, bb) + đại số GF(2)
│   ├── Main.py                  # Pipeline huấn luyện chung (CPU / Apple MPS / CUDA) + pause/resume
│   ├── Model.py                 # Kiến trúc QECCT Transformer (AAAI 2024)
│   ├── Model_GNN.py             # Kiến trúc ECC_GNN (message-passing trên Tanner graph bằng GRUCell)
│   ├── Model_RNN.py             # Kiến trúc ECC_RNN (GRU 6 tầng tuần tự)
│   └── Model_T_measurements.py  # QECCT mở rộng cho nhiều vòng đo syndrome
├── scripts/
│   ├── qec_benchmark.py         # Bộ đánh giá thống nhất (Neural + MWPM + BP-OSD), report & compare-codes
│   ├── qec_queue.sh             # Quản lý hàng đợi thực nghiệm có pause/resume trên macOS
│   ├── check_qec_resume.py      # Kiểm thử tự động cơ chế pause/resume
│   └── 01_qubit_states.py ... 08_train_neural_decoder.py  # Chuỗi bài học cơ bản Surface d=3 + MLP
├── notebooks/
│   └── colab_multi_stabilizer.ipynb  # Notebook chạy trọn bộ 27 lượt train + eval trên Colab GPU (VS Code)
├── src/qec_lab/                 # Thư viện mô phỏng qubit, stabilizer, rotated surface d=3 và SyndromeMLP
├── pyproject.toml               # Khai báo phụ thuộc dự án (ml, bposd)
└── README.md                    # Tài liệu hướng dẫn tái lập (file này)
```

---

## 2. Yêu cầu hệ thống & Cài đặt môi trường

- **Python:** `>= 3.10` (khuyến nghị `3.10` – `3.12`)
- **Phần cứng:** Hỗ trợ đầy đủ **CPU**, **Apple Silicon (MPS)** và **NVIDIA GPU (CUDA)**.

### Cách A — Cài đặt bằng `uv` (khuyên dùng)

```bash
git clone https://github.com/minhtritri/qecct.git
cd qecct

# Cài đặt đầy đủ PyTorch, NumPy, SciPy, PyMatching, Matplotlib và LDPC (BP-OSD)
uv sync --extra ml --extra bposd
```

*(Nếu chỉ cần chạy phần cơ bản không dùng BP-OSD, chạy `uv sync --extra ml`.)*

### Cách B — Cài đặt bằng `pip` chuẩn

```bash
git clone https://github.com/minhtritri/qecct.git
cd qecct

python3 -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[ml,bposd]"
```

### Kiểm tra cài đặt (bắt buộc chạy trước tiên)

Lệnh sau kiểm chứng toàn bộ điều kiện giao hoán đại số $H_X H_Z^T = 0$, $H_Z L_X^T = 0$, $H_X L_Z^T = 0$, $L_X L_Z^T = I_k \pmod 2$ cho tất cả các họ mã và xác nhận MWPM / BP-OSD hoạt động đúng:

```bash
python vendor/dqec_paper/Codes.py
python scripts/qec_benchmark.py verify
```

Kết quả mong đợi ở dòng cuối:
```text
Đã kiểm chứng thành công 9 mã stabilizer (Toric, Surface, Color, BB qLDPC), MWPM, và Wilson CI.
```

---

## 3. Cách 1: Chạy trọn bộ thực nghiệm trên Google Colab GPU (từ VS Code hoặc trình duyệt)

Đây là cách nhanh nhất để tái lập toàn bộ 9 cấu hình mã × 3 kiến trúc neural (27 lượt huấn luyện) + đánh giá MWPM & BP-OSD:

1. Mở tệp `notebooks/colab_multi_stabilizer.ipynb` bằng **VS Code** (đã cài extension **Google Colab**) hoặc tải lên Google Colab trên trình duyệt.
2. Chọn Kernel/Runtime có **GPU** (T4, L4 hoặc A100).
3. Chạy lần lượt các cell từ **Cell 1 → Cell 7**:
   - **Cell 1:** Kiểm tra CUDA GPU và gắn Google Drive tại `/content/drive/MyDrive/QEC_MultiStabilizer/results` để lưu checkpoint bền vững.
   - **Cell 2:** Cài `pymatching`, `ldpc`, `matplotlib`, `scipy` và tự động `git clone` / `git pull` mã nguồn mới nhất từ GitHub.
   - **Cell 3:** Chạy `Codes.py` và `qec_benchmark.py verify`.
   - **Cell 4:** Khai báo ma trận 9 cấu hình mã, 3 kiến trúc (`gnn`, `transformer`, `rnn`), số bước train và số mẫu eval.
   - **Cell 5:** Huấn luyện hàng loạt trên `--device cuda`. **An toàn khi ngắt phiên:** model đã có `evaluation_final.csv` tự động `[SKIP]`, model đang dở có `last_checkpoint.pt` tự động `[RESUME]`.
   - **Cell 6:** Đánh giá chung trên cùng tập mẫu lỗi (`eval_seed = 20261030`) với `--baselines auto` (tự động chạy `MWPM` cho `toric`/`surface` và `BP_OSD` cho cả 4 họ mã) và tạo báo cáo riêng từng mã.
   - **Cell 7:** Gọi `qec_benchmark.py compare-codes` tổng hợp bảng `cross_code_report.md` và biểu đồ `cross_code_LER.png` ngay trong notebook.

---

## 4. Cách 2: Chạy tái lập từng bước trên máy cục bộ (Local CLI)

Đặt `--device` là `cuda` (NVIDIA GPU), `mps` (Mac Apple Silicon), `cpu`, hoặc `auto`.

### Bước 1 — Huấn luyện mô hình (`vendor/dqec_paper/Main.py`)

Cú pháp tổng quát:
```bash
python vendor/dqec_paper/Main.py \
  --architecture <gnn|transformer|rnn> \
  --code_type <toric|surface|color|bb> \
  --code_L <kích_thước> \
  --noise_type <independent|depolarization> \
  --device auto \
  --seed 42 \
  --steps 60000 \
  --steps-per-epoch 5000 \
  --batch_size 128 \
  --output-dir runs/<tên_thí_nghiệm>
```

Ví dụ chạy nhanh cho từng họ mã:
```bash
# 1. Rotated Surface Code d=3 ([[9,1,3]]), GNN
python vendor/dqec_paper/Main.py --architecture gnn --code_type surface --code_L 3 --steps 40000 --device auto --output-dir runs/surface3_gnn

# 2. Triangular Color Code d=5 ([[19,1,5]]), Transformer
python vendor/dqec_paper/Main.py --architecture transformer --code_type color --code_L 5 --steps 60000 --device auto --output-dir runs/color5_transformer

# 3. Bivariate Bicycle qLDPC [[72,12,6]], GNN
python vendor/dqec_paper/Main.py --architecture gnn --code_type bb --code_L 72 --steps 100000 --device auto --output-dir runs/bb72_gnn

# 4. Toric Code L=4 dưới nhiễu Depolarizing (giải đồng thời X+Z stabilizer)
python vendor/dqec_paper/Main.py --architecture transformer --code_type toric --code_L 4 --noise_type depolarization --steps 80000 --device auto --output-dir runs/toric4_dep_transformer
```

Tiếp tục huấn luyện nếu bị gián đoạn (`--resume`):
```bash
python vendor/dqec_paper/Main.py \
  --architecture gnn --code_type bb --code_L 72 --steps 100000 --device auto \
  --output-dir runs/bb72_gnn \
  --resume runs/bb72_gnn/last_checkpoint.pt
```

### Bước 2 — Đánh giá chung với MWPM & BP-OSD (`scripts/qec_benchmark.py evaluate`)

```bash
python scripts/qec_benchmark.py evaluate \
  --code-type surface --code-L 3 --noise-type independent \
  --baselines auto \
  --checkpoint gnn_seed42=runs/surface3_gnn/best_checkpoint.pt \
  --samples-per-p 20000 --p-count 18 --device auto \
  --output-dir runs/surface3_eval
```

*(Có thể bỏ `--checkpoint` để đánh giá riêng các baseline cổ điển `MWPM` / `BP_OSD`.)*

### Bước 3 — Xuất báo cáo đơn mã và so sánh liên mã (`report` & `compare-codes`)

```bash
# Báo cáo và biểu đồ cho 1 cấu hình mã (LER.png, syndrome_mismatch.png, training_curves.png, report.md)
python scripts/qec_benchmark.py report \
  --evaluations runs/surface3_eval \
  --output-dir runs/surface3_report

# Tổng hợp so sánh chéo nhiều họ mã (cross_code_report.md, cross_code_summary.csv, cross_code_LER.png)
python scripts/qec_benchmark.py compare-codes \
  --reports runs/surface3_report runs/color5_report runs/bb72_report \
  --output-dir runs/cross_code_comparison
```

---

## 5. Bảng kết quả tham chiếu (Mean LER % trên 18 mức $p$, 20.000 mẫu/mức $p$)

| Cấu hình mã Stabilizer | BP-OSD | MWPM | ECC_GNN | ECC_RNN | QECCT Transformer |
|---|---:|---:|---:|---:|---:|
| `surface (d=3, indep.)` | 13.84% | 13.84% | **13.84%** | 14.25% | 14.81% |
| `surface (d=5, indep.)` | **15.57%** | **15.57%** | 17.88% | 16.86% | 17.05% |
| `color (d=3, Steane)` | **14.78%** | N/A | **14.78%** | **14.78%** | **14.78%** |
| `color (d=5, indep.)` | **15.69%** | N/A | 17.39% | 17.47% | 17.46% |
| `bb ([[18,4,4]], indep.)` | **41.49%** | N/A | 45.93% | 46.17% | 46.05% |
| `bb ([[36,4,4]], indep.)` | **42.68%** | N/A | 49.06% | 49.81% | 49.26% |
| `bb ([[72,12,6]], indep.)` | **58.16%** | N/A | 63.92% | 67.60% | 62.60% |
| `toric (L=4, depol. X+Z)` | 34.12% | 35.27% | 25.93% | 27.90% | **25.78%** |
| `toric (L=6, indep.)` | **30.62%** | 31.57% | 34.09% | 34.27% | 33.06% |

*(Trên `toric L=4` nhiễu độc lập đánh giá sâu 2 seeds 42 & 43 với 100.000 mẫu/mức $p$: GNN `29.86%`, Transformer `30.00%`, RNN `30.11%`, MWPM `30.65%`.)*

---

## 6. Chuỗi bài thực hành cơ bản (Rotated Surface Code $d=3$ & `SyndromeMLP`)

Ngoài bộ benchmark chính, dự án giữ nguyên 8 script học từng bước từ qubit đến MLP decoder:

```bash
python scripts/01_qubit_states.py
python scripts/02_classical_repetition.py
python scripts/03_quantum_ancilla.py
python scripts/04_stabilizer_checks.py
python scripts/05_syndrome_ambiguity.py
python scripts/06_minimum_weight_decoder.py
python scripts/07_measure_ler.py
python scripts/08_train_neural_decoder.py --p 0.08 --shots-train 60000 --shots-test 20000
```
