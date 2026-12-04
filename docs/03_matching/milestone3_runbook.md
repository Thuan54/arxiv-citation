# Milestone 3 — Hướng dẫn chạy End-to-End Pipeline (Reference Matching)

Tài liệu hướng dẫn thực thi trọn vẹn **Milestone 3 (Reference Matching & Xuất bản Dataset Parquet lên Hugging Face)** bằng **100% học máy cổ điển (Classical ML)** — không dùng LLM, không dùng pretrained neural embeddings và không gọi API ngoài trong quá trình gán nhãn hoặc suy luận.

Mọi lệnh bên dưới được chạy từ **thư mục gốc của repository** (`arxiv-citation/`).

## 1. Điều kiện tiên quyết & Môi trường

### 1.1 Kiểm tra 6 tệp đầu vào từ Milestone 1 & Milestone 2

```bash
ls -lh \
  data/metadata/papers_table.jsonl \
  data/metadata/references_table.jsonl \
  data/metadata/s2_references.jsonl \
  data/processed/elements.jsonl \
  data/processed/hierarchy.jsonl \
  data/parsed/bibtex.jsonl
```

| Tệp đầu vào | Nguồn | Vai trò trong Milestone 3 |
| :--- | :---: | :--- |
| `data/metadata/papers_table.jsonl` | M1 | Xuất bảng `papers` và kiểm tra khóa ngoại (Phase 7) |
| `data/metadata/references_table.jsonl` | M1 | Tập ứng viên tham khảo có arXiv ID và bảng `references` |
| `data/metadata/s2_references.jsonl` | M1 | Bổ sung DOI / định danh Semantic Scholar cho ứng viên |
| `data/processed/elements.jsonl` | M2 | Trích ngữ cảnh câu trích dẫn cho `labeltool.py` và bảng `elements` |
| `data/processed/hierarchy.jsonl` | M2 | Xuất bảng `hierarchy` và kiểm tra khóa ngoại |
| `data/parsed/bibtex.jsonl` | M2 | Danh sách mục BibTeX chuẩn hóa (lưu ở `data/parsed/`, không phải `data/processed/`) |
| `data/parsed/bibtex_entries.jsonl` *(tùy chọn)* | M2 | Gắn chuỗi BibTeX thô để tính nhóm đặc trưng dự phòng (`raw_*`) |

### 1.2 Cài đặt thư viện Python

```bash
pip install numpy pandas pyarrow scikit-learn scipy lightgbm rapidfuzz matplotlib pytest huggingface_hub datasets
```

## 2. Tổng quan luồng chạy (Workflow chuẩn theo `matching.md`)

```text
M1 & M2 Tables (papers, references, s2_references, elements, hierarchy, parsed/bibtex)
        │
        ▼
Phase 1  (data.py)            ──► eligibility.json + preprocessed_{bibtex,references}.jsonl
        │
        ▼
Phase 2  (sampling.py)        ──► splits.json  (k=3: 15 manual + ~600 auto; valid/test = 3+3)
        │
        ▼
Phase 3  (autolabel + labeltool + KIỂM TRA NHÃN) ──► labels.jsonl
        │
        ▼
Phase 4  (features.py)        ──► pair_features.parquet (36 đặc trưng cặp không rò rỉ)
        │
        ▼
Phase 5  (models.py)          ──► B1/M3/M4 + Stage-1.5 Has-Match + M5 + KIỂM TRA NHÃN LẦN 2
        │
        ▼
Phase 6  (inspect_errors + evaluate) ──► Error cards, Bootstrap 95% CI & 4 biểu đồ PNG/SVG
        │
        ▼
Final Test (models.py --eval-test)   ──► CHẠY ĐÚNG 1 LẦN SAU KHI ĐÓNG BĂNG MÔ HÌNH
        │
        ▼
Phase 7  (publish.py)         ──► Xóa thư mục cũ -> Export 6 bảng Parquet -> Validate -> Push HF
```

**Thiết lập biến môi trường dùng chung** để tránh chạy nhầm giữa `splits.json` và `splits_auto.json` (chạy 1 lần đầu phiên terminal):

```bash
export SPLITS="data/matching/splits.json"
export LABELS="data/matching/labels.jsonl"
export HF_REPO="leezzy/arxiv-matching"
```

## 3. Hướng dẫn chạy từng giai đoạn

### Phase 1 — Kiểm tra làm sạch & Đánh giá tính hợp lệ dữ liệu

```bash
pytest tests/test_clean.py -v
python -m src.m3_matching.data \
  --bibtex data/parsed/bibtex.jsonl \
  --bibtex-entries data/parsed/bibtex_entries.jsonl \
  --references data/metadata/references_table.jsonl \
  --s2-references data/metadata/s2_references.jsonl \
  --out-dir data/matching
```

**Checkpoint:** `eligibility.json`, `preprocessed_bibtex.jsonl` và `preprocessed_references.jsonl` được tạo với `duplicate_bibtex_keys_dropped == 0` và `duplicate_reference_ids_dropped == 0`.

### Phase 2 — Chia tập Train / Valid / Test cấp bài báo (`splits.json`)

Với nhóm **3 thành viên ($k = 3$)** theo đúng `matching.md`:
- Tập thủ công: `15` bài ($5 \times 3$, mỗi bài $\ge 20$ mục).
- Tập tự động: `--auto-pct 0.15` (~`600` bài auto, đạt `12,2%` toàn corpus và `15,2%` tập đủ điều kiện — vượt chuẩn $\ge 10\%$ mà vẫn giữ số cặp ở mức ~1 triệu dòng để không tràn RAM).
- Chia tập: `valid = 6` (`3` thủ công + `3` tự động), `test = 6` (`3` thủ công + `3` tự động), `train = phần còn lại` (`~609` bài).

```bash
python -m src.m3_matching.sampling \
  --eligibility data/matching/eligibility.json \
  --members 3 \
  --manual-per-member 5 \
  --auto-pct 0.15 \
  --seed 42 \
  --out "$SPLITS"
```

*(Lưu ý: Không tăng `--auto-pct` quá cao như `0.70` trên máy 8–16 GB RAM vì tích Đề-các có thể vọt lên >4,5 triệu dòng và gây OOM ở Phase 5.)*

### Phase 3 — Gán nhãn tự động, Gán nhãn thủ công & Kiểm tra chất lượng nhãn

#### Bước 3A — Gán nhãn tự động (`auto_labels.jsonl`)

```bash
python -m src.m3_matching.autolabel \
  --splits "$SPLITS" \
  --bibtex data/matching/preprocessed_bibtex.jsonl \
  --references data/matching/preprocessed_references.jsonl \
  --out data/matching/auto_labels.jsonl
```

#### Bước 3B — Sinh bảng gán nhãn thủ công & điền nhãn

```bash
python -m src.m3_matching.labeltool sheets \
  --splits "$SPLITS" \
  --raw-bibtex data/parsed/bibtex.jsonl \
  --raw-references data/metadata/references_table.jsonl \
  --elements data/processed/elements.jsonl \
  --out-dir data/matching/labelling
```

Sau khi gán nhãn xong, chép toàn bộ 15 tệp CSV đã điền vào `data/matching/labelling/manual_sheets/` (xóa các tệp template rỗng trùng bài nếu có).

#### Bước 3C — BỘ LỆNH KIỂM TRA NHÃN ĐÃ ỔN CHƯA (Bắt buộc trước khi train)

**1. Kiểm tra lệch cột CSV & lỗi giá trị trong `manual_sheets/` (trước khi merge):**

```bash
python -c '
import csv
from pathlib import Path

bad_rows = 0
for p in sorted(Path("data/matching/labelling/manual_sheets").glob("*.csv")):
    rows = list(csv.reader(p.open(encoding="utf-8", newline="")))
    if not rows:
        continue
    ncols = len(rows[0])
    mismatched = [i + 1 for i, r in enumerate(rows[1:], 1) if any(c.strip() for c in r) and len(r) != ncols]
    if mismatched:
        print(f"[LỖI LỆCH CỘT] {p.name}: {len(mismatched)} dòng sai số cột (chuẩn={ncols}), ví dụ dòng {mismatched[:5]}")
        bad_rows += len(mismatched)
print("OK — Toàn bộ CSV đúng 22 cột!" if bad_rows == 0 else f"TỔNG CỘNG {bad_rows} DÒNG LỆCH CỘT -> Chạy fix_manual_sheets.py trước khi merge!")
'
```

Nếu phát hiện dòng lệch cột (21 hoặc 23 cột khiến `false` hoặc `hint_8` tràn vào `true_ref_arxiv_id`), chạy ngay:

```bash
python -m src.m3_matching.fix_manual_sheets.py --sheets-dir data/matching/labelling/manual_sheets
```

**2. Kiểm tra độ đồng thuận liên người gán nhãn (Cohen's $\kappa$, mục tiêu $\ge 0,90$):**

```bash
python -m src.m3_matching.labeltool kappa \
  --sheets-dir data/matching/labelling/manual_sheets \
  --double-csv data/matching/labelling/double_label/double_label_20pct.csv
```

**3. Hợp nhất nhãn thủ công + tự động thành `labels.jsonl`:**

```bash
python -m src.m3_matching.labeltool merge \
  --splits "$SPLITS" \
  --sheets-dir data/matching/labelling/manual_sheets \
  --auto-labels data/matching/auto_labels.jsonl \
  --out "$LABELS"
```

**4. Kiểm tra tỷ lệ nhãn hợp nhất trong `labels.jsonl` (đảm bảo không bài manual nào bị rỗng `0` match):**

```bash
python -c '
import json
from collections import Counter
from pathlib import Path

splits = json.loads(Path("data/matching/splits.json").read_text())
pub_to_split = splits["pub_to_split"]
manual_set = set(splits["manual_pool"])

tot_part, mat_part = Counter(), Counter()
tot_man, mat_man = Counter(), Counter()

for line in Path("data/matching/labels.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    aid = str(r["arxiv_id"])
    part = pub_to_split.get(aid, "unknown")
    is_mat = bool(r.get("true_ref_arxiv_id"))
    tot_part[part] += 1
    if is_mat:
        mat_part[part] += 1
    if aid in manual_set:
        tot_man[aid] += 1
        if is_mat:
            mat_man[aid] += 1

print("=== Tỷ lệ match theo phân hoạch ===")
for p in ("train", "valid", "test"):
    t, m = tot_part[p], mat_part[p]
    print(f"  {p:5s}: {m:5d} / {t:5d} ({(100*m/max(t,1)):5.2f}%)")

print("\n=== Kiểm tra 15 bài manual (phải >= 20 mục và > 0 match) ===")
zero_match = []
for aid in sorted(manual_set):
    t, m = tot_man[aid], mat_man[aid]
    flag = " <-- CẢNH BÁO!" if (t < 20 or m == 0) else ""
    print(f"  {aid} [{pub_to_split.get(aid):5s}]: {m:3d} / {t:3d} ({100*m/max(t,1):5.1f}%){flag}")
    if m == 0:
        zero_match.append(aid)

if zero_match:
    raise SystemExit(f"LỖI: {len(zero_match)} bài manual bị 0 match: {zero_match}")
print("\n[OK] Toàn bộ nhãn manual & auto đã merge đầy đủ!")
'
```

### Phase 4 — Trích xuất đặc trưng cặp (`pair_features.parquet`)

```bash
python -m src.m3_matching.features \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out data/matching/pair_features.parquet
```

Kiểm tra nhanh kích thước tập đặc trưng trước khi train (nên ở mức ~`800.000 – 1.500.000` dòng để chạy mượt trên máy 8–16 GB RAM):

```bash
python -c 'import pyarrow.parquet as pq; f=pq.ParquetFile("data/matching/pair_features.parquet"); print("rows:", f.metadata.num_rows, "cols:", f.metadata.num_columns)'
```

### Phase 5 — Huấn luyện mô hình & Kiểm tra nhãn lần 2 trên Valid

```bash
pytest tests/test_has_match_m5.py -v

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.m3_matching.models \
  --features data/matching/pair_features.parquet \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out-dir data/matching/models
```

**Bài kiểm tra vàng sau Phase 5** (xác nhận không rò rỉ cột và không bỏ sót nhãn thủ công trên Valid):

```bash
python -c '
import json
from pathlib import Path

r = json.loads(Path("data/matching/models/eval_report.json").read_text())
hm = r["has_match"]
best = hm["best_model"]
vm = hm["metrics"]["valid"][best]
missed = hm["suspected_missed_matches_valid"]["n_flagged_ge_min_prob"]

print("split_counts:", r["split_counts"])
print(f"Valid {best}: PR-AUC={vm[\"pr_auc\"]:.4f}, F1={vm[\"f1\"]:.4f}, ECE={vm[\"ece_10bin\"]:.4f}")
print("Valid M4/M5 MRR@5 (matchable):", r["valid_ladder"]["M4_lgbm_rank"]["mrr5_matchable"], "/", r["valid_ladder"]["M5_collective"]["mrr5_matchable"])
print("suspected_missed_matches_valid:", missed)
if missed > 0:
    print("[CẢNH BÁO] Có mục bị nghi bỏ sót nhãn trên Valid -> Chạy inspect_errors.py để rà lại trước khi --eval-test!")
'
```

**Ngưỡng đạt chuẩn trước khi đóng băng:**
- `suspected_missed_matches_valid == 0` (hoặc đã rà từng ca trong `suspected_missed_matches_readable.md` xác nhận đúng là `no-match`).
- `n_pair_features == 36` (không chứa cột rò rỉ `has_label`).
- `Valid` và `train_oof` có `positive_rate` tương đồng (~`35–42%`) và `ECE < 0,03`.

### Phase 6 — Phân tích lỗi, Bootstrap CI & Vẽ 4 biểu đồ Poster

```bash
python -m src.m3_matching.inspect_errors \
  --models-dir data/matching/models \
  --bibtex data/parsed/bibtex.jsonl \
  --references data/metadata/references_table.jsonl \
  --out-dir data/matching/analysis

python -m src.m3_matching.evaluate \
  --models-dir data/matching/models \
  --features data/matching/pair_features.parquet \
  --splits "$SPLITS" \
  --plots-dir data/matching/plots \
  --out-json data/matching/analysis/phase6_evaluation.json
```

*(Dùng thêm cờ `--skip-ablations` nếu chỉ muốn vẽ lại nhanh 4 biểu đồ mà không chạy lại ablation.)*

### Đóng băng & Đánh giá Held-Out Test (Chạy ĐÚNG 1 LẦN cuối)

> **Quy tắc bắt buộc:** Chỉ chạy lệnh này sau khi mọi đặc trưng, ngưỡng `t*` và siêu tham số `M5` đã cố định hoàn toàn. Không chỉnh sửa mô hình sau khi xem `test_ladder`.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.m3_matching.models \
  --features data/matching/pair_features.parquet \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out-dir data/matching/models \
  --eval-test
```

Sau khi có `test_ladder`, chạy lại `evaluate.py` 1 lần để đồng bộ `phase6_evaluation.json` và 4 biểu đồ PNG/SVG với `eval_report.json` cuối cùng.

### Phase 7 — Xuất 6 bảng Parquet, Kiểm tra & Upload lên Hugging Face

#### Bước 7.1 — Chạy unit test & Export sạch (xóa bản cũ trước)

```bash
pytest tests/test_publish.py -v

rm -rf data/hf_dataset
python -m src.m3_matching.publish \
  --out-dir data/hf_dataset \
  --splits "$SPLITS" \
  --repo-id "$HF_REPO"
```

**Checkpoint:** `data/hf_dataset/dataset_manifest.json` phải báo `"passed": true`, `"errors": []` và số bài `train / valid / test` trong `predictions_by_partition` khớp tuyệt đối với `eval_report.json`.

#### Bước 7.2 — Kiểm tra đọc streaming cục bộ cho cả 6 bảng

```bash
python -c '
from datasets import load_dataset
for cfg in ["papers", "references", "elements", "hierarchy", "bibtex", "predictions"]:
    ds = load_dataset("data/hf_dataset", cfg, split="train", streaming=True)
    first = next(iter(ds))
    print(f"{cfg:12s} OK -> {list(first.keys())}")
'
```

#### Bước 7.3 — Xác thực Write Token & Push lên Hugging Face Hub

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
# Xác nhận đúng username của token (tránh lỗi phân biệt chữ hoa/thường):
python -c 'from huggingface_hub import HfApi; print("HF user:", HfApi().whoami()["name"])'

python -m src.m3_matching.publish \
  --out-dir data/hf_dataset \
  --splits "$SPLITS" \
  --validate-only \
  --push-to-hub "$HF_REPO"
```

Mở trang dataset trên Hugging Face xác nhận chế độ **Public** và **Dataset Viewer** hiển thị đủ 6 cấu hình (`papers`, `references`, `elements`, `hierarchy`, `bibtex`, `predictions`).

## 4. Bảng xử lý sự cố thực tế (Troubleshooting)

| Triệu chứng / Lỗi | Nguyên nhân gốc | Cách khắc phục |
| :--- | :--- | :--- |
| `Invalid candidate false` hoặc chuỗi `hint_8` khi chạy `labeltool merge` | File CSV trong `manual_sheets/` bị lệch sang 21 hoặc 23 cột thay vì 22 cột chuẩn | Chạy `fix_manual_sheets.py --sheets-dir data/matching/labelling/manual_sheets` rồi chạy lại `labeltool merge` |
| `suspected_missed_matches_valid` cao bất thường (>10 ca), `PR-AUC` Test thấp | Quên merge nhãn thủ công, chạy nhầm `auto_labels.jsonl`, hoặc dùng file CSV rỗng | Chạy lại bộ kiểm tra Bước 3C mục 4; đảm bảo truyền đúng `--splits "$SPLITS" --labels "$LABELS"` |
| `models.py` ngốn hết RAM / bị OOM Kill | `pair_features.parquet` quá lớn (ví dụ >4 triệu dòng do lấy `auto_pct` quá cao) | Giữ `--auto-pct 0.15` (~600 bài, ~1 triệu dòng) và chạy kèm `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` |
| `FileNotFoundError: data/processed/bibtex.jsonl` ở `inspect_errors.py` | M2 lưu BibTeX tại `data/parsed/bibtex.jsonl` | Luôn truyền tường minh `--bibtex data/parsed/bibtex.jsonl` |
| `[predictions] N publications mismatch/outside splits JSON` ở `publish.py` | Chạy `--validate-only` trên thư mục `data/hf_dataset` cũ của lần split trước | Chạy `rm -rf data/hf_dataset` rồi chạy lệnh export mới (không có `--validate-only`) trước khi push |
| `401 Unauthorized` / `Repository Not Found` khi `--push-to-hub` | Chưa có token quyền **Write** hoặc sai chữ hoa/thường của username | Tạo **Write token**, `export HF_TOKEN=...`, kiểm tra `HfApi().whoami()["name"]` và tạo repo Public trước nếu cần |
| `KeyError` thiếu cột `has_match` hoặc `unexpected keyword argument 'exclude_ids'` ở `evaluate.py` | Phiên bản cũ của `evaluate.py` chưa khớp cột `y_has_match` / chữ ký `discover_feature_cols` | Dùng bản `evaluate.py` đã vá (hỗ trợ `y_has_match` và kiểm tra chữ ký bằng `inspect.signature`) |

## 5. Nguyên tắc bắt buộc khi nộp bài

1. **100% Classical ML**: Không dùng LLM, không dùng pretrained embeddings, không gọi API ngoài trong bước gán nhãn hoặc ghép nối.
2. **Không rò rỉ dữ liệu**: Mỗi `arxiv_id` chỉ nằm ở đúng một tập `train`, `valid` hoặc `test`; toàn bộ meta-feature huấn luyện phải sinh bằng `GroupKFold(by=arxiv_id)` out-of-fold.
3. **Đánh giá Test duy nhất 1 lần**: Chỉ chạy `--eval-test` sau khi đóng băng hoàn toàn mô hình và ngưỡng.
4. **Sạch repository**: Chỉ commit mã nguồn (`src/`, `tests/`, `requirements.txt`, `README.md`), không commit thư mục `data/` hay tệp `.jsonl`/`.parquet`.
