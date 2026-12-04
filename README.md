# Xây dựng Kho ngữ liệu toàn văn arXiv & Ghép nối tài liệu tham khảo

**Môn học:** Nhập môn Khoa học Dữ liệu (Introduction to Data Science) — Trường Đại học Khoa học Tự nhiên, ĐHQG TP.HCM (HCMUS)  
**Báo cáo trực tuyến (Jupyter Book):** [https://reallyezygame.github.io/arxiv-jupyter-book/](https://reallyezygame.github.io/arxiv-jupyter-book/)  
**Kho mã nguồn:** [https://github.com/Thuan54/arxiv-citation](https://github.com/Thuan54/arxiv-citation)

## Thành viên nhóm

| MSSV | Họ và tên | Vai trò chính |
| :--- | :--- | :--- |
| `19120012` | Đào Anh Hào | Kiểm thử, chạy thực nghiệm trên Google Colab |
| `24120409` | Lê Thanh Phong | Xây dựng Jupyter Book, thuật toán Matching (M3), kiểm thử & rà lỗi (QA) |
| `24120459` | Huỳnh Minh Thuận | Xây dựng Crawler (M1), phân tích cú pháp LaTeX (M2), khử trùng lặp |

---

## 1. Cấu trúc kho mã nguồn

```text
arxiv-citation/
├── README.md
├── requirements.txt
├── .env.example
└── src/
    ├── config.py                    # Cấu hình đường dẫn dữ liệu & biến môi trường
    ├── reference_extractor.py       # Tiện ích trích xuất tham chiếu
    ├── s2_reference_data.py         # Tải dữ liệu tham chiếu Semantic Scholar
    ├── m1_crawling/                 # Milestone 1: Thu thập mã nguồn arXiv & siêu dữ liệu S2
    │   ├── generate_ids.py          # Sinh danh sách arXiv ID qua CLI (--start-month/--start-idx/...)
    │   ├── discovery.py             # Truy vấn siêu dữ liệu & danh sách phiên bản từ arXiv API
    │   ├── downloader.py            # Tải e-print LaTeX đa phiên bản (streaming)
    │   ├── extractor.py             # Giải nén & xóa tệp ảnh tức thì (-91,07% dung lượng)
    │   ├── crawler.py               # Điểm vào chính điều phối Milestone 1
    │   ├── s2_references.py         # Thu thập tài liệu tham khảo từ Semantic Scholar API
    │   ├── backfill_references.py   # Bù các truy vấn tham chiếu bị giới hạn tần suất (HTTP 429)
    │   ├── export_tables.py         # Xuất bảng papers_table.jsonl & references_table.jsonl
    │   ├── metric.py                # Ghi nhận thời gian chạy, RAM & dung lượng đĩa
    │   └── ...                      # helper.py, logger.py, metadata.py, monitor.py, rate_limiter.py, state.py
    ├── m2_parsing/                  # Milestone 2: Phân tích cú pháp phân cấp & Chuẩn hóa BibTeX
    │   ├── parse_corpus.py          # Điểm vào dựng bảng elements, hierarchy, versions
    │   ├── hierarchy.py             # Gom đa tệp .tex đệ quy & dựng cây phân cấp
    │   ├── latex_text.py            # Làm sạch macro LaTeX, bảo toàn công thức toán & tách câu
    │   ├── jsonl_io.py              # Đọc/ghi JSONL theo luồng (streaming)
    │   ├── bib_extract.py           # Trích xuất 5 kiểu nguồn tham khảo (.bib/.bbl/thebibliography)
    │   ├── bib_dedup.py             # Khử trùng lặp nội phiên bản & xuyên phiên bản, đổi tên khóa
    │   └── build_bibtex.py          # Điểm vào CLI chuẩn hóa BibTeX, xuất Parquet & bibtex_stats.json
    └── m3_matching/                 # Milestone 3: Ghép nối tài liệu tham khảo (100% Classical ML)
        ├── clean.py                 # Chuẩn hóa chuỗi, họ tác giả, tách arXiv ID/DOI thô
        ├── data.py                  # Phase 1: Đánh giá tính hợp lệ & tiền xử lý dữ liệu M1/M2
        ├── sampling.py              # Phase 2: Chia tập Train/Valid/Test cấp bài báo (0% rò rỉ)
        ├── autolabel.py             # Phase 3A: Gán nhãn tự động bằng luật cổ điển
        ├── labeltool.py             # Phase 3B/C: Sinh bảng CSV 22 cột, tính Cohen's kappa & merge nhãn
        ├── features.py              # Phase 4: Trích xuất 36 đặc trưng cặp (6 nhóm, không rò rỉ)
        ├── models.py                # Phase 5: Huấn luyện B1/M3/M4 + Stage-1.5 H1 + M5 Hungarian
        ├── has_match.py             # Stage-1.5: 46 đặc trưng cấp mục & hiệu chỉnh xác suất P(has_match)
        ├── inspect_errors.py        # Phase 6A: Xuất error cards & rà soát mục nghi bỏ sót nhãn
        ├── evaluate.py              # Phase 6B: Bootstrap 95% CI, Ablation & 4 biểu đồ PNG/SVG
        └── publish.py               # Phase 7: Xuất 6 bảng sharded Parquet, kiểm định & đẩy Hugging Face
```

---

## 2. Cài đặt môi trường

Yêu cầu **Python 3.10+** (thử nghiệm chuẩn trên Google Colab CPU-only: 2 vCPU, 12,67 GB RAM, Python 3.13).

```bash
# 1. Clone kho mã nguồn (nhánh main đã gộp đầy đủ cả 3 milestone)
git clone https://github.com/Thuan54/arxiv-citation.git
cd arxiv-citation

# 2. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate

# 3. Cài đặt thư viện phụ thuộc cho cả 3 milestone
pip install -U pip
pip install -r requirements.txt
pip install python-dotenv numpy pandas pyarrow scikit-learn scipy lightgbm rapidfuzz matplotlib pytest huggingface_hub datasets
```

Tạo tệp `.env` từ `.env.example` và điền khóa Semantic Scholar API (chỉ cần cho Milestone 1):

```bash
cp .env.example .env
# Sửa S2_API_KEY=<YOUR_SEMANTIC_SCHOLAR_API_KEY> trong .env
```

---

## 3. Hướng dẫn chạy toàn bộ Pipeline

Mọi lệnh bên dưới được chạy từ **thư mục gốc của repository** (`arxiv-citation/`).

### Milestone 1 — Thu thập dữ liệu (`src/m1_crawling`)

#### Bước 1: Sinh danh sách arXiv ID qua tham số dòng lệnh (`generate_ids.py`)

Script hỗ trợ truyền trực tiếp khoảng thời gian (`YYYY-MM`) và chỉ số bài báo ngay trên terminal mà không cần chỉnh sửa mã nguồn:

| Tham số | Kiểu | Bắt buộc | Mặc định | Mô tả |
| :--- | :---: | :---: | :---: | :--- |
| `--start-month` / `--start_month` | `str` | Có | — | Tháng bắt đầu định dạng `YYYY-MM` (vd: `2024-08`) |
| `--start-idx` / `--start_idx` | `int` | Có | — | Chỉ số bài báo bắt đầu (số nguyên dương) |
| `--end-month` / `--end_month` | `str` | Có | — | Tháng kết thúc định dạng `YYYY-MM` (vd: `2024-09`) |
| `--end-idx` / `--end_idx` | `int` | Có | — | Chỉ số bài báo kết thúc (số nguyên dương) |
| `-o` / `--output` | `str` | Không | `IDS_FILE` (`src/config.py`) | Đường dẫn tệp xuất danh sách ID |

```bash
# Dùng đường dẫn xuất mặc định (IDS_FILE)
python -m src.m1_crawling.generate_ids \
  --start-month 2024-08 \
  --start-idx 1 \
  --end-month 2024-09 \
  --end-idx 5000

# Hoặc chỉ định tệp xuất riêng bằng --output
python -m src.m1_crawling.generate_ids \
  --start-month 2024-08 --start-idx 1 \
  --end-month 2024-09 --end-idx 5000 \
  --output data/inputs/arxiv_ids.txt
```

#### Bước 2–4: Tải mã nguồn LaTeX, siêu dữ liệu Semantic Scholar & xuất bảng

```bash
# Bước 2: Tải mã nguồn LaTeX đa phiên bản (tự động xóa tệp ảnh để giảm ~91% dung lượng)
python -m src.m1_crawling.crawler

# Bước 3: Thu thập siêu dữ liệu tài liệu tham khảo có arXiv ID từ Semantic Scholar API
python -m src.m1_crawling.s2_references

# Bước 4: Bù các bài bị HTTP 429 (nếu có) và xuất bảng papers_table.jsonl, references_table.jsonl
python -m src.m1_crawling.backfill_references
python -m src.m1_crawling.export_tables
```

---

### Milestone 2 — Phân tích cú pháp phân cấp & Chuẩn hóa BibTeX (`src/m2_parsing`)

Đảm bảo dữ liệu Milestone 1 nằm tại `data/metadata/papers.jsonl` và `data/raw/`.

```bash
# Bước 1: Dựng cây phân cấp tài liệu đã khử trùng lặp
# Đầu ra: data/processed/{elements.jsonl, hierarchy.jsonl, versions.jsonl}
python -m src.m2_parsing.parse_corpus

# Bước 2: Trích xuất, khử trùng lặp BibTeX xuyên phiên bản & xuất Parquet + bibtex_stats.json
# Đầu ra: data/parsed/{bibtex.jsonl, bibtex_entries.jsonl, bibtex.parquet, bibtex_stats.json}
python -m src.m2_parsing.build_bibtex \
  --input data/metadata/papers.jsonl \
  --out-dir data/parsed \
  --parquet
```

---

### Milestone 3 — Ghép nối tài liệu tham khảo (`src/m3_matching`)

Toàn bộ pipeline sử dụng **100% học máy cổ điển (Classical ML)** — không dùng LLM hay pretrained embeddings.

#### Chuẩn bị đầu vào & biến môi trường dùng chung

Kiểm tra đủ 6 tệp chính (+ `bibtex_entries.jsonl` tùy chọn để tính nhóm đặc trưng `raw_*`):
`data/metadata/papers_table.jsonl`, `data/metadata/references_table.jsonl`, `data/metadata/s2_references.jsonl`, `data/processed/elements.jsonl`, `data/processed/hierarchy.jsonl`, `data/parsed/bibtex.jsonl`, `data/parsed/bibtex_entries.jsonl`.

```bash
export SPLITS="data/matching/splits.json"
export LABELS="data/matching/labels.jsonl"
export HF_REPO="leezzy/arxiv-matching"
```

#### Phase 1 — Làm sạch & Kiểm tra tính hợp lệ dữ liệu (`data.py`)

```bash
pytest tests/test_clean.py -v
python -m src.m3_matching.data \
  --bibtex data/parsed/bibtex.jsonl \
  --bibtex-entries data/parsed/bibtex_entries.jsonl \
  --references data/metadata/references_table.jsonl \
  --s2-references data/metadata/s2_references.jsonl \
  --out-dir data/matching
```

#### Phase 2 — Chia tập Train / Valid / Test cấp bài báo (`sampling.py`)

Với nhóm $k = 3$ thành viên (`15` bài thủ công + `--auto-pct 0.15` ≈ `600` bài tự động; `valid = 3+3`, `test = 3+3`):

```bash
python -m src.m3_matching.sampling \
  --eligibility data/matching/eligibility.json \
  --members 3 \
  --manual-per-member 5 \
  --auto-pct 0.15 \
  --seed 42 \
  --out "$SPLITS"
```

#### Phase 3 — Gán nhãn tự động, Gán nhãn thủ công & Hợp nhất (`autolabel.py`, `labeltool.py`)

```bash
# 3A. Gán nhãn tự động cho pool tự động
python -m src.m3_matching.autolabel \
  --splits "$SPLITS" \
  --bibtex data/matching/preprocessed_bibtex.jsonl \
  --references data/matching/preprocessed_references.jsonl \
  --out data/matching/auto_labels.jsonl

# 3B. Sinh các tệp CSV 22 cột cho 15 bài gán nhãn thủ công (kèm ngữ cảnh citing_sentence & hint_1..8)
python -m src.m3_matching.labeltool sheets \
  --splits "$SPLITS" \
  --raw-bibtex data/parsed/bibtex.jsonl \
  --raw-references data/metadata/references_table.jsonl \
  --elements data/processed/elements.jsonl \
  --out-dir data/matching/labelling

# 3C. (Sau khi điền 15 file CSV vào data/matching/labelling/manual_sheets/)
# Kiểm tra Cohen's kappa và hợp nhất nhãn thủ công + tự động thành labels.jsonl
python -m src.m3_matching.labeltool kappa \
  --sheets-dir data/matching/labelling/manual_sheets \
  --double-csv data/matching/labelling/double_label/double_label_20pct.csv

python -m src.m3_matching.labeltool merge \
  --splits "$SPLITS" \
  --sheets-dir data/matching/labelling/manual_sheets \
  --auto-labels data/matching/auto_labels.jsonl \
  --out "$LABELS"
```

#### Phase 4 — Trích xuất 36 đặc trưng cặp (`features.py`)

```bash
python -m src.m3_matching.features \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out data/matching/pair_features.parquet
```

#### Phase 5 — Huấn luyện mô hình & Tinh chỉnh trên Validation (`models.py`)

```bash
pytest tests/test_has_match_m5.py -v
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.m3_matching.models \
  --features data/matching/pair_features.parquet \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out-dir data/matching/models
```

#### Phase 6 — Phân tích lỗi, Bootstrap 95% CI & Vẽ 4 biểu đồ (`inspect_errors.py`, `evaluate.py`)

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

#### Đánh giá Held-Out Test (chỉ chạy 1 lần sau khi đóng băng mô hình)

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.m3_matching.models \
  --features data/matching/pair_features.parquet \
  --splits "$SPLITS" \
  --labels "$LABELS" \
  --out-dir data/matching/models \
  --eval-test
```

#### Phase 7 — Xuất 6 bảng Parquet, Kiểm định & Đẩy lên Hugging Face (`publish.py`)

```bash
pytest tests/test_publish.py -v
rm -rf data/hf_dataset
python -m src.m3_matching.publish \
  --out-dir data/hf_dataset \
  --splits "$SPLITS" \
  --repo-id "$HF_REPO"

# Xác thực Write token & đẩy lên Hugging Face Hub
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
python -m src.m3_matching.publish \
  --out-dir data/hf_dataset \
  --splits "$SPLITS" \
  --validate-only \
  --push-to-hub "$HF_REPO"
```

---

## 4. Tài liệu hóa Gán nhãn (Label Documentation)

### 4.1 Cấu trúc bảng gán nhãn thủ công (22 cột CSV)

Mỗi tệp trong `data/matching/labelling/manual_sheets/<member>_<arxiv_id>.csv` gồm **22 cột cố định**:

1. **Thông tin mục BibTeX (9 cột):** `arxiv_id`, `citation_key`, `entry_type`, `title`, `authors`, `year`, `doi`, `journal`, `url`
2. **Ngữ cảnh trích dẫn từ M2 (1 cột):** `citing_sentence` (câu chứa `\cite{citation_key}` trích từ `elements.jsonl`)
3. **8 ứng viên gợi ý xếp hạng sẵn (8 cột):** `hint_1` đến `hint_8` (định dạng `<ref_arxiv_id> | <year> | <first_author> | <title>`)
4. **Cột điền nhãn (4 cột):** `true_ref_arxiv_id` (để trống nếu `no-match`), `unsure` (`true`/`false`), `annotator`, `note`

### 4.2 Định dạng nhãn hợp nhất (`labels.jsonl`) & Phân hoạch `splits.json`

- Mỗi bản ghi trong `labels.jsonl` lưu `arxiv_id`, `citation_key` và `true_ref_arxiv_id` (hoặc `null` nếu không có ứng viên arXiv tương ứng); khi xuất bảng `predictions` lên Hugging Face cột nhãn mang tên `groundtruth_arxiv_id`.
- **Phân hoạch không rò rỉ (`0%` trùng `arxiv_id` giữa các tập):**
  - **Train:** `609` bài (`9` thủ công + `600` tự động) — `28.213` mục (`10.617` matchable = `37,63%`).
  - **Validation:** `6` bài (`3` thủ công + `3` tự động) — `240` mục (`91` matchable = `37,92%`).
  - **Held-Out Test:** `6` bài (`3` thủ công + `3` tự động) — `498` mục (`338` matchable = `67,87%`).

---

## 5. Tài liệu hóa & Luận giải Đặc trưng (Feature Engineering)

### 5.1 36 Đặc trưng cấp cặp trong `FEATURE_COLS` (`src/m3_matching/features.py`)

| Nhóm (Số lượng) | Danh sách cột chính xác | Luận giải thiết kế |
| :--- | :--- | :--- |
| **1. Identifiers (4)** | `arxiv_eq`, `doi_eq`, `arxiv_in_raw`, `id_conflict` | Khớp định danh tuyệt đối; `arxiv_in_raw` kiểm tra biên khoảng trắng (`f" {aid} " in f" {raw} "`) tránh khớp nhầm chuỗi con; `id_conflict` phạt cặp trùng tên nhưng khác mã. |
| **2. Title (12)** | `title_exact`, `title_main_exact`, `title_prefix`, `title_tok_jaccard`, `title_tok_containment`, `title_word_tfidf_cos`, `title_char_ngram_cos`, `title_lcs_ratio`, `title_len_ratio`, `title_num_overlap`, `title_bm25`, `title_bm25_rr` | Kết hợp khớp chính xác, khớp từ vựng/ký tự (chịu lỗi chính tả, dấu nối, đổi tiểu đề) và thứ hạng BM25 tương đối trong nội bộ bài báo. |
| **3. Raw-Text Fallback (3)** | `raw_cand_title_cov`, `raw_cand_surname_hit`, `raw_cand_year_hit` | Đối chiếu ứng viên trực tiếp với chuỗi `\bibitem` thô. **Chiếm 60,0% Top-6 Split Gain** ở Stage-1 vì >72% nguồn ở tập TV2 & TV3 là `\bibitem` tự do thường thiếu trường `title` đã tách. |
| **4. Authors (7)** | `first_surname_eq`, `first_surname_jw`, `surname_jaccard`, `surname_containment`, `first_initial_match`, `author_count_ratio`, `entry_et_al` | Xử lý viết tắt tên đầu, thứ tự họ–tên khác nhau và các trích dẫn rút gọn bằng *et al.*. |
| **5. Year (5)** | `year_diff_abs`, `year_eq`, `year_within_2`, `year_diff_arxiv`, `year_missing` | Nắm bắt độ trễ 1–2 năm phổ biến giữa bản preprint arXiv và bản hội nghị/tạp chí. |
| **6. Venue & Meta (5)** | `venue_tok_jaccard`, `entry_is_arxiv`, `cand_is_arxiv_venue`, `parse_completeness`, `n_candidates_log` | Phản ánh độ khớp nơi công bố, tín hiệu bài arXiv, mức độ đầy đủ khi parse và kích thước không gian ứng viên của bài báo. |

### 5.2 46 Đặc trưng cấp mục Stage-1.5 (`src/m3_matching/has_match.py`)

Sinh out-of-fold qua **5-fold `GroupKFold(by=arxiv_id)`** gồm: phân phối điểm Stage-1 (`top1_score` — **46,5%** Top-6 Gain, `score_margin_1_2`, `norm_entropy`), tín hiệu cạnh tranh giữa các mục cùng nhắm một ứng viên (`claimant_score_gap` — **35,4%** Top-6 Gain, `is_best_claimant`, `top1_cand_claim_count`) và các đặc trưng của ứng viên Top-1.

---

## 6. Tóm tắt Kết quả chính & Schema Parquet

- **M1 & M2 (15.000 bài báo / 24.270 phiên bản, Colab CPU-only):** Xóa 116.219 ảnh giảm **91,07%** dung lượng M1; M2 parse thành công **92,19%** bài (**92,96%** phiên bản), giảm **31,72%** nút toàn văn và **38,38%** BibTeX với **0 lỗi parse** (~26 phút / 5.000 bài, Peak RAM ≤ 607 MB).
- **M3 (Held-Out Test 498 mục & Hard-Citation Stress):** `MRR@5 Matchable = 0,9941`, `Hit@1 = 0,9882`, `Hit@5 = 1,0000`, `MRR@5 All = 0,6747` (Oracle `0,6787`); `H1_logreg` đạt `PR-AUC = 0,9998`, `ECE = 0,0088`; `M5_collective` (Hungarian 2 bước) đạt `Null Detection Acc = 1,0000`, `Overall Decision Acc = 0,9900` và khử hoàn toàn tỷ lệ gán trùng Top-1 (`6,78% → 0,0%` trên Stress).
- **Dataset Parquet (6 bảng phẳng trên Hugging Face):** `data/papers/`, `data/references/`, `data/elements/`, `data/hierarchy/`, `data/bibtex/`, `data/predictions/` (`arxiv_id`, `partition`, `citation_key`, `groundtruth_arxiv_id`, `cand_1`..`cand_5` chỉ cho các bài trong `train`/`valid`/`test`).
