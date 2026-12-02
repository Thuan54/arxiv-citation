# Milestone 1: đo lường và phân tích

## Chạy benchmark

Chạy từ thư mục gốc của repository, tốt nhất trên Google Colab chọn runtime
CPU-only:

```bash
python src/benchmark.py --s2-max-passes 5
```

Lệnh chạy crawler một lần, tiếp tục gọi Semantic Scholar tối đa 5 lượt để thử
lại các paper chưa có reference metadata, và dừng sớm khi không còn paper cần
thử. Mỗi lượt S2 cũng xuất lại hai bảng. Để chỉ chạy enrichment trên crawl đã
có:

```bash
python src/benchmark.py --skip-crawler --s2-max-passes 5
```

Kết quả được lưu trong `benchmark-results/`:

- `<run-id>.log`: stdout/stderr của crawler và các lượt S2.
- `<run-id>.resources.jsonl`: các mẫu tài nguyên thô được ghi và flush trong
  lúc chạy. Mỗi dòng có timestamp, phase, RSS của process tree (bytes), CPU
  ticks tích lũy của process tree, tần số clock ticks/giây và mẫu dung lượng
  disk khi đến kỳ lấy mẫu. File này vẫn còn nếu tiến trình bị dừng giữa chừng.
- `<run-id>.json`: thời gian end-to-end, disk sử dụng cao nhất/cuối cùng, timing
  trong `metrics.json`, thống kê dữ liệu, và kết quả từng lượt S2.
- `<run-id>.s2-N.json`: số paper được thử, cập nhật thành công, reference lấy
  được và số paper chưa xử lý được trong lượt S2 thứ N.

Mặc định RAM/CPU được lấy mẫu mỗi giây và dung lượng `data/` mỗi 10 giây. Có
thể chỉnh bằng `--sample-interval` và `--disk-sample-interval`; dùng
`--measure-path PATH` để đo một thư mục khác. Peak disk là peak của các mẫu,
nên một đỉnh rất ngắn giữa hai lần lấy mẫu có thể không được ghi nhận.

CPU ticks là bộ đếm tích lũy thô, không phải phần trăm CPU; RAM là RSS process
tree tại từng thời điểm. Có thể phân tích về sau bằng cách đọc từng dòng JSONL.
Benchmark không tạo average/peak CPU hay RAM thay cho dữ liệu thô.

## Thống kê dữ liệu

Có thể tạo lại thống kê corpus độc lập sau khi crawl:

```bash
python src/analyze_crawl.py \
  --output benchmark-results/crawl-analysis.json
```

Báo cáo thống kê gồm:

- Số ID phân công duy nhất, số paper trong `papers.jsonl`, số paper thành công
  và success rate tổng thể. Một paper được tính thành công khi metadata và
  source của mọi version đều có status `success`.
- Kích thước trung bình mỗi paper trước và sau khi lọc source. Đây là tổng byte
  trong archive đã giải nén và tổng byte của các file `.tex`, `.ltx`, `.bib`
  được giữ lại trên mọi version của paper. Hình ảnh và file không thuộc
  các định dạng source này bị bỏ ngay trong lúc extraction. Giá trị trước lọc
  chỉ có cho các version được đo trong lần chạy mới; dữ liệu crawl cũ không có
  thông tin này và sẽ được tính là thiếu, không suy đoán lại.
- Tổng số reference, trung bình references trên mỗi paper đã crawl và trên
  mỗi paper có S2 metadata thành công; tỷ lệ S2 metadata thành công dùng số
  paper đã crawl làm mẫu số.

Kích thước trước/sau lọc được lưu theo version trong
`data/metadata/papers.jsonl`. Nếu đang dùng corpus cũ, cần crawl lại trong thư
mục dữ liệu sạch để đo được kích thước trước khi lọc. Không xóa dữ liệu
hiện có nếu chưa sao lưu.

## Timing và giới hạn diễn giải

`data/metadata/metrics.json` lưu tổng `entry_discovery` và tổng/trung bình/tối
đa thời gian `paper_processing`. Benchmark JSON lưu thêm wall time end-to-end
của crawler và các lượt Semantic Scholar/export. Thời gian xử lý paper tính từ
khi batch discovery bắt đầu đến khi record paper được ghi; discovery timing
có thể bao gồm thời gian producer chờ queue.

Benchmark đo RSS và CPU ticks của process tree ở từng phase (crawler hoặc
`s2_pass_N`) thay vì chỉ process cha. Các số liệu thể hiện dữ liệu sampled,
không phải giới hạn bộ nhớ tuyệt đối của hệ điều hành. Disk peak cũng là peak
sampled và mặc định chỉ áp dụng cho `data/`, không phải toàn bộ filesystem
Colab. Để kết quả có thể tái lập, giữ nguyên log, JSON report, JSONL samples,
`metrics.json` và file dữ liệu đầu vào của lần chạy.
