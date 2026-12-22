# edaagent-lab — placement + routing đồng thời dưới feedback PPA, census chính xác

Mô phỏng chính xác quy mô nhỏ cơ chế của **LLM Agents Can Beat
Commercial EDA Tool from Scratch** ([arXiv:2612.35488](https://arxiv.org/abs/2612.35488),
nộp 21/12/2026). Chỉ đọc abstract nên đây là **tái dựng tường minh**,
không phải tái lập bài báo: agent LLM viết tool C++ được thay bằng các
chiến lược tìm kiếm chỉ nhìn feedback (vô hướng hoặc vector PPA/DRC),
còn câu hỏi cốt lõi giữ nguyên — tối ưu placement và routing **đồng
thời** trong một vòng feedback thắng flow tuần tự (place cho HPWL
trước, route sau) bao nhiêu, và ở đâu thì không thắng.

## Mô hình

- Die lưới `W×H` site đơn vị; placement gán mỗi cell một site phân biệt.
  Net 2–3 pin, trọng số nguyên, một phần đánh dấu critical (timing).
- Routing proxy: mỗi net đi theo cây khung nhỏ nhất Manhattan, mỗi cạnh
  vẽ đường chữ L (ngang trước, dọc sau). Usage trên cạnh lưới so với
  capacity 2 track cho overflow kiểu DRC. Không via, không layer,
  không rip-up — đây là proxy, không phải detailed router.
- PPA proxy nguyên: `wire` (tổng độ dài route có trọng số), `overflow`,
  `delay` (net critical dài nhất + 2×số cạnh nóng nó chạm), `area`
  (hộp bao), `power = wire + 3·Σ C(usage,2)`. Feedback vô hướng
  `cost = wire + 4·overflow + 2·delay`.
- Census chính xác: 6 thiết kế ngẫu nhiên có seed, n=5 cell trên 4×4,
  đủ 524.160 placement/thiết kế — mọi tối ưu dưới đây là tối ưu thật,
  tỉ lệ dạng Fraction. Thiết kế lớn hơn (n=7/9/12) dùng tìm kiếm
  feedback-only: random, hill climbing, simulated annealing vô hướng
  và bản vector (giữ archive Pareto wire/overflow/delay, restart từ
  archive khi kẹt) — cả hai không bao giờ nhìn netlist, chỉ nhận feedback.

## Phát hiện chính (benchmark 8 bảng, ~260 giây)

- **Flow tuần tự thua đồng thời chủ yếu ở khâu phá hoà HPWL.** Placement
  tối ưu HPWL có 96–432 bản hoà; chọn bản đầu tiên (flow tuần tự ngây
  thơ) đắt hơn tối ưu đồng thời trung bình **57,9%** (tệ nhất 155,6%),
  và ngay cả phá hoà tốt nhất có thể trong tập hoà HPWL vẫn đắt hơn
  **20,3%** trung bình (tệ nhất 66,7%). HPWL không nhìn thấy congestion
  và delay nên tập hoà của nó chứa cả layout sạch lẫn layout vi phạm.
- **Placement sạch DRC là hiếm và HPWL gần như không bao giờ chọn trúng.**
  Tỉ lệ placement overflow=0 chỉ 0–6,0% theo thiết kế; trong 4/6 thiết
  kế, **0%** bản hoà HPWL sạch dù placement sạch tồn tại. Tối ưu đồng
  thời đạt overflow=0 ở 5/6 thiết kế (thiết kế còn lại min overflow=1,
  không tồn tại layout sạch). Đây là phiên bản chính xác của tuyên bố
  "zero DRC" trong abstract: sạch là tính chất phải tối ưu trực tiếp,
  không rơi ra từ wirelength.
- **Phạt overflow bão hoà sớm.** λ=0→4: overflow trung bình 1,000→0,167
  đổi lấy wire 17,17→19,00 (+10,7%); λ=8/16/64 không đổi gì nữa. Tương
  tự timing: mọi μ≥1 cho cùng một tối ưu, delay 2,500→1,833 đổi lấy
  wire +9,6% so μ=0. Ở quy mô này mặt Pareto rất mỏng (1–3 điểm,
  0,005–0,046% placement nằm trên frontier) nên scalar hoá không mất
  nhiều — nhưng đó là hệ quả của n=5, không phải tính chất chung.
- **Agent chỉ thấy feedback vẫn chạm tối ưu chính xác phần lớn lần chạy.**
  Ngân sách 2.000 eval trên census n=5: random trúng tối ưu 11,7%
  (gap TB 13,66%), hill climbing 50,0% với chỉ ~271 eval tới hội tụ
  (gap 9,45% — kẹt cực trị cục bộ), annealing vô hướng 78,3%
  (gap 1,77%), annealing vector 80,0% (gap 1,50%). Biết *metric nào*
  đang hỏng giúp ít nhưng nhất quán: ở n=7/9/12 gap TB mỗi lần chạy
  của bản vector thấp hơn bản vô hướng cả ba cỡ (6,54/4,13/4,29% so
  6,80/4,16/4,61% so với tốt nhất tìm được).
- **Chuyển giao scaffold giúp thật nhưng khiêm tốn ở quy mô này.** Lấy
  layout tối ưu của thiết kế A làm điểm khởi đầu cho thiết kế B chưa
  thấy (cùng cỡ/lưới, netlist khác): gap sau 1.500 eval 2,96% so
  3,47% khởi đầu lạnh — cải thiện tương đối ~15%, xa con số tăng tốc
  1,81× abstract báo cáo; scaffold ở đây chỉ là một layout, chưa có
  "playbook" thuật toán như bài báo.
- **Xếp chồng 3D: footprint nhỏ hơn ~44% mà cost không tệ đi.** Hai die
  3×3 (footprint 9) so 2D 4×4 (footprint 16), via cost 2/net xuyên die,
  census chính xác cả hai: cost tối ưu bằng nhau 5/6 thiết kế và tốt
  hơn 1/6 (23 so 24, nhờ overflow 1→0 dù wire dài hơn 5). Wire không
  ngắn đi — lợi ích nằm ở footprint và congestion, khớp định tính
  abstract (~40% footprint nhỏ hơn, một phần layout khớp/cải thiện
  timing/power/wirelength) chứ không phải thắng mọi chỉ số.

## Giới hạn

Cell đơn vị, không macro/blockage/floorplan; routing proxy chữ L không
rip-up nên overflow là cận trên kiểu "một lượt route tham lam"; delay
không có mô hình RC/timing arc; n=5 census chính xác nhưng nhỏ, n lớn
hơn chỉ so với tốt nhất tìm được. Số liệu của bài báo (thắng OpenROAD/
commercial cả 5 chỉ số PPA, timing 12/14 so 10/14, scaffold 1,81×,
3D footprint ~40%) là số tác giả công bố, chưa tái lập ở đây.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~260 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact small-scale reconstruction of feedback-driven joint placement +
routing (arXiv:2612.35488, abstract only). On a full census of 524,160
placements (n=5, 4×4, 6 seeded designs), a sequential HPWL-first flow
costs 57.9% more than the joint optimum on average (20.3% even with
the best HPWL tie-break); DRC-clean placements are 0–6% of the space
and HPWL ties contain none in 4/6 designs, while joint optimisation is
clean in 5/6. Feedback-only annealing hits the exact optimum in ~78%
(scalar) / 80% (vector PPA feedback) of 2,000-evaluation runs.
Warm-starting from another design's optimum cuts the gap ~15%
relatively. Two stacked 3×3 dies (43.75% smaller footprint than 4×4)
match the 2D optimum cost in 5/6 designs and beat it in one.
