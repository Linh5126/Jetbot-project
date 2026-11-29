# Hướng dẫn viết báo cáo đồ án (CS532 · JetBot bám theo người)

File này dành cho người viết báo cáo. Nó gồm:
- khung 6 phần và số trang mỗi phần;
- nội dung cần có trong từng phần, kèm hình nên chèn;
- **số liệu đã kiểm chứng**, kèm nguồn (file kết quả hoặc lệnh để tái lập).

Quy tắc:
- Số nào không có nguồn thì không ghi.
- `[ĐIỀN]` là thông tin chưa có, nhóm tự bổ sung.
- **Phạm vi đồ án là bám theo người.** Tránh vật cản không thuộc phạm vi, không viết vào báo cáo.
- Số MOT17 dùng để kết luận lấy ở **nửa sau** của mỗi chuỗi (mục 4.1). Số cả chuỗi chỉ dùng cho bảng chọn cấu hình cũ.

## 0. Yêu cầu hình thức

- Báo cáo nhóm, 10–15 trang, đúng 6 phần, kèm video demo.
- Trang bìa ghi: trường/khoa, môn CS532, tên đề tài, GVHD `[ĐIỀN]`, thành viên + MSSV `[ĐIỀN]`, ngày nộp.
- Hình và bảng đánh số, chú thích nguồn (tên file kết quả, ngày đo).
- Mốc thời gian lấy từ git log và log chạy: 16/11, 17/11, 23/11, 25/11, 27/11, 28/11, 29/11/2026.

| Phần | Số trang |
|---|---|
| 1. Mô tả đề tài & mục tiêu | 1–1,5 |
| 2. Kiến thức / công nghệ | 2,5–3 |
| 3. Tiến độ | 1,5–2 |
| 4. Kết quả thực nghiệm | 3–4 |
| 5. Tối ưu & triển khai thiết bị thật | 2–2,5 |
| 6. Kế hoạch giai đoạn sau | 1 |

### Hình có sẵn để chèn

Tạo lại bằng `python scripts/make_readme_figures.py`. Ảnh lấy từ MOT17, giấy phép CC BY-NC-SA 3.0: chú thích nguồn dưới mỗi hình.

| File | Nội dung | Chèn ở |
|---|---|---|
| `docs/figures/hero.jpg` | MOT17-10: người được chọn (khung xanh, Guard cho chạy) giữa nhiều người khác | Phần 1 |
| `docs/figures/detector-compare.jpg` | Cùng frame MOT17-04: YOLO26s gốc thấy 24/50 người, bản fine-tune thấy 41/50 | Mục 4.1c |
| `docs/figures/guard-example.jpg` | 3 khung MOT17-10: Guard chạy, Guard dừng khi bị che, ByteTrack nhảy sang người khác nhưng xe vẫn dừng | Mục 4.1b |
| `docs/media/demo_frame_470.jpg`, `demo_frame_760.jpg` | Video thật từ camera xe, Guard cũ và mới | Mục 4.4. **Làm mờ người lạ trước khi chèn** |

---

## Phần 1. Mô tả đề tài & mục tiêu

**Bài toán:** robot JetBot (NVIDIA Jetson Nano 4GB, JetPack 4.5) chỉ có một camera, phải bám theo **đúng một người**
được chọn. Phải giữ đúng người khi có người khác đi ngang, bị che khuất, nghiêng người hay đổi ánh sáng.
Không chắc chắn thì robot dừng.

**Ba phần của đồ án** (xem `README.md`):
1. Nghiên cứu: đánh giá tracking + Re-ID trên MOT17 (V1–V5.1), đo quyết định của Identity Guard, fine-tune detector trên CrowdHuman.
2. Bám người với AI trên PC: ảnh từ xe gửi về PC qua WiFi.
3. Bám người với AI chạy ngay trên Nano, không cần PC.

**Mục tiêu đo được** (viết thành danh sách):
- Chọn người bằng bấm chuột (PC) hoặc giơ hai tay (Nano).
- Không bao giờ chạy theo người khác. Không chắc thì dừng (fail-closed).
- Dừng cách người khoảng 1 m, không đâm người.
- Thời gian thực, ≥ 14 FPS.
- Mỗi lần chạy có log để debug và tái lập.

**Giới hạn:** chạy trong nhà. Xe chậm hơn người đi bộ (~0,29 m/s). Không làm tránh vật cản.

Hình gợi ý: `docs/figures/hero.jpg`, kèm sơ đồ khối camera → YOLO → ByteTrack → OSNet → Identity Guard → controller → driver → động cơ (nhóm tự vẽ).

---

## Phần 2. Kiến thức / công nghệ

Mỗi dòng viết khoảng 1 đoạn: là gì, vì sao chọn, dùng ở file nào.

| Thành phần | Công nghệ | File |
|---|---|---|
| Phát hiện người | YOLO26s (PC; trước 28/11 là YOLOv8s), bản fine-tune CrowdHuman cho benchmark; YOLOv8n-pose (Nano: box + 17 keypoint) | `configs/jetbot.yaml` (`pc.detector_weights`, `onboard.yolo_engine`), `scripts/train_crowdhuman.py` |
| Tracking | ByteTrack: ghép cả box điểm thấp, `track_buffer 60` | `configs/bytetrack_custom.yaml`, `onboard/bytetrack.py` |
| Re-ID | OSNet-x0.5 pretrained MSMT17, vector 512 chiều, cosine distance | `src/reid/` |
| Danh tính (nghiên cứu) | V5 Adaptive Fusion (ngoại hình + chuyển động); V5.1 gallery theo chất lượng crop | `src/identity/manager_v5.py`, `manager_v51.py` |
| Khóa mục tiêu an toàn | Identity Guard: ảnh mẫu, trạng thái TRACKING / LOST / VERIFYING / REACQUIRED / STOPPED | `src/following/guarded_lock.py` |
| Chọn bằng cử chỉ | Hai cổ tay cao hơn vai > 5 % chiều cao khung, giữ 5 frame, đúng 1 người | `onboard/selection.py` |
| Điều khiển | Controller theo pha: SETTLING, APPROACH, COAST, PAUSE, HOLD | `src/following/controller.py` |
| Giao tiếp xe | Agent HTTP :8100 trên xe: stream MJPEG, `/drive`, `/stop`, watchdog | `jetbot_agent/agent.py`, `src/following/jetbot_driver.py` |
| Tăng tốc trên Nano | TensorRT 7.1 FP16, input 288×480 | `onboard/models.py`, `onboard/build_engines.sh` |
| Mô phỏng, phát lại | Mô phỏng vòng kín; phát lại video thật qua toàn bộ pipeline | `scripts/sim_follow.py`, `scripts/replay_log.py` |

Bốn ý cần giải thích rõ (hay bị hỏi):
1. **Vì sao cần Re-ID, không chỉ tracking:** ByteTrack đổi ID khi người bị che hay ra khỏi khung. Re-ID so ngoại hình
   với ảnh mẫu để nhận lại đúng người. Hình `guard-example.jpg` cho thấy đúng tình huống này.
2. **Cosine distance không phải xác suất.** Ngưỡng chọn từ số đo thật: cùng người trung vị 0,24, người khác 0,59 (log 25/11).
3. **Fail-closed:** mất bằng chứng thì lệnh chạy bằng 0, không đoán.
4. **Vì sao fine-tune detector trên CrowdHuman:** COCO gán box cho phần người nhìn thấy, còn MOT17 và CrowdHuman gán box
   cho cả người, kể cả phần bị che. CrowdHuman có 15 000 ảnh đông người, trung bình khoảng 23 người mỗi ảnh.

Tài liệu tham khảo:
- YOLOv8, YOLO26 (Ultralytics).
- ByteTrack (Zhang et al., ECCV 2022).
- OSNet (Zhou et al., ICCV 2019).
- MOT17 (Milan et al., 2016, MOTChallenge).
- CrowdHuman (Shao et al., 2018).
- NVIDIA JetBot (github.com/NVIDIA-AI-IOT/jetbot).
- TensorRT.

---

## Phần 3. Tiến độ

Bảng mốc:

| Ngày | Đã xong | Bằng chứng |
|---|---|---|
| 16/11 | Nghiên cứu MOT17 + demo PC (V1–V5.1, dashboard, Identity Guard, chấm trace theo ground truth) | commit `d408507` |
| 17/11 | Driver xe thật qua HTTP, agent trên xe (:8100, watchdog) | commit `3fb8c06`, `b5cd343` |
| 23/11 | PC điều khiển xe qua WiFi, 14,8 FPS | ghi chú trong `configs/jetbot.yaml` |
| 25/11 | 4 lần chạy thử trên sàn. Hiệu chỉnh controller và ngưỡng Guard. Pipeline TensorRT trên Nano đạt 14,3 FPS | `outputs/robot_0[1-4].csv`, `outputs/trace_0[1-4].csv` |
| 27/11 | Engine pose trên Nano, chọn bằng giơ tay, mô phỏng PC, đo tốc độ xe, sửa xe giật, Guard chịu được nghiêng người và ngược sáng, công cụ phát lại log | `logs/pc_20261127_*`, commit `8c828ed` |
| 28/11 | Benchmark MOT17 với YOLO26s (mục 4.1). Đo Guard trên MOT17 (4.1b). Cache kết quả detector, chia đôi chuỗi. So sánh model trên video thật (5.3) | `outputs/benchmark_yolo26s_1280*/`, `outputs/guard_mot17*.csv` |
| 29/11 | Fine-tune YOLO26s trên CrowdHuman (20 epoch, 3,95 giờ, GPU 4 GB). Đo lại MOT17 nửa sau (4.1c) | `runs/crowdhuman/yolo26s/`, `outputs/exp_ch_*` |

Đoạn "khó khăn và cách xử lý" (điểm cộng):
- Xe xoay quá đà (25/11): giảm `turn_to_wheel` 0,4 → 0,25, làm mượt lệnh xoay, phanh tức thì.
- Bánh có vùng chết 0,08: tăng tốc từ mép vùng chết, mỗi bước +0,06.
- Pin yếu (34 %) làm xe "nhích rồi vọt": thêm ramp, giảm tốc gần người, cảnh báo pin < 40 %.
- Cách chọn "đứng một mình giữa khung" không dùng được ở nơi đông người: đổi sang giơ hai tay.
- Nghiêng người là mất dấu (27/11): xem mục 4.4.
- Train detector trên GPU 4 GB (29/11): xem mục 5.4.

Cuối phần: bảng phân công thành viên `[ĐIỀN]`.

---

## Phần 4. Kết quả thực nghiệm

Mỗi bảng ghi rõ điều kiện đo.

### 4.1 Benchmark MOT17

Điều kiện chung:
- 7 chuỗi MOT17 train, bản FRCNN: 02, 04, 05, 09, 10, 11, 13. Tổng 5 316 frame, có ground truth.
- ByteTrack, Re-ID OSNet-x0.5 (MSMT17), PC có RTX 3050. Detector ở confidence 0,10, ảnh 1280.
- Mọi ablation dùng **chung** box và embedding của từng frame; chỉ khác cách ghép danh tính.
- Số trong bảng là gộp (pooled) cả 7 chuỗi.
- "Khóa nhầm người" (`locked_id_wrong_person_rate`): tỉ lệ frame mà ID đang khóa nằm trên một người khác.
  Đây là chỉ số gần nhất với rủi ro robot bám nhầm người.
- Đây là MOT17 train, không phải điểm chính thức trên test server MOTChallenge.

**Chia đôi mỗi chuỗi** (`--half first` / `--half second`, giống quy trình val-half của ByteTrack): tracker chạy riêng từng nửa,
ground truth chỉ lấy đúng nửa đó. Quy tắc: **chọn cấu hình trên nửa đầu, báo số trên nửa sau.** Viết rõ quy tắc này
trong báo cáo, vì nó cho thấy số báo cáo không bị chỉnh theo chính dữ liệu chấm.

**Cache:** lần chạy đầu của một cấu hình detector lưu box và embedding vào `outputs/cache/` (`src/evaluation/inference_cache.py`).
Các lần sau, V5, V5.1 và `guard_mot17.py` đọc lại cache: khoảng 2 phút thay vì 13 phút, và cho số **giống hệt**
lần chạy không cache (đã kiểm tra). Đổi detector, ngưỡng, kích thước ảnh hay Re-ID thì cache tự tạo lại.

Lệnh tái lập bảng chính (nửa sau):

```
python scripts/validate_dataset.py --strict-seven
python main.py --mode v5_1 --all-sequences --ablation all --detector-confidence 0.10 --image-size 1280 --half second --output-root outputs/benchmark_yolo26s_1280_second
python main.py --mode v5_1 --all-sequences --ablation all --detector-confidence 0.10 --image-size 1280 --half second --weights runs/crowdhuman/yolo26s/weights/best.pt --output-root outputs/exp_ch_second_1280
```

Kết quả nằm ở `<output-root>/v5_1/ablation_summary.csv`.

**Bảng 1. Ablation cách ghép danh tính, nửa sau MOT17** (V5.1):

| Detector | Cách ghép danh tính | IDF1 | MOTA | IDSW | Khóa nhầm người |
|---|---|---|---|---|---|
| YOLO26s gốc (COCO) | appearance_only (chỉ ngoại hình) | 55,3 % | 39,6 % | 220 | 29,0 % |
| YOLO26s gốc (COCO) | motion_only (chỉ chuyển động) | 55,6 % | 39,6 % | 201 | 25,8 % |
| YOLO26s gốc (COCO) | fixed_fusion (trộn trọng số cố định) | 57,3 % | 39,6 % | 226 | 14,7 % |
| YOLO26s gốc (COCO) | adaptive_fusion (trộn thích nghi) | 57,3 % | 39,6 % | 223 | 15,5 % |
| YOLO26s + CrowdHuman | appearance_only | 62,7 % | 52,6 % | 262 | 32,2 % |
| YOLO26s + CrowdHuman | motion_only | 63,6 % | 52,7 % | 234 | 25,8 % |
| YOLO26s + CrowdHuman | fixed_fusion | 65,5 % | 52,7 % | 256 | 14,3 % |
| **YOLO26s + CrowdHuman** | **adaptive_fusion** | **65,7 %** | **52,7 %** | 255 | **14,3 %** |

IDF1 / MOTA từng chuỗi, nửa sau (V5.1 adaptive_fusion):

| Detector | 02 | 04 | 05 | 09 | 10 | 11 | 13 |
|---|---|---|---|---|---|---|---|
| YOLO26s gốc | 42,4 / 25,5 | 61,4 / 41,3 | 56,1 / 43,9 | 61,6 / 38,1 | 58,5 / 43,9 | 59,3 / 44,6 | 61,1 / 52,2 |
| YOLO26s + CrowdHuman | 53,9 / 34,7 | 72,4 / 56,7 | 58,1 / 47,8 | 61,5 / 51,5 | 61,8 / 61,5 | 65,8 / 55,9 | 66,4 / 62,4 |

Nhận xét để viết:
- **Trộn ngoại hình + chuyển động tốt hơn hẳn dùng một nguồn.** Khóa nhầm người giảm khoảng một nửa,
  từ 26–32 % xuống 14–16 %. Kết quả này lặp lại ở mọi detector và mọi cấu hình đã thử.
- Giữa fixed và adaptive, chênh lệch dưới 1 điểm. Không đủ để kết luận cách nào hơn. Viết đúng như vậy.
- MOTA gần như giống nhau trong cùng một detector, vì MOTA chủ yếu phụ thuộc detector.
- Fine-tune CrowdHuman tăng ở cả 7 chuỗi, trừ MOT17-09 gần như đứng yên (61,6 → 61,5 IDF1, nhưng MOTA 38,1 → 51,5).
  Tăng mạnh nhất ở chuỗi đông người: 02 (+11,5 IDF1) và 04 (+11,0).
- IDSW tăng khi detector tốt hơn (223 → 255), vì có thêm người được theo dõi. Chỉ so IDSW giữa các dòng cùng detector.
- So với các tracker hàng đầu (ByteTrack gốc khoảng MOTA 80, IDF1 77 trên MOT17 test) thì vẫn thấp.
  Các bài đó train detector lớn hơn (YOLOX-X) trên MOT17 + CrowdHuman + CityPersons + ETHZ, ảnh 1440.
- Trên robot, ảnh camera chỉ 480×270, nên ảnh 1280 không giúp gì. Robot vẫn chạy detector ở 640.

**Bảng 2. Chọn cấu hình detector, đo trên cả chuỗi** (28/11, trước khi chia đôi; V5.1 adaptive_fusion):

| Detector | Confidence | Kích thước ảnh | IDF1 | MOTA | Khóa nhầm người | FPS |
|---|---|---|---|---|---|---|
| YOLOv8n (ban đầu) | 0,35 | 640 | 45,6 % | 32,1 % | 16,7 % | 18,5 |
| YOLO26s | 0,35 | 640 | 44,9 % | 30,8 % | 19,6 % | 16,2 |
| YOLOv8n | 0,10 | 640 | 47,4 % | 33,1 % | 16,7 % | 18,7 |
| YOLO26s | 0,10 | 640 | 46,7 % | 33,7 % | 21,6 % | 16,4 |
| YOLOv8n | 0,10 | 1280 | 51,9 % | 40,3 % | 20,9 % | 15,5 |
| **YOLO26s (chọn)** | **0,10** | **1280** | **54,2 %** | **41,9 %** | **17,2 %** | 10,5–12,4 |
| YOLO26m | 0,10 | 1280 | 54,8 % | 42,5 % | 16,8 % | 7,9 |

Nhận xét:
- **Chỉ đổi sang model mới thì không đủ.** Ở cấu hình cũ (0,35, 640), YOLO26s còn kém YOLOv8n một chút.
- **Kích thước ảnh là yếu tố lớn nhất.** Ảnh MOT17 rộng 1920 px; thu về 640 làm mất người nhỏ ở xa.
  Ở cấu hình cũ, detector bỏ sót khoảng 71 000 lượt người (miss), gấp khoảng 15 lần số phát hiện sai (FP).
- YOLO26m chỉ hơn YOLO26s 0,6 IDF1 nhưng chậm hơn khoảng 25 %, nên chọn YOLO26s.
- Bảng này chọn cấu hình trên cả chuỗi, tức có nhìn cả nửa sau. Vì vậy số kết luận lấy ở bảng 1, không lấy ở đây.

### 4.1b Identity Guard trên MOT17

Benchmark ở 4.1 chấm bộ ghép danh tính, không có bước nào được dừng. Robot thì có thêm Identity Guard, được phép dừng.
Phép đo này chấm đúng quyết định của robot.

Cách đo (`scripts/guard_mot17.py`):
- Cùng detector với 4.1: confidence 0,10, ảnh 1280.
- Mỗi người trong ground truth được "chọn" như người dùng bấm chuột, ở frame đầu tiên Guard chấp nhận
  (box khớp ground truth với IoU ≥ 0,5, crop đủ tốt, không chồng lên người khác).
- Từ đó đến frame cuối của người đó, mỗi cách bám quyết định có chạy không và chạy theo box nào.
  Box được chấm với ground truth: đúng người, sai người, hoặc không trùng ai.
- **Bám nhầm** = frame chạy theo người khác / frame chạy theo một người có trong ground truth.
- **Độ phủ** = frame chạy đúng người / frame người đó có trong ground truth, kể cả lúc bị che hoàn toàn.
  Vì vậy không thể đạt 100 %.
- Ground truth chỉ dùng để chọn và chấm, không đưa vào thuật toán.
- "Guard như trên xe" dùng đúng `configs/jetbot.yaml`, gồm các tùy chọn 27/11 (mục 4.4).

```
python scripts/guard_mot17.py --half second
python scripts/guard_mot17.py --half second --weights runs/crowdhuman/yolo26s/weights/best.pt --csv outputs/guard_mot17_ch_second.csv
```

**Bảng 3. Bám nhầm / độ phủ, nửa sau MOT17:**

| Detector | Cách bám | Mọi người | Người cao ≥ 1/3 khung |
|---|---|---|---|
| YOLO26s gốc (263 người) | Chỉ theo ID ByteTrack | 17,8 % / 47,3 % | 9,0 % / 59,5 % (51 người) |
| YOLO26s gốc | Theo ID của V5 | 18,0 % / 51,7 % | 8,4 % / 65,4 % |
| YOLO26s gốc | **Guard như trên xe** | 13,4 % / 35,1 % | **7,4 %** / 38,5 % |
| YOLO26s + CrowdHuman (252 người) | Chỉ theo ID ByteTrack | 17,3 % / 54,7 % | 15,3 % / 66,6 % (48 người) |
| YOLO26s + CrowdHuman | Theo ID của V5 | 17,3 % / 59,0 % | 18,6 % / 68,1 % |
| YOLO26s + CrowdHuman | **Guard như trên xe** | **7,8 %** / 30,5 % | 12,9 % / 19,7 % |

**Bảng 4. Cùng phép đo trên nửa đầu** (để thấy số dao động bao nhiêu):

| Detector | Cách bám | Mọi người | Người cao ≥ 1/3 khung |
|---|---|---|---|
| YOLO26s gốc (283 người) | Chỉ theo ID ByteTrack | 21,9 % / 41,9 % | 9,6 % / 64,9 % (30 người) |
| YOLO26s gốc | Guard như trên xe | 14,4 % / 34,3 % | 2,0 % / 33,8 % |
| YOLO26s + CrowdHuman (272 người) | Chỉ theo ID ByteTrack | 14,4 % / 55,2 % | 12,0 % / 67,8 % (37 người) |
| YOLO26s + CrowdHuman | Guard như trên xe | 8,7 % / 30,3 % | 1,7 % / 32,4 % |

Ví dụ minh họa (chèn `docs/figures/guard-example.jpg`): một người ở MOT17-10, nửa sau, detector fine-tune.
Trong 326 frame người đó có mặt, chỉ theo ID ByteTrack thì chạy đúng 94 frame và **sai 179 frame**;
Guard chạy đúng 78 frame và **sai 0 frame**. Ba khung: frame 368 (Guard TRACKING), 419 (bị che, LOST, dừng),
522 (ID ByteTrack đã nằm trên người khác, Guard vẫn dừng).

Nhận xét để viết (viết trung thực, kể cả phần chưa tốt):
- **Guard giảm bám nhầm ở mọi cấu hình.** Mạnh nhất với detector fine-tune trên mọi người: 17,3 % → 7,8 % ở nửa sau,
  14,4 % → 8,7 % ở nửa đầu. Kết quả ổn định giữa hai nửa.
- **Guard không đưa bám nhầm về 0.** Với người rất nhỏ ở xa, crop chỉ vài chục pixel, Re-ID gần như không phân biệt được người.
- **Cái giá là độ phủ thấp hơn**: Guard dừng khi không chắc, nên chỉ chạy đúng người khoảng 30–35 % số frame,
  so với 47–55 % của ByteTrack. Đây đúng là đánh đổi của thiết kế fail-closed: dừng thay vì đoán.
- **Nhóm người cao ≥ 1/3 khung** gần với tầm nhìn của robot nhất, nhưng chỉ có 30–51 người mỗi nửa,
  nên số dao động mạnh: cùng Guard và detector gốc, nửa đầu 2,0 % và nửa sau 7,4 %. Ghi trong báo cáo là "khoảng 2–7 %, mẫu nhỏ".
- **Ở nhóm này, detector fine-tune lại kém hơn ở nửa sau** (bám nhầm 12,9 %, độ phủ 19,7 %, so với 7,4 % và 38,5 %).
  Nửa đầu thì hai detector gần bằng nhau. Nguyên nhân chưa kiểm chứng. Giả thuyết: model train ở ảnh 640 nhưng chạy ở 1280,
  nên người ở gần trông to hơn mọi thứ model từng thấy lúc train. Đây là lý do robot chưa đổi sang model fine-tune (phần 6).
- So với mô phỏng (4.5: không có lượt nào bám nhầm): MOT17 khó hơn nhiều, vì đông người, người nhỏ và che nhau liên tục.

Số cũ đo trên cả chuỗi (28/11, YOLO26s gốc, `outputs/guard_mot17.csv`): ByteTrack 22,6 % → Guard như trên xe 15,6 % trên mọi người;
8,0 % → 2,7 % trên người cao ≥ 1/3 khung (71 người, 43 người trong đó thuộc MOT17-05).
Chỉ dùng nếu cần so với bản báo cáo trước.

### 4.1c Fine-tune detector trên CrowdHuman (29/11)

Dữ liệu (`python scripts/prepare_crowdhuman.py`):
- Chỉ lớp người. Dùng box toàn thân `fbox`, kể cả phần bị che, cắt theo mép ảnh; bỏ box `mask` và vùng `ignore`.
- Train 15 000 ảnh, 339 565 box. Val 4 370 ảnh, 99 481 box.
- Ảnh thu nhỏ trước, cạnh dài 640 (bằng kích thước train, không mất thông tin).
- Mỗi epoch đánh giá trên 1 000 ảnh val cố định để chọn `best.pt`; cuối cùng chấm trên đủ 4 370 ảnh.
- Điều khoản CrowdHuman: chỉ dùng nghiên cứu phi thương mại, không phát tán ảnh. `data/` không đưa lên git.

Train (`python scripts/train_crowdhuman.py`): YOLO26s pretrained COCO, 20 epoch, ảnh 640, batch 8, AMP,
optimizer AdamW (lr 0,002, Ultralytics tự chọn), tắt mosaic 5 epoch cuối. Chi tiết tối ưu cho GPU 4 GB ở mục 5.4.

| Epoch | 1 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| mAP50 (val 1 000 ảnh) | 0,775 | 0,830 | 0,852 | 0,869 | 0,873 |
| mAP50-95 (val 1 000 ảnh) | 0,432 | 0,498 | 0,530 | 0,557 | 0,566 |

Kết quả cuối trên đủ 4 370 ảnh val: **mAP50 0,859, mAP50-95 0,553**, precision 0,868, recall 0,760.
Nguồn: `runs/crowdhuman/yolo26s/results.csv` và log train.

Chọn kích thước ảnh khi chạy trên MOT17, **đo trên nửa đầu** (V5.1 adaptive_fusion):

| Detector | Ảnh | IDF1 | MOTA | Độ phủ tracking | Khóa nhầm người |
|---|---|---|---|---|---|
| YOLO26s gốc | 1280 | 57,7 % | 44,0 % | 70,8 % | 16,2 % |
| **YOLO26s + CrowdHuman** | **1280** | **67,5 %** | **58,1 %** | **78,9 %** | 17,1 % |
| YOLO26s + CrowdHuman | 640 | 63,8 % | 52,9 % | 74,7 % | 19,8 % |

Chọn 1280. Sau đó mới chạy nửa sau một lần để lấy số ở bảng 1 và bảng 3.

Nhận xét để viết:
- Val loss giảm đều cả 20 epoch (box loss 1,535 → 1,267), không có dấu hiệu overfit.
  Từ epoch 17 đến 20, mAP50-95 chỉ tăng 0,005: train thêm không đáng.
- Val 1 000 ảnh cao hơn val đủ khoảng 1,4 điểm mAP50, nhưng đi cùng xu hướng, nên dùng để chọn checkpoint là hợp lý.
- Trên MOT17 nửa sau: IDF1 57,3 → 65,7 %, MOTA 39,6 → 52,7 % (bảng 1). Lý do chính: box toàn thân trùng với cách gán nhãn của MOT17.
- Chèn `docs/figures/detector-compare.jpg` và ghi rõ: frame đó được chọn vì chênh lệch lớn nhất, không phải frame trung bình.

### 4.2 Chạy thử trên sàn 25/11 (AI trên PC, xe qua WiFi)

Nguồn: `outputs/trace_0[1-4].csv`, `outputs/robot_0[1-4].csv`.

| Lần | Thời lượng | FPS | % frame được phép bám | % LOST + VERIFYING | Số lần chọn lại |
|---|---|---|---|---|---|
| 1 | 28 s | 14,5 | 80 % | 19 % | 1 |
| 2 | 57 s | 14,5 | 91 % | 9 % | 2 |
| 3 | 151 s | 14,6 | 52 % | 26 % | 7 |
| 4 | 104 s | 14,6 | 65 % | 22 % | 7 |

Nhận xét: chạy càng lâu, càng đông người thì càng hay mất dấu và phải chọn lại.

### 4.3 Hiệu chỉnh xe thật (27/11)

- Tốc độ: bánh 0,32 trong 2 s đi được ~30 cm. Ở `forward_speed` 0,21 (bánh 0,50) xe chạy ~0,29 m/s.
- Xe hơi lệch phải; vòng camera tự sửa hướng.
- Đáp ứng xoay (log 25/11): 6,25 lần chiều rộng ảnh/s trên mỗi đơn vị chênh bánh, trễ ~4 frame, tương quan 0,93–0,95.

### 4.4 Chạy với xe thật 27/11 (AI trên PC, RTX 3050)

Nguồn: `logs/pc_20261127_185728_*`, `_185940_*`, `_192720_*`.

| Lần | AI chạy trên | FPS | Xử lý 1 frame (trung vị) | Độ trễ ảnh (trung vị) |
|---|---|---|---|---|
| 18:57 | CPU (quên `--device cuda:0`) | 4,5 | 208 ms | 250 ms |
| 18:59 | GPU | 13,8 | 57 ms | 32 ms |
| 19:27 | GPU | 14,5 | 57 ms | 32 ms |

Quan sát: xe đã bám được và dừng khi người dừng. Nhưng **người nghiêng sang trái hay phải là mất dấu**.
Phân tích log từng box (`_dets.csv`) cho ra các nguyên nhân sau:

| Nguyên nhân | Dấu hiệu trong log | Cách sửa |
|---|---|---|
| Nghiêng người, đổi ánh sáng, chỉ có 1 ảnh mẫu | cùng track, khoảng cách 0,38–0,52, vượt ngưỡng 0,38 (người khác ≥ 0,44) | `continuity_distance` 0,45 chỉ cho track đang bám; `auto_views` tự thêm tối đa 3 ảnh mẫu, ảnh mới phải khớp ảnh gốc |
| Ngược sáng, khuất nửa người | detector tự tin 0,14–0,29, không có embedding | `blind_frames` 7 (~0,5 s) |
| YOLO thêm box nửa trên trùng người | Guard tưởng bị che | `drop_part_boxes` |
| Detector bỏ sót người | không có box | PC đổi sang YOLOv8s (27/11), rồi YOLO26s (28/11, mục 5.3) |

**Kết quả chính.** Phát lại video thật (`scripts/replay_log.py`, bỏ đoạn nhấc xe, cùng YOLOv8s):

| | Guard cũ | Guard mới |
|---|---|---|
| % frame được phép bám | 67,3 % | **94,9 %** |
| Số lần mất dấu | 17 | 6 |

Phải ghi rõ: đây là **phát lại offline trên video thật**, chưa phải lần chạy xe mới (xem phần 6).

### 4.5 Mô phỏng vòng kín

Chạy `python scripts/sim_follow.py`: 8 kịch bản, mỗi kịch bản 48 lượt (24 bộ tham số vật lý × 2 seed).

| Kịch bản | Tình huống |
|---|---|
| `stand` | người đứng yên |
| `walk_away` | người đi xa dần |
| `turns` | người đi rẽ |
| `crossing` | có người khác cắt ngang |
| `crowd` | đông người |
| `lookalike` | người mặc giống mục tiêu |
| `sidestep` | mục tiêu chạy khỏi khung |
| `approach` | mục tiêu bước lại gần xe |

Một lượt bị tính trượt khi:
- xe đâm người;
- xe chạy theo người khác;
- xe tiến khi còn cách < 0,9 m;
- xe kết thúc quá gần hoặc quá xa;
- mất hẳn mục tiêu.

| Kịch bản | `guarded` (của nhóm) | `nearest` (không Re-ID, giống các repo mẫu) |
|---|---|---|
| stand | 48 | 48 |
| walk_away | 48 | 48 |
| turns | 43 | 46 |
| crossing | 48 | **10** (38 lượt chạy theo người khác) |
| crowd | 47 | **15** (có va chạm) |
| lookalike | 48 | **16** (có va chạm) |
| sidestep | 48 | 20 |
| approach | 48 | 48 |

Thông điệp chính:
- Không có Re-ID thì xe bám nhầm người và đâm người.
- `guarded` không có lượt nào chạy theo người khác hay đâm người. Các lượt trượt chỉ nằm ở góc tham số cực đoan.
- Chạy lại lệnh trước khi nộp để lấy số mới nhất.

Tối ưu tìm ra nhờ mô phỏng:
- `forward_speed` 0,12 → 0,21.
- Pha COAST: walk_away tăng từ 16/24 lên 24/24.
- Dừng khi đầu bị cắt khỏi khung, để tránh đâm người.

Giới hạn: mô phỏng không có ảnh thật, trượt bánh, pin.

### 4.6 Chạy trên Nano (không cần PC)

- Engine TensorRT FP16 build trên Nano (TRT 7.1). Kiểm tra `PARITY OK` với ONNX trên PC (`python3 -m onboard.check_engines`).
- FPS: 14,3 với YOLOv8n (25/11); 14,3–14,5 với YOLOv8n-pose (27/11).
- Kiểm tra giơ tay (`python3 -m onboard.pose_check`, xe không chạy): PASS.
- Trên xe đã chọn được người và thu được 3 ảnh mẫu. Sau đó mất dấu vì APPEARANCE_MISMATCH: chính là lỗi đã sửa ở 4.4,
  nhưng **bản sửa chưa được đưa lên Nano**.

### 4.7 Video demo

- `docs/media/demo_guard_27-11.mp4` (85 s): hai khung đặt cạnh nhau trên cùng video thật, Guard cũ và Guard mới,
  có tỉ lệ bám tích lũy. Ảnh trích để chèn báo cáo: `docs/media/demo_frame_470.jpg`, `demo_frame_760.jpg`.
- Video gốc từ camera xe: `logs/pc_20261127_192720_raw.mp4`.
- **Quyền riêng tư:** đầu video có người lạ lọt khung. `docs/media/` không được đưa lên git.
  Phải làm mờ mặt người lạ hoặc cắt đoạn đó trước khi đăng.
- Sau lần thử sàn mới, quay thêm cảnh xe chạy bằng điện thoại và ghép với video từ camera xe.

---

## Phần 5. Tối ưu & triển khai thiết bị thật

### 5.1 Hai kiến trúc chạy (nên vẽ hình)

| | AI trên PC (`demo_pc.py --driver jetbot`) | AI trên Nano (`onboard/run.py`) |
|---|---|---|
| Phần cứng AI | RTX 3050 | Jetson Nano, TensorRT FP16 |
| Cần WiFi | Có | Không |
| Chọn người | Bấm chuột | Giơ hai tay, xoay người 8 s để thu ảnh mẫu |
| Detector | YOLO26s | YOLOv8n-pose 288×480 |
| FPS | 13,8–14,5 | 14,3–14,5 |

### 5.2 Các tối ưu đã làm

1. **Băng thông:** stream 480×270, JPEG q60, ~8 KB/frame. Đây là mức tốt nhất đo được trên WiFi yếu.
2. **TensorRT FP16** trên Nano. Engine build tại chỗ (~15–20 phút), có kiểm tra parity.
3. **An toàn ở tầng driver:**
   - Lệnh hết hạn sau 0,4 s; watchdog trên agent.
   - Ảnh cũ hơn 0,35 s thì lệnh bằng 0.
   - Bánh tối đa 0,50. Tăng tốc từ mép vùng chết 0,08, mỗi bước 0,06. Phanh tức thì.
   - Xe khởi động ở SAFE. `Q` / Ctrl+C luôn gửi `/stop`.
4. **An toàn ở tầng nhận dạng:** Guard fail-closed. Track mới vẫn cần ngưỡng chặt 0,30 và 5 frame xác nhận.
5. **Tương thích Nano:** Python 3.6, service systemd tự chạy khi bật nguồn, có `--dry-run`.
6. **Hạ tầng debug và đo:**
   - Mỗi lần chạy tự ghi log và video.
   - `replay_log.py` phát lại offline, sửa thuật toán mà không cần xe.
   - Cache detector + Re-ID cho benchmark MOT17: đo lại một cấu hình mất khoảng 2 phút thay vì 13 phút.
   - Unit test chạy bằng `python -m pytest -q`, không cần GPU, xe hay dữ liệu.

### 5.3 Thử model mạnh hơn trên video thật (28/11)

Cách đo: phát lại cùng video thật 27/11, cùng Guard và controller, chỉ đổi model.
Tái lập: `python scripts/replay_log.py logs/pc_20261127_192720 --weights <model> --reid-model <model>`.

Đoạn đo: frame 17–1096 (sau lần chọn đầu, trước khi nhấc xe). PyTorch trên RTX 3050, thời gian tính cả Re-ID.
"Khoảng cách Re-ID" so với ảnh mẫu đầu tiên: mục tiêu càng thấp và người khác càng cao thì càng dễ tách.

| Detector + Re-ID | ms/frame | % frame được bám | Số lần mất dấu | Mục tiêu p50 / p90 | Người khác p5 / p50 |
|---|---|---|---|---|---|
| YOLOv8s + OSNet-x0.5 (cũ) | ~28 (lượt đầu 61,7 do khởi động CUDA) | 94,9 % | 6 | 0,30 / 0,42 | 0,56 / 0,62 |
| YOLO11s + OSNet-x0.5 | 30,2 | 92,9 % | 7 | 0,30 / 0,41 | 0,55 / 0,61 |
| **YOLO26s + OSNet-x0.5 (chọn)** | 43,0 | **96,9 %** | 6 | 0,29 / 0,41 | 0,54 / 0,60 |
| YOLO11m + OSNet-x0.5 | 49,1 | 96,5 % | 7 | 0,29 / 0,41 | 0,53 / 0,61 |
| YOLOv8s + OSNet-x1.0 | 27,9 | 94,0 % | 5 | 0,39 / 0,51 | 0,58 / 0,64 |

Nhận xét:
- YOLO26s tốt nhất, đã đặt làm mặc định cho chế độ PC (`pc.detector_weights`). Mọi model đều dưới 69 ms/frame,
  nên vẫn theo kịp stream 14,5 FPS.
- Model to hơn (YOLO11m) không hơn YOLO26s.
- OSNet-x1.0 không tốt hơn: khoảng trống giữa mục tiêu p90 và người khác p5 chỉ còn 0,07, so với 0,14 của x0.5.
  Ngưỡng Guard được chỉnh cho x0.5, nên giữ x0.5.
- Bản YOLO26s fine-tune CrowdHuman **chưa** đo trên video này (phần 6).
- Giới hạn: chỉ đo trên **một** video (~1080 frame). Chênh 2 % ≈ 22 frame. Cần đo thêm ở lần thử sàn sau.

Bối cảnh model mới (để viết phần lý thuyết):
- YOLO26 (Ultralytics, 2025–2026): bản s đạt mAP COCO 48,6, so với YOLO11s 47,0. Trên GPU dùng TensorRT, tốc độ tương đương YOLO11.
- Re-ID: các model nhẹ mới hơn OSNet (LightMBN, CDNet) chỉ hơn ~1–2 % trên MSMT17, và không có checkpoint sẵn để dùng ngay.
  OSNet vẫn là lựa chọn phổ biến trong tracking.
- Ràng buộc của Nano: JetPack 4.5 = TensorRT 7.1, Python 3.6. Model có phép tính mới có thể không chuyển sang TensorRT được.
  Muốn đổi model trên Nano phải thử build engine trước.

### 5.4 Train detector trên GPU 4 GB (29/11)

Phần cứng: RTX 3050 Laptop 4 GB VRAM, i5-12500H, 31,6 GB RAM. Các lựa chọn để train nhanh mà kết quả vẫn đúng:

| Vấn đề | Cách làm | Vì sao không làm sai kết quả |
|---|---|---|
| VRAM 4 GB chỉ chứa batch 8 | batch 8 + AMP (FP16) | Ultralytics cộng dồn gradient đến batch danh nghĩa 64 (nbs) và chỉnh weight decay theo đó, nên tối ưu tương đương batch 64 |
| Giải mã JPEG gốc 1000–1500 px là nút cổ chai trên Windows | Thu nhỏ ảnh trước, cạnh dài 640 | Train ở ảnh 640 thì Ultralytics cũng thu về 640; nhãn chuẩn hóa nên không đổi |
| Đánh giá 4 370 ảnh mỗi epoch tốn thời gian | 1 000 ảnh val cố định mỗi epoch; đủ 4 370 ảnh một lần cuối | Chỉ dùng để chọn `best.pt`; số báo cáo lấy ở lần chấm đủ |
| GPU chờ dữ liệu | 8 worker đọc dữ liệu | GPU bận 85–99 % khi bật mosaic |
| Run ngắn 20 epoch | `close_mosaic=5` thay vì mặc định 10 | Mặc định 10 dành cho run 100+ epoch |
| Ảnh có tới 377 người, quá giới hạn 300 box | Ultralytics tự nâng `max_det` lên 377 (val đủ: 310) | Không bị cắt recall khi chấm |

Dừng và train tiếp an toàn:
- `python scripts/train_crowdhuman.py --stop` dừng sau khi epoch hiện tại đã lưu. Ctrl+C hay mất điện chỉ mất epoch đang chạy dở.
- Chạy lại cùng lệnh để train tiếp từ `weights/resume.pt` (giữ optimizer, EMA, lịch learning rate).
- Lý do cần `resume.pt`: Ultralytics ghi đè `last.pt` tại chỗ và xóa optimizer khỏi `last.pt` / `best.pt` khi kết thúc.
  Script chép `last.pt` sang `resume.pt` sau mỗi epoch bằng thao tác ghi nguyên tử, nên `resume.pt` luôn còn nguyên vẹn.
- Đã thử trên một bản train nhỏ: dừng sau epoch 1, chạy lại cùng lệnh thì train tiếp đúng từ epoch 2.

Thời gian thật: 20 epoch trong 3,95 giờ. Phần lớn epoch mất khoảng 6,5 phút (4,8 it/s). Epoch 2, 10 và 13 chậm hơn hẳn
(1,8 it/s, epoch 2 mất 1 giờ 15 phút), nhiều khả năng do ứng dụng khác dùng GPU cùng lúc. Kết quả không bị ảnh hưởng.

---

## Phần 6. Kế hoạch giai đoạn sau

Viết dạng bảng: việc, người phụ trách `[ĐIỀN]`, hạn `[ĐIỀN]`, tiêu chí xong.

1. Đưa bản sửa 27/11 lên Nano, restart service, thử sàn lại.
   Xong khi % frame được bám trên xe thật ≥ 90 %, bằng mức phát lại offline.
2. Đo YOLO26s fine-tune CrowdHuman trên video thật 27/11 (`replay_log.py --weights runs/crowdhuman/yolo26s/weights/best.pt`).
   Chỉ đổi model của chế độ PC nếu ≥ 96,9 % frame được bám (mức của YOLO26s gốc, mục 5.3).
3. Tìm nguyên nhân detector fine-tune kém hơn ở người gần (mục 4.1b): đo nửa sau ở ảnh 960, hoặc train thêm ở ảnh 960–1280.
4. Thử build TensorRT bản detector tốt nhất trên Nano; đổi nếu vẫn ≥ 12 FPS.
5. Thêm kịch bản mô phỏng lấy từ log thật (nghiêng người, ngược sáng) để kiểm tra hồi quy.
6. Quay video demo cuối kỳ từ bên ngoài, làm mờ người lạ.
7. Hoàn thiện báo cáo cuối kỳ và slide.

---

## Phụ lục: lệnh tái lập

```
python -m pytest -q
python scripts/sim_follow.py
python scripts/replay_log.py logs/pc_20261127_192720 --weights yolo26s.pt
python scripts/prepare_crowdhuman.py
python scripts/train_crowdhuman.py --status
python main.py --mode v5_1 --all-sequences --ablation all --detector-confidence 0.10 --image-size 1280 --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/guard_mot17.py --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/make_readme_figures.py
python demo_pc.py --source jetbot --driver jetbot --device cuda:0
```

Tài liệu chi tiết: `README.md`, `docs/ONBOARD.md`, `docs/PLAN_CODE.md`.
