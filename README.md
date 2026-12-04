<div align="center">

# JetBot bám theo người

**Robot một camera bám đúng một người được chọn, và tự dừng khi không chắc người trước mặt là ai**

Đồ án CS532 · NVIDIA JetBot

[![Re-ID: OSNet-x0.5 + ByteTrack](docs/badges/reid.svg)](src/reid/)
[![Safety: Identity Guard, fail-closed](docs/badges/guard.svg)](src/following/guarded_lock.py)
[![Platform: Jetson Nano, TensorRT FP16](docs/badges/nano.svg)](onboard/)

[Cấu hình demo](#demo) · [Chạy trên Nano](docs/ONBOARD.md) · [Kết quả](#benchmark) · [Ví dụ](#example) · [Chạy lại](#setup)

</div>

## Bài toán

Người dùng chọn một người, robot đi theo người đó với mục tiêu dừng khi còn cách họ xấp xỉ 1 m. Khó ở chỗ khung hình hiếm khi chỉ có một người: có người cắt ngang, người bị che, người quay lưng hay đi vào chỗ tối. Một tracker thông thường sẽ gán lại ID và robot chạy theo người khác mà không biết.

Nhóm xử lý bằng cách tách hai việc: **tracker** đoán ai là ai từ frame này sang frame khác, còn **Identity Guard** so ngoại hình với ảnh mẫu của người đã chọn và chỉ cho robot chạy khi xác minh được. Không xác minh được thì lệnh chạy bằng 0 (fail-closed). Đổi lại, robot dừng nhiều hơn.

![Ảnh MOT17-10: khung xanh là người được chọn, Guard đã xác minh nên robot được phép chạy. Khung xám là những người khác mà detector thấy.](docs/figures/hero.jpg)

## Phương pháp

| Thành phần | Cách làm |
|---|---|
| **Phát hiện người** | Demo trên PC dùng YOLO26s gốc. Bản fine-tune v1 học từ box toàn thân của CrowdHuman, kể cả phần bị che. [Script train](scripts/train_crowdhuman.py) |
| **Gán ID theo thời gian** | ByteTrack ghép cả box có điểm thấp, nên ID ít bị đứt khi người bị che một phần. [Cấu hình](configs/bytetrack_custom.yaml) |
| **Nhận dạng lại** | OSNet-x0.5 (pretrained MSMT17) biến mỗi người thành vector 512 chiều. V5 trộn khoảng cách ngoại hình với chuyển động. V5.1 chỉ giữ ảnh mẫu có chất lượng crop đủ tốt. [Mã nguồn](src/identity/) |
| **Identity Guard** | Giữ ảnh mẫu của người đã chọn. Mỗi frame trả về TRACKING, LOST, VERIFYING, REACQUIRED hoặc STOPPED; chỉ TRACKING và REACQUIRED được chạy. Track mới phải khớp ngưỡng chặt 5 frame liên tiếp. [Mã nguồn](src/following/guarded_lock.py) |
| **Điều khiển** | Xe giảm lệnh xoay khi mục tiêu gần tâm ảnh và đợi độ lệch ổn định trước khi đổi hướng. Xe giữ vị trí khi mục tiêu ở quá gần. [Controller](src/following/controller.py) · [Driver](src/following/jetbot_driver.py) |

<a id="demo"></a>

## Cấu hình demo

| Chế độ | Cấu hình | Chọn mục tiêu |
|---|---|---|
| AI trên PC | JetBot gửi ảnh MJPEG 480×270 qua Wi-Fi và nhận lệnh bánh. PC chạy YOLO26s gốc (`yolo26s.pt`), ByteTrack và OSNet-x0.5. | Bấm vào người cần bám trong dashboard. |
| AI trên Nano | Jetson Nano chạy YOLOv8n-pose 288×480 và OSNet-x0.5 bằng TensorRT FP16, với FPS tham chiếu khoảng 14. | Người cần bám giơ cả hai tay trước camera ở chế độ `guarded`. |

Cấu hình và hướng dẫn vận hành nằm trong [`configs/jetbot.yaml`](configs/jetbot.yaml) và [hướng dẫn chạy trên Nano](docs/ONBOARD.md).

### Cơ chế SAFE trên PC

- Dashboard khởi động ở `SAFE` và giữ lệnh hai bánh bằng 0. Nhấn `M` để cho phép xe chạy.
- Khi Guard chuyển sang `LOST` hoặc `VERIFYING`, PC gửi lệnh dừng. Dashboard tự về `SAFE` khi Guard vào `STOPPED` do mất dấu quá hạn (mặc định 10 giây), khi thiếu ảnh camera khoảng 1 giây hoặc khi agent mất xác nhận lệnh trong khoảng đó.
- Khi kết nối đã ổn định, nhấn lại `M` để cho phép chạy. Nếu Guard đã vào `STOPPED`, chọn lại mục tiêu trước.
- Log theo dõi yêu cầu dừng qua `STOP_REQUEST`, `STOP_SEND` và `STOP_ACK` với cùng mã lệnh. `STOP_ACK` xác nhận agent đã nhận lệnh. Nếu chưa có xác nhận, log ghi `STOP_UNCONFIRMED` và PC thử gửi lại.

## Dữ liệu và cách chia tập

**MOT17** (7 chuỗi train, bản FRCNN, 5 316 frame có ground truth) dùng để chấm tracking và quyết định của Guard. Mỗi chuỗi được chia đôi theo thời gian, giống quy trình val-half của ByteTrack: tracker chạy riêng từng nửa, mọi lựa chọn cấu hình làm trên nửa đầu, số báo cáo lấy ở nửa sau. [Đọc dữ liệu](src/data/mot17.py) · [Cache detector và Re-ID](src/evaluation/inference_cache.py)

**CrowdHuman** chỉ dùng để fine-tune detector. Không có ảnh nào của MOT17 được đưa vào train.

| Dữ liệu | Dùng để | Train | Chọn checkpoint | Chấm điểm |
|---|---|---|---|---|
| CrowdHuman | Fine-tune YOLO26s v1, 1 lớp người, box toàn thân | 15 000 ảnh · 339 565 người | 1 000 ảnh val cố định | 4 370 ảnh val · 99 481 người |
| MOT17 nửa đầu | Chọn detector, kích thước ảnh, ngưỡng | — | 7 chuỗi | — |
| MOT17 nửa sau | Báo cáo | — | — | 7 chuỗi |

Bản v1 fine-tune 20 epoch ở ảnh 640 trên RTX 3050 Laptop 4 GB trong 3,95 giờ. Trên toàn bộ val CrowdHuman, bản v1 đạt **mAP50 0,859** và **mAP50-95 0,553**.

<a id="benchmark"></a>

## Kết quả

[![Detector v1: YOLO26s + CrowdHuman](docs/badges/detector.svg)](scripts/train_crowdhuman.py)

Hai bảng MOT17 dưới đây so sánh YOLO26s gốc với detector fine-tune CrowdHuman **v1**.

**IDF1** đo mức giữ đúng ID suốt chuỗi. **MOTA** gộp người bị bỏ sót, box sai và lần đổi ID. **Khóa nhầm** là tỉ lệ frame mà ID đang khóa nằm trên người khác, tức rủi ro robot đi theo nhầm người. Số dưới đây là nửa sau MOT17, gộp cả 7 chuỗi, detector ở confidence 0,10 và ảnh 1280.

| Detector | Cách ghép danh tính (V5.1) | IDF1 ↑ | MOTA ↑ | IDSW ↓ | Khóa nhầm ↓ |
|---|---|---:|---:|---:|---:|
| YOLO26s gốc (COCO) | Chỉ ngoại hình | 55,3% | 39,6% | 220 | 29,0% |
| YOLO26s gốc (COCO) | Chỉ chuyển động | 55,6% | 39,6% | **201** | 25,8% |
| YOLO26s gốc (COCO) | Trộn cố định | 57,3% | 39,6% | 226 | 14,7% |
| YOLO26s gốc (COCO) | Trộn thích nghi | 57,3% | 39,6% | 223 | 15,5% |
| YOLO26s + CrowdHuman (v1) | Chỉ ngoại hình | 62,7% | 52,6% | 262 | 32,2% |
| YOLO26s + CrowdHuman (v1) | Chỉ chuyển động | 63,6% | **52,7%** | 234 | 25,8% |
| YOLO26s + CrowdHuman (v1) | Trộn cố định | 65,5% | **52,7%** | 256 | **14,3%** |
| YOLO26s + CrowdHuman (v1) | Trộn thích nghi | **65,7%** | **52,7%** | 255 | **14,3%** |

Fine-tune trên CrowdHuman tăng **IDF1 thêm 8,4 điểm** và **MOTA thêm 13,1 điểm** (trộn thích nghi), vì detector thấy được nhiều người bị che hơn. Trộn ngoại hình với chuyển động giảm khóa nhầm khoảng một nửa so với chỉ dùng một nguồn, ở cả hai detector. IDSW tăng khi detector tốt hơn vì có thêm người được theo dõi.

![Cùng một frame MOT17-04. Khung xanh là người detector thấy, khung đỏ là người bị bỏ sót. Model gốc thấy 24/50 người, model fine-tune thấy 41/50.](docs/figures/detector-compare.jpg)

Frame trên được chọn vì có chênh lệch lớn nhất giữa hai model, nên không đại diện cho mức trung bình. Mức trung bình nằm ở bảng phía trên.

### Quyết định của Guard

Mỗi người trong ground truth lần lượt được chọn như khi bấm chuột. Từ đó đến khi người đó rời khung, phép đo chấm frame nào robot được chạy và chạy theo ai. **Bám nhầm** là số frame chạy theo người khác chia cho số frame được chạy. **Độ phủ** là số frame chạy đúng người chia cho số frame người đó có trong ground truth. [Script đo](scripts/guard_mot17.py)

| Detector | Cách bám | Bám nhầm ↓ | Độ phủ ↑ | Bám nhầm, người cao ≥ 1/3 khung ↓ | Độ phủ, người cao ≥ 1/3 khung ↑ |
|---|---|---:|---:|---:|---:|
| YOLO26s gốc | Chỉ theo ID ByteTrack | 17,8% | 47,3% | 9,0% | 59,5% |
| YOLO26s gốc | Guard như trên xe | 13,4% | 35,1% | **7,4%** | 38,5% |
| YOLO26s + CrowdHuman (v1) | Chỉ theo ID ByteTrack | 17,3% | **54,7%** | 15,3% | **66,6%** |
| YOLO26s + CrowdHuman (v1) | Guard như trên xe | **7,8%** | 30,5% | 12,9% | 19,7% |

Với detector fine-tune, Guard giảm bám nhầm từ 17,3% xuống **7,8%** trên 252 người. Nhóm người cao từ 1/3 khung trở lên gần với tầm nhìn của robot nhất, nhưng chỉ có khoảng 50 người, và ở nhóm này detector fine-tune lại kém detector gốc. Vì vậy robot vẫn dùng YOLO26s gốc cho tới khi đo lại trên video từ camera xe.

<a id="example"></a>

## Ví dụ trên cùng một người

Người mặc áo đen trong MOT17-10 được chọn ở frame 328, frame đầu của nửa sau. Camera cầm tay di chuyển, và người này bị người khác che khuất. Ba khung dưới lấy từ đúng lần đo trong bảng trên, với detector fine-tune.

![Ba khung MOT17-10. Khung 1: Guard xác minh được nên robot chạy. Khung 2: người bị che, Guard cho dừng. Khung 3: ID của ByteTrack đã nằm trên người khác, robot vẫn dừng.](docs/figures/guard-example.jpg)

| Frame | Chỉ theo ID ByteTrack | Guard như trên xe |
|---|---|---|
| 368 | Đúng người | TRACKING, được chạy |
| 419 | Đúng người | LOST, dừng vì không xác minh được |
| 522 | **Sai người** | LOST, dừng |
| Cả đoạn (326 frame) | 94 frame đúng, **179 frame sai** | 78 frame đúng, **0 frame sai** |

Guard không bao giờ chạy theo người khác trong đoạn này. Cái giá là robot đứng yên trong phần lớn thời gian còn lại, vì người đã chọn không còn đủ rõ để xác minh.

<a id="setup"></a>

## Chạy lại

Chạy trên Windows với GPU NVIDIA, từ thư mục gốc của repo. Cài PyTorch bản CUDA hợp với GPU trước. MOT17 đặt ở `data/datasets/MOT17/`, CrowdHuman tải về `data/downloads/crowdhuman/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-reid.txt -r requirements-dev.txt
python scripts/download_reid_weights.py --model osnet_x0_5_msmt17
python -m pytest -q

# Fine-tune detector v1: dừng an toàn bằng --stop, chạy lại cùng lệnh để train tiếp
python scripts/prepare_crowdhuman.py
python scripts/train_crowdhuman.py --data data/datasets/crowdhuman_640/crowdhuman.yaml --name yolo26s --epochs 20 --freeze 0 --optimizer auto --lr0 0.01

# Bảng kết quả ở trên (nửa sau MOT17)
python main.py --mode v5_1 --all-sequences --ablation all --detector-confidence 0.10 --image-size 1280 --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/guard_mot17.py --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/make_readme_figures.py
```

| Muốn chạy | Bắt đầu ở đây |
|---|---|
| Bám người với xe thật, AI trên PC | `python demo_pc.py --source jetbot --driver jetbot --device cuda:0`, cấu hình ở [`configs/jetbot.yaml`](configs/jetbot.yaml) |
| Bám người với AI chạy ngay trên Nano | [Hướng dẫn on-board](docs/ONBOARD.md) |
| Phát lại video thật qua toàn bộ pipeline | `python scripts/replay_log.py logs/pc_<giờ>` ([script](scripts/replay_log.py)) |
| Mô phỏng vòng kín 8 kịch bản, không cần xe | `python scripts/sim_follow.py` ([script](scripts/sim_follow.py)) |

Ảnh minh họa lấy từ [MOT17](https://motchallenge.net/data/MOT17/) (Milan et al., 2016), giấy phép CC BY-NC-SA 3.0. [CrowdHuman](https://www.crowdhuman.org/) chỉ dùng cho nghiên cứu phi thương mại; repo không chứa ảnh của bộ này.
