# Hoàng Văn Bảo · Lab Day 20 Track 4

MSSV **2A202603549** · Model Training Optimization

## 1. Bài toán và dữ liệu

KitCheck phân loại từng ô trên ảnh chụp thẳng xuống khay sáu ô thành `empty` (trống), `washer` (vòng đệm), `nut` (đai ốc) hoặc `screw` (vít). Người soạn hàng dùng kết quả để kiểm khay chuẩn gồm 2 vít, 2 vòng đệm, 1 đai ốc và 1 ô trống. Duyệt nhầm khay sai có thể đưa linh kiện thiếu hoặc thừa tới khách hàng. Từ chối nhầm làm nhân viên mất thêm một lượt kiểm.

Ảnh tổng hợp RGB 384 × 256 và nhãn theo giấy phép **CC0-1.0**. Trình sinh được chuyển từ KitCheck Day 18, đổi seed sinh ảnh thành `202620` và thiết kế ba nguồn test mới. Mỗi nguồn mô phỏng một tổ hợp vật liệu khay, bề mặt, hướng sáng và hình dạng linh kiện. Mọi ảnh từ cùng một thiết lập nằm trong cùng split. Kiểm tra SHA-256 xác nhận 128 ảnh khác nhau. [Trình sinh và nguồn Day 18](tools/kitcheck_data.py)

| Tập | Nguồn | Ảnh khay | Ô trống | Vòng đệm | Đai ốc | Vít | Tổng số ô |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 8 | 80 | 112 | 136 | 104 | 128 | 480 |
| Validation | 3 | 24 | 30 | 45 | 30 | 39 | 144 |
| Test | 3 | 24 | 30 | 45 | 30 | 39 | 144 |

Metric chính là **accuracy theo ô**, tức số ô dự đoán đúng chia tổng số ô. **Macro-F1** là trung bình F1 của bốn lớp, mỗi lớp có trọng số bằng nhau. Số khay duyệt nhầm và từ chối nhầm được ghi thêm để theo dõi ảnh hưởng tới quy trình đóng gói.

## 2. Baseline

CNN khởi tạo ngẫu nhiên, gồm ba lớp tích chập và một lớp phân loại, tổng cộng **6.268 tham số**. Mỗi ô được bỏ viền 12 px, chuyển sang ảnh xám 40 × 40, trừ trung vị mức xám riêng của ô và chia cho 128. Baseline dùng AdamW, LR thực tế **0,003 ở cả 24 epoch**, weight decay `0.001`, batch 48 và cross-entropy. Mỗi run chọn checkpoint có accuracy validation cao nhất, ưu tiên macro-F1 cao hơn khi hòa rồi ưu tiên epoch sớm hơn.

`base_s0` chạy **0,066 phút** trên CPU. Checkpoint epoch 20 đạt **104/144 ô đúng (72,22%)**, **macro-F1 69,76%** và cross-entropy validation **0,5590**. Lệnh sau khi sinh train và validation là `python tools/kitcheck_train.py train base_s0`. [Thông số và thời lượng](runs/base_s0/run.json) · [Log từng epoch](runs/base_s0/results.csv) · [Kết quả validation](runs/base_s0/eval_val.json)

## 3. Chẩn đoán

Train loss giảm từ **1,3332** xuống **0,3523** trong 24 epoch. Từ epoch 20 đến 24, accuracy train tăng từ **84,17%** lên **85,63%**, còn accuracy validation giảm từ **72,22%** xuống **68,06%** và loss validation tăng từ **0,5590** lên **0,5805**. Đường train vẫn cải thiện trong khi validation dao động. Đây là dấu hiệu mô hình bắt đầu học kém tổng quát ở cuối lượt train. Trong 30 ô đai ốc, baseline đọc đúng 7 và đọc nhầm 19 ô thành vòng đệm.

![Đường cong loss, accuracy, macro-F1 và LR của baseline, đánh dấu epoch 20](runs/base_s0/n20_curves.png)

1. `sand-foam/board-04`, ô 6. Đai ốc bị đọc thành vòng đệm với điểm softmax **89,62%**. Lỗ tròn ở giữa nổi rõ, còn ranh giới lục giác tối và dễ bị bỏ qua khi thu ảnh.
2. `navy-polymer/board-06`, ô 1. Vít ngắn nằm chéo bị đọc thành đai ốc với điểm **70,82%**. Hai vật có hình khác nhau, nên đây là ca phù hợp để kiểm tra độ nhạy của CNN với hướng vật trong ô.
3. `steel-jig/board-07`, ô 1. Vòng đệm răng cưa bị đọc thành vít với điểm **43,22%**. Biên vật có độ tương phản thấp trên khay xám và mô hình phân vân dù vật vẫn nhìn ra được ở ảnh gốc.

![Ba ví dụ dự đoán sai trên validation của base_s0](figures/val-errors.png)

- **H1 · Lịch LR.** LR nhỏ dần về cuối có thể giảm dao động validation trong cùng ngân sách 24 epoch.
- **H2 · Xoay ảnh.** Xoay ô trong train có thể giúp CNN nhận dạng theo hình dáng qua nhiều góc, đặc biệt ở lớp vít.
- **H3 · Label smoothing.** Làm mềm nhãn có thể giúp học ranh giới giữa các lớp dễ nhầm khi baseline gán điểm cao cho một số dự đoán sai. Dùng accuracy và macro-F1 để đo chất lượng phân loại.

## 4. Thí nghiệm

Ở seed 0, mỗi kỹ thuật chỉ thay đổi một yếu tố so với `base_s0`. Các run dùng cùng ảnh gốc, model, optimizer, batch, số epoch và quy tắc chọn checkpoint. Cùng seed nghĩa là cùng khởi tạo và thứ tự minibatch. Phép xoay dùng bộ sinh ngẫu nhiên riêng với góc lấy đều từ 0°, 90°, 180° và 270°, chỉ áp dụng trong train. Thời lượng gồm cập nhật mô hình và chấm train/validation từng epoch, tính sau khi ảnh đã được đưa vào bộ nhớ.

| Run | Thay đổi so với baseline cùng seed | Giả thuyết | Accuracy val | Macro-F1 val | Epoch tốt nhất | Phút | Kết quả |
|---|---|---|---:|---:|---:|---:|---|
| `base_s0` | LR hằng 0,003 | — | 72,22% | 69,76% | 20 | 0,066 | Mốc seed 0 |
| `cosine_s0` | Cosine 0,003 → 0,00015 | H1 | 63,19% | 60,43% | 18 | 0,065 | Accuracy giảm 9,03 điểm % |
| `rot90_s0` | Xoay bội số của 90° | H2 | 79,17% | 77,05% | 21 | 0,067 | Accuracy tăng 6,94 điểm % |
| `smooth_s0` | Label smoothing 0,08 | H3 | 73,61% | 72,88% | 24 | 0,070 | Accuracy tăng 1,39 điểm % |
| `base_s1` | LR hằng 0,003 | — | 74,31% | 68,71% | 19 | 0,066 | Mốc seed 1 |
| `rot90_s1` | Xoay bội số của 90° | H2 | 76,39% | 76,45% | 21 | 0,070 | Accuracy tăng 2,08 điểm % |
| `base_s2` | LR hằng 0,003 | — | 75,00% | 72,40% | 23 | 0,072 | Mốc seed 2 |
| `rot90_s2` | Xoay bội số của 90° | H2 | 77,08% | 74,60% | 24 | 0,073 | Accuracy tăng 2,08 điểm % |

Ở epoch 24, `cosine_s0` có train accuracy **79,17%** so với **85,63%** của baseline. LR giảm sớm có thể đã hạn chế tiến độ học trong lịch 24 epoch này. Phép xoay giúp số vít đoán đúng tăng từ **34/39** lên **39/39** ở seed 0. Với `smooth_s0`, F1 lớp đai ốc tăng từ **30,43%** lên **55,74%**, trong khi F1 ô trống giảm từ **100%** xuống **84,51%**. Mức cải thiện macro-F1 của smoothing mới dựa trên một seed.

![Accuracy và macro-F1 trên validation của tám run](runs/val_bars.png)

## 5. So sánh công bằng

Baseline: base

Cấu hình chốt: rot90

Chọn kỹ thuật theo accuracy validation của seed 0 trong ba kỹ thuật đã sàng lọc, với macro-F1 làm tiêu chí phụ. Sau đó chạy lại baseline và `rot90` trên seed 1 và 2 để kiểm tra hướng hiệu ứng. Khóa checkpoint epoch 21 của `rot90_s0` theo quy tắc giữ seed 0 để đo test. [Hồ sơ khóa từ validation](runs/selection.json)

| Seed | Accuracy baseline | Accuracy rot90 | Δ Accuracy (điểm %) | Macro-F1 baseline | Macro-F1 rot90 | Δ Macro-F1 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 72,22% | 79,17% | +6,94 | 69,76% | 77,05% | +7,30 |
| 1 | 74,31% | 76,39% | +2,08 | 68,71% | 76,45% | +7,74 |
| 2 | 75,00% | 77,08% | +2,08 | 72,40% | 74,60% | +2,20 |
| Trung bình hiệu | | | **+3,70** | | | **+5,75** |
| Khoảng min–max | | | **[+2,08; +6,94]** | | | **[+2,20; +7,74]** |

`tools/compare.py` tính hiệu từ số gốc trước khi làm tròn. Cả hai khoảng min–max đều nằm trên 0. Hai seed xác nhận có mức tăng accuracy nhỏ hơn seed dùng để chọn kỹ thuật. Ba cặp seed cho thấy hướng cải thiện nhất quán trên validation này. Phép kiểm sign-flip hai phía cho `p = 0,250` ở cả hai metric, là giá trị nhỏ nhất có thể với ba cặp. Kết quả còn quá ít seed để ước lượng một khoảng tin cậy đáng tin cậy. [Ghép cặp accuracy](runs/compare_base_vs_rot90_val_acc.json) · [Ghép cặp macro-F1](runs/compare_base_vs_rot90_val_macro_f1.json)

## 6. Ngưỡng

Mỗi ô có đúng một trong bốn nhãn, nên lấy `argmax` của bốn logit. Khi cả sáu ô đã có nhãn, hệ thống so số lượng từng loại với định mức. Thí nghiệm dùng cùng quy tắc này cho tất cả run và split.

Trên validation, `rot90_s0` duyệt nhầm **0/18** khay sai thành phần và từ chối nhầm **5/6** khay đủ. Với người đóng gói, số liệu này phù hợp để dùng các nhãn dự đoán làm gợi ý trong lúc kiểm khay bằng tay. Điểm softmax trong hình lỗi chỉ mô tả độ tin cậy của dự đoán được hiển thị.

## 7. Test (một lần)

Sau khi khóa `rot90_s0` epoch 21 và quy tắc `argmax`, mình sinh 24 ảnh thuộc ba nguồn test riêng rồi đánh giá **1 lần**. Kết quả là **115/144 ô đúng (79,86%)** và **macro-F1 79,72%**. So với validation của cùng checkpoint, accuracy tăng **0,69 điểm %** (thêm 1 ô đúng) và macro-F1 tăng **2,67 điểm %**. Kết quả theo nguồn dao động từ **34/48** tại `ivory-composite` đến **42/48** tại `bronze-rubber`, nên tỷ lệ gộp phụ thuộc vào độ khó của các nguồn đã sinh. [Log test](runs/TEST_LOG.txt) · [Kết quả và ma trận nhầm lẫn](runs/rot90_s0/eval_test.json)

Ở mức khay, mô hình quyết định đúng **17/24**, duyệt nhầm **1/18** khay sai thành phần và từ chối nhầm **6/6** khay đủ. Có **15** đai ốc bị nhầm thành vòng đệm và **10** lỗi theo chiều ngược lại. Kết quả cho thấy cần kiểm tay trước khi xác nhận đóng gói.

## 8. Hạn chế và bước tiếp

Ba seed dùng chung 24 ảnh validation thuộc ba nguồn. Kết quả ghép cặp mô tả biến thiên do seed trên ba nguồn đó. Các ô trong cùng một khay chịu chung ánh sáng và nền, nên số ảnh khay và số nguồn cũng quan trọng khi đánh giá độ ổn định.

Ảnh sinh có lưới cố định và tối đa một vật mỗi ô. Góc chụp nghiêng, vật chồng lên nhau hoặc ánh phản chiếu từ kim loại thật có thể làm tăng lỗi. Nếu có 500 ảnh gán nhãn, mình sẽ ưu tiên thu ảnh thật từ nhiều ca làm việc và giữ riêng ít nhất một ca chụp mới. Phép đo tiếp theo sẽ theo dõi tỷ lệ duyệt nhầm theo khay và nhầm lẫn vòng đệm–đai ốc theo ánh sáng.

## 9. Cách chạy lại

Chạy từ thư mục gốc với Python **3.12.16**. Bài chạy trên **Windows 11**, Intel Core **i7-1360P**, PyTorch **2.15.0+cpu** với 3 luồng, NumPy **2.5.4** và Pillow **13.0.0**. PyYAML dùng cho công cụ ghép cặp của lab. `data/replay/` lưu kết quả tái lập bên ngoài `runs/` của bài nộp.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
python -m pip install "numpy==2.5.4" "pillow==13.0.0" "pyyaml==6.0.4"

python tools/kitcheck_data.py --splits train val
python tools/kitcheck_train.py --runs-dir data/replay/runs train base_s0
python tools/kitcheck_figures.py --diagnose --runs-dir data/replay/runs --figures-dir data/replay/figures
python tools/kitcheck_train.py --runs-dir data/replay/runs train cosine_s0 rot90_s0 smooth_s0
python tools/kitcheck_train.py --runs-dir data/replay/runs confirm

python tools/compare.py --a "data/replay/runs/base_s*" --b "data/replay/runs/rot90_s*" --metric acc --out-dir data/replay/runs
python tools/compare.py --a "data/replay/runs/base_s*" --b "data/replay/runs/rot90_s*" --metric macro_f1 --out-dir data/replay/runs
python tools/kitcheck_figures.py --compare --runs-dir data/replay/runs

python tools/kitcheck_train.py --runs-dir data/replay/runs lock
python tools/kitcheck_data.py --splits test --selection data/replay/runs/selection.json
python tools/kitcheck_train.py --runs-dir data/replay/runs test
python -X utf8 verify.py
```

`confirm` tự chọn kỹ thuật thắng seed 0 và chạy hai seed ghép cặp còn lại. Khi tái lập bằng phần cứng hoặc phiên bản thư viện khác, lấy tên kỹ thuật từ các số validation mới trước khi chạy hai lệnh `compare.py`. Trên môi trường ban đầu, mình chạy lại cả tám run và đối chiếu được toàn bộ số validation lẫn metric từng epoch, trừ thời gian chạy. `verify.py` kiểm hồ sơ nộp ở `runs/`, với `-X utf8` để in tiếng Việt trong terminal Windows. [Mã train và đánh giá](tools/kitcheck_train.py) · [Mã tạo hình](tools/kitcheck_figures.py)
