# Báo cáo Day 24 · AV

- **Họ tên:** Nguyễn Minh Triết · **MSSV:** 2A202603995 · **Lớp:** K5 L3 · Track 4
- **Môi trường:** Python 3.12.10, NumPy 2.5.5, Windows, mô phỏng 2D AI20K-AV-SIM (FusionNight)
- **Lời giải:** `src/av/av_lab/solution.py`, `solution_sha = 10ae00fc680e` (dùng cho A, B, C, diagnose và reveal)
- **Commit chẩn đoán trước reveal:** `74d8e0b` ("docs: record diagnosis before reveal"). Diagnose ghi lúc 15:48:34, reveal lúc 15:49:29 (10/12/2026, UTC+7)
- **Kết quả:** `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, nhật ký `src/av/results/runs.csv`
- **Verifier** (`python verify.py --mssv 2A202603995 --rerun`): tất cả mục quy trình và tái lập PASS; một `WARN` ở độ đúng chẩn đoán (0,50 < 0,75), phân tích ở mục C. Chỉ số eval do verifier tổng hợp:

| Chỉ số (eval) | Giá trị | Ngưỡng | Trạng thái |
|---|---:|---:|---|
| RMSE vị trí (m) | 0,611 | ≤ 0,894 | PASS |
| MOTA | 0,808 | ≥ 0,677 | PASS |
| HOTA | 0,697 | ≥ 0,560 | PASS |
| IDF1 | 0,890 | ≥ 0,703 | PASS |
| NIS/dof | 1,055 | [0,6; 1,6] | PASS |
| NIS trong dải | 0,965 | ≥ 0,762 | PASS |
| NEES trong dải | 0,761 | ≥ 0,540 | PASS |
| FDE@6 s (m) | 1,338 | ≤ 1,775 | PASS |
| Độ đúng chẩn đoán | 0,50 | ≥ 0,75 | WARN |

**Dùng AI:** TODO 1–8, nội dung ba dự đoán A/B/C và bản nháp báo cáo được soạn với sự hỗ trợ của Claude (Anthropic). Tôi đã chạy toàn bộ lệnh, kiểm tra kết quả và chịu trách nhiệm giải thích lời giải. Ngưỡng chẩn đoán ở TODO 8 được hiệu chỉnh trên seed sạch và seed lỗi ngẫu nhiên tự sinh, không dùng seed eval của tôi.

## A · Lag và độ tươi

**Dự đoán (ghi 15:21:07, trước lần chạy A lúc 15:45):** dùng timestamp với lag nhỏ hơn độ trễ LiDAR (0,10 s) sẽ làm số đo LiDAR bị bỏ, RMSE cao; điểm gãy ở lag khoảng 0,10–0,15 s; lag lớn hơn chỉ trả giá về độ tươi. Dùng giờ đến sẽ lệch khoảng v·Δt = 11 m/s × 0,1 s ≈ 1,1 m, nên RMSE cao hơn timestamp và tỉ lệ NIS trong dải giảm rõ.

**Kết quả** (trung bình theo seed; tuning là 4 seed sạch, eval là 4 seed có lỗi ẩn; RMSE tính bằng m, vận tốc bằng m/s):

| Split | Gán thời gian | Lag (s) | RMSE vị trí | RMSE vận tốc | NIS/dof | NIS trong dải | NEES trong dải | MOTA | HOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | timestamp | 0,00 | 0,616 | 0,430 | 1,066 | 0,960 | 0,751 | 0,894 | 0,740 | 0,925 |
| tuning | **timestamp (chọn)** | **0,05** | **0,592** | 0,428 | 1,067 | 0,960 | 0,756 | 0,855 | 0,742 | 0,923 |
| tuning | timestamp | 0,10 | 0,599 | 0,422 | 1,005 | 0,959 | 0,737 | 0,845 | 0,735 | 0,917 |
| tuning | timestamp | 0,15 | 0,609 | 0,427 | 1,007 | 0,959 | 0,722 | 0,875 | 0,734 | 0,922 |
| tuning | timestamp | 0,25 | 0,629 | 0,437 | 1,007 | 0,959 | 0,706 | 0,832 | 0,714 | 0,910 |
| tuning | timestamp | 0,40 | 0,636 | 0,440 | 1,007 | 0,959 | 0,700 | 0,850 | 0,701 | 0,912 |
| tuning | giờ đến | 0,15 | 0,662 | 0,425 | 1,081 | 0,961 | 0,605 | 0,859 | 0,690 | 0,908 |
| eval | timestamp | 0,05 | 0,713 | 0,450 | 1,059 | 0,959 | 0,723 | 0,709 | 0,646 | 0,827 |

- **Tiêu chí chọn:** RMSE vị trí trung bình nhỏ nhất trên tuning, do runner tự chọn. Kết quả là timestamp, lag 0,05 s (0,592 m). Trên eval, cùng cấu hình cho RMSE 0,713 m và MOTA 0,709. Eval kém hơn tuning chủ yếu vì eval có lỗi cảm biến ẩn, còn tuning A/B thì sạch, nên hai split không cùng điều kiện.
- **Số đo bị bỏ:** `n_late = 0` ở mọi cấu hình. Không có số đo nào bị loại, nên không có "điểm gãy" ở 0,10 s như tôi dự đoán. Cơ chế nằm trong `Tracker.predict` (`scaffold.py`): khi `dt ≤ 0` thì hàm không làm gì. Một số đo LiDAR tới muộn hơn số đo radar mới hơn vẫn được cập nhật, nhưng vào trạng thái hiện tại của bộ lọc, vốn chỉ "mới hơn" tối đa khoảng 0,05 s (chênh lệch độ trễ giữa LiDAR 0,10 s và radar 0,05 s). Sai số do việc này nhỏ, nên lag 0 (0,616 m) chỉ kém lag 0,05 s (0,592 m) 0,024 m.
- **Lag lớn hơn:** RMSE tăng đều từ 0,592 (lag 0,05) lên 0,636 m (lag 0,40), NEES trong dải giảm từ 0,756 xuống 0,700, HOTA giảm từ 0,742 xuống 0,701. Lý do: bộ lọc chỉ dùng dữ liệu tới thời điểm tk − lag, rồi phải ngoại suy CV thêm "lag" giây để báo ước lượng tại tk. Đây là cái giá của độ tươi. MOTA không đơn điệu (cao nhất ở lag 0 với 0,894) vì MOTA nhạy với việc track mới được xác nhận sớm hay muộn, không đo độ chính xác vị trí.
- **Phép tính v·Δt và đối chiếu:** nếu tính theo tốc độ tuyệt đối thì dùng giờ đến làm LiDAR lệch 11 m/s × 0,10 s = 1,1 m. Thực tế RMSE chỉ tăng 0,662 − 0,609 = 0,053 m so với timestamp ở cùng lag 0,15 s. Lý do là số đo là vị trí *tương đối* so với ego. Khi gán nhầm thời điểm, phần ego đã đi được (v_ego·Δt) và phần mục tiêu đã đi được (v_tgt·Δt) gần như triệt tiêu nhau. Sai lệch còn lại xấp xỉ (v_tgt − v_ego)·Δt: với chênh lệch tốc độ khoảng 1–2 m/s thì chỉ còn 0,1–0,2 m. Tín hiệu rõ nhất của việc dùng giờ đến là **NEES trong dải giảm từ 0,722 xuống 0,605**: bộ lọc tự tin quá mức so với sai số thật. Trong khi đó NIS trong dải gần như không đổi (0,959 so với 0,961), vì R của số đo đủ lớn để che sai lệch nhỏ.
- **Đối chiếu dự đoán:** *sai* về cơ chế bỏ số đo và về vị trí điểm gãy. *Đúng hướng nhưng sai độ lớn* về giờ đến (dự đoán khoảng 1,1 m, thực tế khoảng 0,05 m), vì tôi đã dùng tốc độ tuyệt đối thay cho tốc độ tương đối. *Sai* về NIS: NIS trong dải không giảm rõ, chỉ NEES giảm.

## B · Quỹ đạo và quyết định

**Dự đoán (ghi 15:21:07, trước lần chạy B lúc 15:45):** ở FDE@1 s ba mô hình chênh dưới 0,5 m; ở FDE@6 s CV và CTRV sai lớn, CTRV có thể tệ hơn CV vì ω nhiễu bị khuếch đại theo horizon; đa mode có minFDE thấp nhất; brier-minFDE cao hơn minFDE do prior giữ làn 0,8; p* chọn được thấp (0,1–0,2).

**Bảng ADE/FDE** (m, trung bình theo seed; ADE tính trên toàn bộ lưới 0,5–6 s; miss khi FDE@6 s > 2 m; lag 0,05 s đã chốt ở A):

| Split | Mô hình | ADE | FDE@1 s | FDE@3 s | FDE@6 s | Miss rate | minFDE@6 s | brier-minFDE@6 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning | CV | 1,219 | 0,583 | 1,122 | 2,054 | 0,317 | 2,054 | 2,054 |
| tuning | CTRV | 2,168 | 0,643 | 1,806 | 4,418 | 0,544 | 4,418 | 4,418 |
| tuning | **Đa mode (chọn)** | **0,720** | 0,370 | 0,666 | **1,183** | 0,188 | 0,770 | 0,920 |
| eval | CV | 1,422 | 0,719 | 1,324 | 2,331 | 0,375 | 2,331 | 2,331 |
| eval | CTRV | 2,362 | 0,778 | 1,994 | 4,688 | 0,630 | 4,688 | 4,688 |
| eval | Đa mode | 0,849 | 0,483 | 0,793 | 1,330 | 0,215 | 0,870 | 1,040 |

**Chi phí cảnh báo của đa mode theo p\*** (4 seed tuning, chi phí = 4 × bỏ sót + báo giả, trung bình theo seed; cả 4 seed đều có xe xâm nhập làn ego lúc 11,2–11,65 s):

| p* | Seed cảnh báo đúng | Bỏ sót | Báo giả (tổng) | Báo giả/phút (TB) | Chi phí TB |
|---:|---:|---:|---:|---:|---:|
| 0,05 | 4/4 | 0 | 40 | 16,67 | 10,00 |
| 0,10 | 4/4 | 0 | 14 | 5,83 | 3,50 |
| **0,20 (chọn)** | 4/4 | 0 | 12 | 5,00 | **3,00** |
| 0,30 | 2/4 | 2 | 11 | 4,58 | 4,75 |
| 0,50 | 2/4 | 2 | 10 | 4,17 | 4,50 |

**Eval tại p\* = 0,2:**
- 3/4 seed có cảnh báo đúng, 1 seed bỏ sót (chi phí 7).
- Báo giả 1–6 lần mỗi seed.
- Thời gian cảnh báo sớm (lead) chỉ lần lượt 0,0 / 0,0 / 0,3 s trước lúc xâm nhập.

**Phân tích:**
- **Mô hình.** Chọn trên tuning theo FDE@6 s nhỏ nhất: đa mode đạt 1,183 m, so với CV 2,054 và CTRV 4,418. Ở FDE@1 s, khoảng cách giữa ba mô hình là 0,27 m (0,370 đến 0,643), đúng như dự đoán "dưới 0,5 m". Khoảng cách tăng mạnh theo horizon: ở 6 s, CTRV tệ hơn CV 2,4 m. Như dự đoán, ω ước lượng từ hiệu hướng vận tốc trong cửa sổ 1 s bị nhiễu, và tích phân 6 s biến sai số góc nhỏ thành sai số ngang lớn; trên cao tốc gần thẳng, ω thật xấp xỉ 0 nên CTRV chỉ thêm nhiễu. Đa mode thắng vì chuyển động ngang trên cao tốc phần lớn là đổi làn, đúng loại chuyển động mà mode đổi làn mô hình hoá theo tâm làn.
- **minFDE và brier-minFDE.** Trên tuning, minFDE@6 s = 0,770 m và brier-minFDE = 0,920 m, chênh 0,15 m ≈ trung bình của (1 − p_best)². Như vậy mode gần quỹ đạo thật nhất được gán xác suất trung bình khoảng 0,6, tức xác suất viết tay **chưa hiệu chỉnh tốt**: prior giữ làn 0,8 kéo xác suất về mode giữ làn ngay cả khi xe đã bắt đầu dạt ngang. Đổi xác suất thì brier-minFDE đổi, còn minFDE giữ nguyên, đúng như TODO 7 kiểm tra. FDE@6 s của đa mode (1,183, dùng mode xác suất cao nhất) lớn hơn minFDE (0,770), cũng cho thấy mode đúng không phải lúc nào cũng có xác suất cao nhất.
- **ADE so với quyết định phanh.** ADE và FDE là trung bình trên *mọi* track và *mọi* thời điểm, đa số là xe đi thẳng. Quyết định phanh chỉ phụ thuộc vào *một* xe cắt làn trong *vài giây* quanh lúc cắt, và vào việc xác suất mode đổi làn có vượt p* sớm hay không. Vì vậy đa mode có ADE tốt nhất nhưng lead cảnh báo trên eval chỉ 0–0,3 s, và một seed bị bỏ sót. Cảnh báo được tính là "đúng" theo cửa sổ [−3,5 s; 0 s] nhưng hầu như không cho thêm thời gian phản ứng.
- **p\* chọn được so với mốc 0,2.** Quét trên tuning cho p* = 0,2 (chi phí 3,00), trùng với mốc 0,2. p* = 0,1 tốn thêm 2 báo giả (chi phí 3,50); p* ≥ 0,3 bỏ sót 2/4 seed và chi phí ít nhất 4,50, vì chi phí bỏ sót gấp 4 lần báo giả. Dự đoán "p* chọn được 0,1–0,2" là đúng. p* tối ưu thấp như vậy phản ánh việc xác suất mode đổi làn bị prior kéo thấp. Nếu hiệu chỉnh lại xác suất (ví dụ học prior và σ_vd từ dữ liệu), ngưỡng có ý nghĩa xác suất rõ hơn.
- **Đối chiếu dự đoán:** đúng ở FDE@1 s, CTRV tệ hơn CV, đa mode có minFDE thấp nhất, brier-minFDE cao hơn minFDE và p* thấp. Chưa dự đoán được vấn đề lead cảnh báo gần 0 s trên eval.

## C · Chẩn đoán

**Dự đoán (ghi 15:21:08, trước lần chạy C lúc 15:48):** radar bias được phát hiện nhanh, sai số onset < 0,5 s; camera latency làm mất độ trắng, τ ≈ 0,5 s; LiDAR dropout không đổi NIS, không sửa được; camera bias có onset muộn vài giây; sau khi bù, NIS về gần dải χ² và MOTA tăng với bias và latency.

**Phương pháp** (`diagnose` trong `solution.py`):
- **Dropout:** có khoảng trống > 1 s giữa hai timestamp liên tiếp của một cảm biến.
- **Bias:** GLR điểm đổi trên innovation bỏ-một-cảm-biến đã chuẩn hoá, |mean_sau − mean_trước|²·n₁n₂/n. Phép so trước/sau giúp khử độ lệch sẵn có, ví dụ sai số kích thước xe của camera.
- **Latency:** GLR (Σ gn·nn)²/Σ|gn|², chỉ tính khi τ = Σ gn·nn / Σ|gn|² ∈ (0,1; 1) s.
- **Ngưỡng 250 cho cả bias và latency,** hiệu chỉnh trên 10 seed sạch (GLR bias tối đa khoảng 190, latency khoảng 90) và trên các seed có lỗi (GLR ít nhất khoảng 500).
- **Áp dụng sửa lỗi:** runner (`run_fixed`) thử tối đa 3 giả thuyết bias/latency và chọn giả thuyết có `fit_score` thấp nhất.

Trên tuning, chẩn đoán đúng 4/4 với sai số onset 0,00 / 0,05 / 0,10 / 1,05 s. Runner chọn `refine_tau = False` vì RMSE trung bình thấp hơn (seed latency: 0,768 so với 0,773 m; ba seed còn lại như nhau). Mức chênh 0,005 m nằm trong độ nhiễu, nên lựa chọn này không mang ý nghĩa thống kê.

**Đối chiếu trên eval** (diagnose ghi lúc 15:48:34, commit `74d8e0b`, reveal lúc 15:49:29; `refine_tau = False`; RMSE tính bằng m):

| Seed | Ground truth | Chẩn đoán (cảm biến, loại, onset) | Giả thuyết áp dụng | correct | onset_error (s) | RMSE trước→sau | MOTA trước→sau | NIS/dof trước→sau |
|---|---|---|---|---|---:|---|---|---|
| 5662…7207 | lidar bias, 9,33 s (dx 1,6, dy −1,0) | radar bias, 12,45 s | lidar bias | False | — | 0,847→0,922 | 0,555→0,787 | 1,10→1,07 |
| 1755…0822 | lidar bias, 8,80 s (dx 1,6, dy 1,0) | radar bias, 10,50 s | lidar bias | False | — | 0,843→0,588 | 0,640→0,829 | 1,04→1,04 |
| 1808…0453 | camera bias, 8,13 s (0,08 rad, ×1,12) | camera bias, 23,55 s | camera bias | True | 15,42 | 0,663→0,635 | 0,851→0,842 | 1,05→1,08 |
| 2014…8250 | camera latency, 8,91 s (0,50 s) | camera latency, 23,35 s (τ̂ 0,42 s) | camera latency | True | 14,44 | 0,500→0,588 | 0,789→0,785 | 1,05→1,00 |

**Phân tích:**
- **Đoán sai cảm biến (2/4 seed eval, lỗi LiDAR bias).** Innovation bỏ-một-cảm-biến của radar được tính với track dựng từ LiDAR + camera. Khi LiDAR lệch dx = +1,6 m, track bị kéo theo LiDAR, nên radar trông như lệch range khoảng −1,5 m (ước lượng bias radar −1,51 và −1,54 m), tức gần bằng độ lệch LiDAR nhưng ngược dấu. Radar chạy 20 Hz, nhiều mẫu hơn LiDAR 10 Hz, nên GLR của radar (score 17,5 và 15,6) thắng GLR của LiDAR. Phương pháp chỉ tách được cảm biến lỗi khi cảm biến đó không chiếm ưu thế trong tập tham chiếu; trên tuning không có ca LiDAR bias nên lỗi này không lộ ra trước reveal. Cách sửa hợp lý (chưa áp dụng vì đã reveal): so dấu và độ lớn của ước lượng bias giữa các giả thuyết, ưu tiên giả thuyết giải thích được cả hai innovation lệch ngược dấu, hoặc chuẩn hoá GLR theo số mẫu.
- **Bù lỗi vẫn hiệu quả nhờ thử nhiều giả thuyết.** `run_fixed` đánh giá cả giả thuyết thứ hai và chọn **LiDAR bias** theo `fit_score`, nên MOTA tăng từ 0,555 lên 0,787 và từ 0,640 lên 0,829. Riêng seed 5662… có RMSE tăng 0,847 → 0,922 dù MOTA tăng. Lý do là onset dùng để bù lấy từ chẩn đoán sai (12,45 s, trừ 0,5 s), nên khoảng 3 s đầu của lỗi (từ 9,33 s) không được bù, và track tạo trong khoảng đó lệch vị trí.
- **Onset camera muộn khoảng 15 s.** Camera bias có range_scale 1,12 nên sai lệch tỉ lệ với tầm xa. Khi mục tiêu ở gần, tín hiệu nhỏ hơn nhiễu camera (σ_r tăng theo r), và GLR chỉ cực đại khi đoạn "sau onset" chứa nhiều mẫu ở xa. Với camera latency, sai lệch ≈ τ·g, mà g chỉ lớn khi bearing thay đổi nhanh (xe cắt làn, xe vượt), nên GLR đạt cực đại muộn. Hệ quả: phần lớn thời gian lỗi không được bù. RMSE camera bias chỉ giảm 0,028 m, còn camera latency tăng 0,088 m.
- **Bù latency làm RMSE tăng, kể cả trên tuning.** Ở seed tuning có camera latency, onset đúng (sai số 0,05 s) nhưng RMSE vẫn tăng từ 0,654 lên 0,768 m. Lý do: bù latency bằng cách lùi timestamp τ đòi buffer `lag + τ` ≈ 0,44 s cho *mọi* cảm biến, nên ước lượng cũ đi. Điều này khớp với TN A, nơi lag 0,40 s cho RMSE 0,636 so với 0,592 m ở lag 0,05 s. NIS/dof có giảm (1,09 → 1,03, eval 1,05 → 1,00), tức bộ lọc nhất quán hơn nhưng kém tươi hơn.
- **Dropout và giới hạn của coast/gating.** Ở seed tuning có LiDAR dropout, chẩn đoán đúng (onset 9,9 s, sai số 0,1 s), nhưng mọi chỉ số trước và sau như nhau (RMSE 0,656, MOTA 0,816) vì không có dữ liệu để bù. Mỗi cửa sổ dropout dài 2,2–3,0 s, vượt thời gian coast tối đa 1,5 s của scaffold: những track chỉ được LiDAR nuôi (ngoài trường nhìn radar ±35° và camera ±50°) sẽ bị xoá rồi tạo lại, gây đổi ID. Trong lúc coast, P tăng nên cổng χ² nới rộng và dễ ghép nhầm clutter. Cách duy nhất là dựa vào radar và camera ở vùng phủ chung, hoặc tăng thời gian coast đổi lấy nhiều track ma hơn.
- **Đối chiếu dự đoán:**
  - *Đúng:* radar bias trên tuning có sai số onset 0,00 s; τ camera ≈ 0,5 s (chẩn đoán 0,39–0,42 s, TODO 5 cho 0,455 s); dropout không đổi NIS và không sửa được; camera bias có onset muộn (1,05 s trên tuning).
  - *Sai:* "vài giây" thực tế lên tới 15 s trên eval; "MOTA tăng sau bù với latency và camera bias" là sai, vì MOTA giảm nhẹ ở cả hai (eval 0,789 → 0,785 và 0,851 → 0,842; tuning 0,918 → 0,865 và 0,914 → 0,880). Không dự đoán được việc nhầm LiDAR bias thành radar bias.

## Giới hạn và tái lập

**Ba giới hạn** (kết luận chỉ áp dụng cho mô phỏng 2D FusionNight, một lỗi mỗi seed, 4 seed tuning và 4 seed eval):

1. **Nhiễu radar mô phỏng so với thực tế.** Nhiễu radar trong sim là Gauss độc lập theo range, bearing và range-rate, clutter là Poisson đều trong không gian. Radar thật có đuôi nặng, đa đường (ghost target gần guardrail và xe tải), mơ hồ Doppler và lỗi phân giải khi hai mục tiêu gần nhau. Khi đó NIS sẽ không theo χ², dải NIS, cổng 0,99 và ngưỡng GLR 250 hiệu chỉnh trên sim sẽ cho nhiều báo động giả. Cần hiệu chỉnh lại trên dữ liệu thật hoặc dùng thống kê chịu được ngoại lai.
2. **Chẩn đoán giả định một lỗi và tham chiếu "sạch".** Innovation bỏ-một-cảm-biến giả định hai cảm biến còn lại đúng. Điều này sai khi cảm biến lỗi là nguồn chính của track (hai ca LiDAR bias trên eval). Ngưỡng 250 chỉ hiệu chỉnh trên khoảng 10 seed sạch của cùng simulator, và chưa xử lý lỗi xuất hiện đồng thời hoặc trôi dần.
3. **Ít seed, chênh lệch nhỏ.** Các lựa chọn trên tuning dựa trên 4 seed: lag 0,05 so với 0,10 s chênh 0,007 m RMSE, `refine_tau` chênh 0,005 m, đều nhỏ hơn độ biến thiên giữa các seed (RMSE ở lag 0,05 s dao động 0,47–0,66 m). Khi chạy lại trên máy khác với cùng code và seed, `refine_tau` có thể đảo lựa chọn. Kết luận về xếp hạng chỉ đáng tin khi chênh lệch lớn, ví dụ đa mode so với CTRV ở FDE@6 s.

**Lệnh chạy lại** (trong `src/av/`):

```bash
python -m pytest -q tests                      # 27 passed, 4 skipped (bonus chưa làm)
python run_lab.py check --mssv 2A202603995
python run_lab.py all --mssv 2A202603995       # chỉ dùng trước reveal; bài đã reveal
python verify.py --mssv 2A202603995 --rerun
```

Bonus (CI, OOSM, CUSUM, Data-VF): chưa làm.
