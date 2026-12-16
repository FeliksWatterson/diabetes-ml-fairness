# Kiểm toán notebook 14 trước khi mở rộng nghiên cứu

**Ngày kiểm tra 16/12/2026 · Phase 1 · Baseline chỉ đọc.** Mốc Git khi kiểm tra là `ad6a2fd8229c7b871c2711a381d86e51fda122a6`. SHA-256 của [notebook 14](notebooks/14_ifls_transfer.ipynb) là `548eea5069aff0e4df96e2f8cdf810fed77cd0b5f1b1133b326483204ca3ec52`. Số cell dưới đây tính từ 1, gồm cả Markdown. Tất cả số liệu trong tài liệu này đến từ baseline đã lưu và các kiểm tra dữ liệu tại chỗ. Kết quả chạy mới được báo cáo riêng.

**Kết luận chính.** Notebook đã đo hiệu năng trên đích và so sánh hai mô hình cùng họ được huấn luyện ở hai nơi. Để trả lời mức thay đổi khi chuyển miền, cần thêm một so sánh nữa, trong đó **cùng một mô hình** được đánh giá trên hai tập kiểm thử độc lập. Không có bằng chứng trực tiếp cho thấy notebook 14 đã dùng nhãn IFLS-test để fit mô hình. Tập test này đã được xem nhiều lần khi báo cáo baseline nên cần công bố lịch sử sử dụng.

## 1. Đối chiếu yêu cầu theo câu hỏi nghiên cứu

| Yêu cầu | Bằng chứng trong repository trước Phase 1 | Kết luận và phần cần bổ sung |
|---|---|---|
| RQ1-E01, tái lập M0 và đối chứng | Cell 2–6. Hai họ mô hình, bốn nhóm LOGO và IFLS5, mỗi tổ hợp có M0 và mô hình học trên target-train | Có baseline với 20 lần fit. Chạy lại trong nhánh kết quả mới, kiểm tra dữ liệu, số mẫu, ước lượng và CI với CSV gốc. |
| RQ1-E02, mốc nội bộ nguồn | Cell 6 dùng toàn nguồn cho M0. Không có source-test trong `targets` | Thiếu cả năm mốc. Trong mỗi nguồn tách development/test, fit trên development một lần mỗi họ rồi dự đoán trên source-test và target-test. Giữ riêng M0 toàn nguồn. |
| RQ1-E03, chất lượng dự đoán | Cell 7–9 có AUROC, O/E, intercept, slope và CI. Cell 13 có thêm AP và Brier cho IFLS5 | Thiếu Log Loss, thiếu AP và Brier trên LOGO, thiếu CI cho cả ba chỉ số bổ sung. Báo cáo đủ bảy chỉ số cho cả nguồn và đích, kèm số bootstrap hợp lệ. |
| RQ1-E04, mức thay đổi | Cell 8 tính `Target-trained minus M0` ghép cặp theo người/hộ cho bốn chỉ số | Giữ quy ước dấu và ghi rõ chiều. Bổ sung target-test trừ source-test bằng bootstrap độc lập, cùng các sai lệch `abs(log(O/E))`, `abs(intercept)`, `abs(slope−1)`. Không so độ lớn các khoảng cách khác đơn vị. |
| RQ1, hình và độ nhạy | Cell 10–13 có hai hình tổng hợp và bốn hình riêng cho IFLS5. Không có ablation IFLS | Bổ sung ROC và calibration theo miền, bảng đối chiếu, phân tích bỏ biến định trước và câu trả lời định lượng. Không dùng kết quả đó để chọn đầu vào chính. |
| RQ2, cập nhật khi có ít nhãn | Cell 6 có M0, target-train/test và đối chứng toàn target-train. Cell 8 ước lượng calibration trên test chỉ để **đánh giá** | Chưa có chẩn đoán shift cho pipeline, M1–M3, closed testing, lấy mẫu theo ngân sách, local-only, pooled, regret, chọn α trên D1, pipeline khóa hay đợt D2. Tuyệt đối không dùng hệ số đánh giá trên test cho cập nhật. |
| RQ3, ngân sách nhãn tối thiểu | Mỗi miền chỉ có mốc toàn nguồn và toàn target-train, một cách chia | Không có đường cong theo n, tỷ lệ đạt đồng thời, bất định của n*, tiêu chí cải thiện AUROC hay Riley N. Một nghìn lần bootstrap test không thay được 100 mẫu cập nhật. |
| RQ4, cập nhật không nhãn | M0 là đối chứng hợp lệ tại n = 0. Cell 13 có tỷ lệ dương IFLS-test để vẽ đường tham chiếu PR | Chưa có U0-π, EM, IW, ESS, recovery hay sensitivity π. Không biến tỷ lệ dương test thành đầu vào. Tách prevalence bên ngoài khỏi mô phỏng oracle lấy từ target-train. |

## 2. Dữ liệu và đường đi của nhãn

Đã đối chiếu SHA-256 của cả tám tệp với [manifest gốc](results/nhanes_to_ifls/external_validation/logo_ifls_8_features/manifest.json). Một Parquet NHANES và bảy tệp Stata IFLS5 đều khớp. Có đủ 18 tệp XPT của hai chu kỳ NHANES cho các bảng DEMO, DIQ, GHB, GLU, FASTQX, BMX, SMQ, PAQ và MCQ. Kiểm tra này xác nhận đầu vào của notebook 14. Việc truy vết code xử lý NHANES không thay thế cho một lần tái tạo độc lập Parquet từ dữ liệu thô.

### NHANES 2015–2018

- [Notebook 01](notebooks/01_data_preprocessing.ipynb), cell 7–78, ghép theo `SEQN`, kiểm tra quan hệ một-một, chọn tuổi ≥18, gộp hai chu kỳ. Có 11.848 người lớn, 1.016 người chưa xác định nhãn và 10.832 người được phân tích, gồm 2.274 dương tính. Cell 81–93 ánh xạ và xuất Parquet, lưu cả cột khảo sát. Không có bước học imputation từ toàn bộ Parquet.
- [src/utils.py](src/utils.py), `get_diabetes_label` và `get_glucose_usable`. Nhãn 1 nếu DIQ010/050/070 có ít nhất một mã 1, hoặc HbA1c ≥6,5%, hoặc glucose đủ điều kiện ≥126 mg/dL. Điều kiện glucose gồm phiên khám sáng, nhịn ăn từ 8 đến dưới 24 giờ, cờ đồ uống và trọng số mẫu nhịn ăn dương. Nhãn 0 cần DIQ010 là 2 hoặc 3, HbA1c dưới ngưỡng, không có bằng chứng dương. Trường hợp còn lại giữ NA. Chỉ cần một nguồn bằng chứng dương nên có thể có nhãn 1 dù thiếu HbA1c.
- `map_nhanes_inputs` gộp RIDRETH3 bằng 1/2 thành Hispanic, 3 thành White NH, 4 thành Black NH, 6/7 thành Other. Mọi người trong Parquet có thông tin nhóm. `get_smoking_status` dùng SMQ020 rồi SMQ040. `get_physical_activity` dùng PAQ giải trí. `get_yes_no` giữ NA cho mã không rõ của MCQ160E/F.

### IFLS5 2014–2015

- Cell 3–5 lấy `b3b_cov` làm bảng gốc, chọn tuổi 18–120, chặn trên tại 80. Ghép theo `hhid14` và `pid14`, thêm loại câu hỏi ở các bảng lặp. Kiểm tra trực tiếp trên những dòng khớp của roster, đo cơ thể, hút thuốc, DBS, CD nhóm B/F/H và KK nhóm A/B cho thấy không có `pidlink` thiếu hoặc khác bảng gốc. Số dòng khớp thay đổi theo bảng. Ví dụ DBS chỉ ghép được 6.415 trong 31.895 người lớn.
- Cell 4 yêu cầu `a1c_revx=1` và `a1c_rev` dương, hữu hạn. Nhãn 1 nếu CD05 mục B bằng 1, US18AC bằng 1 hoặc HbA1c ≥6,5%. Nhãn 0 cần CD05 mục B bằng 3 và không có bằng chứng dương. Trong 6.242 người có HbA1c hợp lệ, 6.238 có nhãn, thuộc 3.733 hộ, gồm 607 người dương tính. Ở mẫu có nhãn, US18AC có 86 mã 1 và 6.152 mã 3. Không thấy trường hợp thiếu thông tin thuốc trong mẫu này.
- Chỉ khoảng 19,6% người lớn IFLS5 có HbA1c hợp lệ. Khác biệt trong tiêu chuẩn vào mẫu, phương pháp đo HbA1c, phạm vi câu hỏi và tiêu chí glucose làm thay đổi cách xác định ca bệnh. Mục tiêu là **tình trạng đái tháo đường hiện mắc theo định nghĩa phân tích cắt ngang**. Không suy ra nguy cơ mới mắc trong tương lai hay tỷ lệ đại diện quốc gia.

### Đối chiếu đầu vào và dữ liệu thiếu

| Biến | Thiếu NHANES / 10.832 | Thiếu IFLS5 / 6.238 | Vấn đề cần lưu ý |
|---|---:|---:|---|
| Tuổi, giới | 0, 0 | 0, 0 | Hai nguồn cùng chặn tuổi 80, giới IFLS đổi 3 thành 2. |
| BMI | 228 | 56 | NHANES dùng BMXBMI. IFLS dùng khối lượng chia bình phương chiều cao, chỉ lấy phép đo có cờ hợp lệ. Miền BMI quan sát được lần lượt là 14,2–86,2 và khoảng 12,0–53,7 kg/m². Spline của mô hình nguồn có thể phải ngoại suy ở biên. |
| Sắc tộc | 0 | 7 | IFLS quy mã `ar15d` hợp lệ về Other, mã không rõ giữ NA trước khi điền thiếu. Không thể so sánh sắc tộc nội bộ Indonesia qua biến đã gộp. |
| Hút thuốc | 9 | 0 | IFLS dùng KM01A/D/E và KM04, kể cả thuốc cuốn tay và xì gà. NHANES áp dụng tiêu chí đã hút 100 điếu. Cùng tên nhóm không bảo đảm cùng mức phơi nhiễm. |
| Vận động | 25 (0,23%) | 1.359 (21,79%) | NHANES dùng phút giải trí. IFLS tính theo khoảng thời lượng và nhiều bối cảnh. Nhân đôi cường độ mạnh, gán 1 nếu cận dưới ≥150, gán 0 nếu cận trên mở ≤150, còn lại NA. Điền theo mode nguồn dễ che khuất khác biệt này. |
| Nhồi máu cơ tim | 499 | 2 | CD05 F là proxy rộng gồm nhiều bệnh tim. MCQ160E ở NHANES đặc hiệu hơn. |
| Đột quỵ | 495 | 1 | CD05 H so với MCQ160F. Cả hai mục MCQ đều thiếu cho toàn bộ 482 người 18–19 tuổi có nhãn ở NHANES do phạm vi hỏi. Điền mode có thể xóa dấu hiệu thiếu theo thiết kế. |

Nguồn kiểm tra gồm Parquet, nhãn biến/mã giá trị Stata, [bảng thiếu IFLS5](results/nhanes_to_ifls/external_validation/logo_ifls_8_features/ifls_missing.csv), code và Markdown của notebook 01 và 14. Trước khi công bố cần rà lại nội dung bảng hỏi gốc, đặc biệt phạm vi bệnh tim và cách diễn giải thời lượng vận động. Chạy độ nhạy theo protocol trên cùng split để lượng hóa ảnh hưởng dự báo của việc bỏ biến. Không thể từ đó quy nguyên nhân cho riêng một khác biệt đo lường.

## 3. Chia dữ liệu, mô hình và rò rỉ thông tin

Theo [split_counts.csv](results/nhanes_to_ifls/external_validation/logo_ifls_8_features/split_counts.csv), cell 6 dùng seed 42. Các nhóm LOGO giữ 25% test phân tầng theo nhãn. IFLS dùng fold đầu của `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)` theo hộ. Kiểm tra trong code loại giao nhau giữa hộ train/test. Cần giữ cả thứ tự dòng và phiên bản thư viện để tái lập.

| Đích | Nguồn M0 | Train tại đích | Test chung | Dương tính test |
|---|---:|---:|---:|---:|
| White NH | 7.199 | 2.724 | 909 | 167 |
| Black NH | 8.473 | 1.769 | 590 | 135 |
| Hispanic | 7.871 | 2.220 | 741 | 173 |
| Other | 8.953 | 1.409 | 470 | 93 |
| IFLS5 | 10.832 | 4.678 | 1.560 | 152 |

| Vị trí | Phát hiện và ảnh hưởng | Xử lý |
|---|---|---|
| Cell 2, 4, 6 | Tám cột đầu vào tách khỏi HbA1c, glucose, thông tin thuốc, CD05 B, định danh và nhãn. Cell 4 kiểm tra tên cột, chưa kiểm tra toàn bộ nguồn gốc biến. CD05 F/H dùng chung bảng với CD05 B nhưng khác mục. | Duy trì danh sách cột được phép và kiểm tra loại câu hỏi. Không dùng thông tin đo bệnh làm predictor. |
| Cell 6, `build_preprocessor` | Fit riêng trên tập train tương ứng. Tuổi/BMI điền trung vị, sáu biến phân loại điền mode rồi one-hot, không loại cột và bỏ qua mức chưa biết. Không thấy fit trước khi chia. | Giữ chuỗi bước trong Pipeline. Khi bỏ biến, bỏ cả tên cột trong ColumnTransformer. Không học lại encoder trên test. |
| Cell 6, LOGO | Mức sắc tộc đích vắng hoàn toàn ở source. One-hot của biến đó toàn 0 khi dự đoán LOGO, một cấu hình ngoài tập huấn luyện. IFLS có mã Other vốn đã hiện diện trong nguồn. Bảy giá trị thiếu được điền theo mode của tập train tương ứng. | Diễn giải riêng LOGO và IFLS. Phân tích bỏ sắc tộc. Khi phát triển IW cần chẩn đoán thiếu miền hỗ trợ chung do chính biến phân nhóm. |
| Cell 6, huấn luyện | Tập nguồn loại toàn bộ nhóm đích trong từng lượt. Một người có thể làm test ở một lượt và thuộc nguồn của lượt khác. Các lần LOGO có nguồn chồng lặp. | Không coi bốn miền như bốn mẫu quốc gia độc lập. Luôn kiểm tra giao tập trong từng thí nghiệm và bảo vệ IFLS-test khỏi mọi lựa chọn thích nghi. |
| Cell 6, phân tầng | Dùng nhãn để cố định split theo thiết kế. Các số ca test chỉ mô tả mẫu đánh giá. | Đợt cập nhật sau chỉ lấy n người từ target-train, không chọn theo nhãn chưa cấp. Không dùng tỷ lệ ca test làm prior. |
| Cell 7–8 | Calibration intercept dùng offset với hệ số logit bằng 1, slope có intercept tự do. Dùng xác suất gốc cho AUROC/O/E, chặn ở 10⁻⁶ và 1−10⁻⁶ khi tính logit. Ước lượng slope được chấp nhận theo độ lớn gradient BFGS, chưa có kiểm tra riêng cho phân tách hoàn toàn. | Kiểm tra xác suất, lớp duy nhất, logit hằng, phân tách và hội tụ. Báo số lần hợp lệ từng metric. Không dùng kết quả hồi quy trên test để sửa dự đoán. |
| Cell 8 | Bootstrap percentile 95% theo người với NHANES, theo hộ với IFLS, ghép cặp M0 và đối chứng trên cùng test. Khởi tạo lại RNG seed 42 theo từng đích. | Có thể giữ để tái lập từng đích. Khi so hai tập test khác nhau phải lấy mẫu độc lập. Tính sai lệch tuyệt đối trong mỗi lần bootstrap trước khi lấy phân vị. |
| Cell 2, 7–9 | Không dùng survey weights, strata và PSU. Bootstrap chỉ phản ánh bất định lấy mẫu lại test có điều kiện trên mô hình đã fit. | Không diễn giải CI như suy luận khảo sát toàn quốc hoặc bao gồm biến thiên huấn luyện. Những CI theo từng metric là pointwise. |

**Cấu hình cần giữ.** Không cân bằng lớp, không chuẩn hóa biến số. LR dùng spline bậc 3, 4 nút quantile, `include_bias=False` chỉ cho tuổi/BMI, `C=1`, `max_iter=2000`. XGBoost dùng 200 cây, độ sâu 3, learning rate 0,05, min child weight 1, subsample và colsample_bytree 0,8, reg_alpha 0, reg_lambda 1, hist, binary:logistic, logloss, n_jobs 1. Cả hai dùng random_state 42. Không thay bằng `build_tuning_pipeline` trong utils vì hàm đó dùng cân bằng lớp và xử lý số khác.

## 4. Đối chiếu tệp, output và rủi ro tái lập

- Đã đọc 13 cell, gồm 6 Markdown và 7 code với số thực thi 27–33. Các cảnh báo liên quan đến `set_index(verify_integrity=True)` trong pandas, không có traceback ở bản lưu. Dùng `index.is_unique` sau khi tạo chỉ mục trong code mới.
- [Thư mục bảng](results/nhanes_to_ifls/external_validation/logo_ifls_8_features/) có 7 CSV và manifest. Bảng bootstrap có 120 khóa riêng biệt (5 đích × 2 họ × 3 loại ước lượng × 4 metric), cả 120 dòng đều ghi 1.000 lần hợp lệ. Bảng calibration có 10 nhóm mỗi mô hình/phương pháp và tổng 1.560 người mỗi đường. Bảng AP/Brier và ma trận nhầm lẫn khớp với output hiển thị. Ngưỡng 0,5 chỉ minh họa, M0 nhận ra 6/152 và 8/152 ca dương ở IFLS5 theo thứ tự LR và XGBoost.
- [Sáu hình PNG](results/nhanes_to_ifls/figures/external_validation/logo_ifls_8_features/) đã được kiểm tra trực quan. Hình `transfer_metrics_with_ci.png` có chú giải chồng lên tiêu đề. Tách vùng tiêu đề và chú giải ở hình mới. Các đường calibration trong cell 13 chia quantile riêng theo mô hình, không chắc cùng người ở cùng điểm. Nên công bố thêm số người mỗi nhóm.
- Cell 8 cho phép ít nhất 950 lần hợp lệ nhưng cell 11 đòi đúng 1.000. Khi có mẫu lỗi, bước vẽ có thể dừng dù CSV đã xuất. Dùng một quy tắc thống nhất về số lần hợp lệ trong protocol và gắn trạng thái cho kết quả thiếu.
- **Rủi ro ghi mất khóa khi chạy cell sai thứ tự.** Cell 11 gán lại `results` sau khi chuyển bốn trường khóa sang MultiIndex. Nếu sau đó chạy riêng cell 9, `to_csv(index=False)` có thể bỏ các khóa trước khi kiểm tra round-trip báo lỗi. CSV hiện có vẫn đầy đủ. Tách biến dùng cho vẽ và biến xuất kết quả, chỉ ghi vào thư mục mới.
- Cell 9 lưu hash đầu vào, cấu hình và version nhưng không lưu hash thành viên từng split, dự đoán hay trạng thái mô hình. Cell 13 phụ thuộc `ifls_test`, `scores`, `models` trong bộ nhớ. Cần manifest cho split, code, protocol và phiên bản, checkpoint có kiểm tra tính nhất quán và tái dựng báo cáo từ kết quả lưu. Không đưa định danh hoặc dự đoán cá nhân lên Git.
- Manifest ghi Python 3.12.10, pandas 3.0.6, numpy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 và XGBoost 3.4.1. Các phiên bản thư viện này trong môi trường `.venv312` khớp, cùng pyarrow 26.0.0 theo [requirements.txt](../requirements.txt).

## 5. Cách đọc mốc gốc và phần tái sử dụng

Trên IFLS5-test, số liệu dưới đây lấy trực tiếp từ [metrics_bootstrap.csv](results/nhanes_to_ifls/external_validation/logo_ifls_8_features/metrics_bootstrap.csv). Δ là AUROC đối chứng trừ M0 trên cùng người, CI ghép cặp theo hộ.

| Họ | AUROC M0 | O/E M0 | Intercept M0 | Slope M0 | AUROC đối chứng | Δ AUROC [CI 95%] |
|---|---:|---:|---:|---:|---:|---|
| LR spline | 0,7167 | 0,7251 | −0,4112 | 0,6691 | 0,7392 | 0,0225 [0,0068, 0,0380] |
| XGBoost | 0,7014 | 0,7151 | −0,4483 | 0,5313 | 0,7400 | 0,0386 [0,0107, 0,0652] |

O/E dưới 1 cho thấy tổng xác suất M0 cao hơn số ca quan sát. Đối chứng được học trên 4.678 người IFLS và M0 trên 10.832 người NHANES. Chênh lệch giữa hai mô hình phụ thuộc cả cỡ mẫu và quá trình học. Đối chứng là mốc thực nghiệm, có thể thua M0. Chẳng hạn ở Hispanic, chênh lệch AUROC đối chứng trừ M0 là −0,0097 với LR và −0,0221 với XGBoost. Cần dùng E02 và E04 mới để đánh giá thay đổi hiệu năng của cùng một mô hình.

**Các tài nguyên khác.** Notebook 02–08 và [RESEARCH_EXTENSION_REVIEW.md](RESEARCH_EXTENSION_REVIEW.md) có EDA, CV, quy trình so sánh BRFSS, DeLong, Brier và decision curves. Các mốc CV của notebook 03 có cấu hình cân bằng lớp và cách chia khác. Notebook 09 là pilot STEPS. Các tệp notebook 10–12 có dung lượng 0 byte tại thời điểm kiểm tra. Không thể coi chúng là bằng chứng đã hoàn tất ablation. Có thể tái sử dụng `build_preprocessor`, `get_calibration_bins`, `save_png` hoặc logic xếp hạng có ties trong [dataset_shift.py](src/dataset_shift.py) sau khi kiểm thử. Các test cũ kiểm tra thống kê thứ hạng, ghép cặp, Brier và DCA, chưa bao phủ chia hộ IFLS, calibration slope, độ nhạy, bảo vệ cấu hình hay so sánh hai tập test độc lập.

**Ranh giới Phase 1.** Cho phép tái lập và mở rộng RQ1 theo protocol. Chưa được dùng IFLS-test để chọn mức cập nhật, α, đặc trưng chính hoặc ngưỡng. Các quyết định thích nghi sẽ chỉ dựa trên D1. Nếu cần một lần xác nhận độc lập hoàn toàn sau khi phát triển, phải có cohort khác.
