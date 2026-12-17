# Nhật ký quyết định phương pháp

## 2026-12-17 · Phase 6 · Kiểm toán

Không sửa protocol, bản khóa hoặc quyết định D2 sau khi xem kết quả. RQ1 được tái lập riêng. D1 được tính lại lựa chọn từ log, D2 chỉ đối chiếu. Kiểm thử âm dùng dữ liệu giả. Chuẩn hóa quy tắc checkout xuống dòng cho các tệp băm, không thay nội dung bản khóa. Lần kiểm tra đầu cần phân biệt summary D2 chỉ có một đích và các tệp 10–12 trống. Đã xử lý trong mã kiểm toán, không ghi thêm kết quả vào notebook lịch sử.

Phân biệt giới hạn xác nhận độc lập với rò rỉ nhãn trực tiếp. IFLS-test từng được xem. Không dùng từ “gần tối ưu” khi chưa có ngưỡng regret. Giữ giới hạn của Riley, bootstrap hộ và tỷ lệ oracle trong kết luận.

## 2026-12-17 · Phase 5 · RQ3–4

Áp dụng tiêu chí trong protocol.yaml, không sửa YAML đã khóa. D2 chính, D1 mô tả. Mọi fallback tính trượt. Wilson 95% với 100 lượt, n = 0 xác định. Bootstrap 10.000 lần dùng chung chỉ số lượt qua n, seed 42. Phân tích hộ riêng giữ nguyên mẫu nhãn, 1.000 mẫu seed 42. Hệ số logit M2 khôi phục bằng slope M0 chia slope M2 trên cùng test khi phép biến đổi affine không clipping. M1 có hệ số 1. Kiểm tra khớp mọi metric. Xét cận cho phần còn thiếu. Đây chỉ là phân tích sau đánh giá, không dùng hệ số khôi phục để dự đoán mới.

Riley dùng độ rộng ghi trong protocol, kiểm chứng hậu nghiệm. Tách giả định quan sát và giả định của gói, không hiệu chỉnh design effect hộ. D1 dùng lại toàn bộ zero-label. IFLS giữ nguyên chẩn đoán EM, IW, tái tạo M0 và IW từ nguồn để tính CI và đường calibration, kiểm tra sai số tối đa 10⁻⁹ so với D2. Tỷ lệ train chỉ mô phỏng, năm mức cố định, không chọn mức từ test. Không có thay đổi pipeline.

## 2026-12-17 · D2 duy nhất

Dùng thứ tự miền của split_domains (IFLS5 có chỉ số 4), SeedSequence [42, 4, repetition]. Áp dụng α 0,025, n=0 dùng M0, quy tắc hộ v2.1. Khóa kiểm tra trước và sau đợt chạy. Không thay ngưỡng, biến, baseline hoặc fallback theo IFLS. EM và IW đầy đủ chỉ tham gia oracle không nhãn khi khả dụng. Không dùng prevalence đích để chỉnh mô hình.

Dùng 1.000 mẫu hộ ghép cặp seed 42 cho log loss, Brier và regret. Tính lại oracle theo mỗi mẫu bootstrap sau dự đoán. Lấy trung bình qua các lượt khả dụng trong từng mẫu hộ, CI percentile. Không gộp bất định test với P10–P90 qua mẫu nhãn. So sánh Adaptive trừ từng baseline trên các lượt có đủ cả hai. Giữ mọi lượt thất bại và ghi lý do.

## 2026-12-17 · D1 và bản khóa pipeline-v1

Áp dụng protocol_d1.yaml trước chạy chính. Dùng kiểm định xấp xỉ như quy tắc dự báo, theo Phase 2.1. Chọn α chung theo trung bình regret trên 48 ô có nhãn. Do cùng oracle nên thứ tự này trùng thứ tự log loss. Ưu tiên miền tệ nhất rồi α nhỏ hơn khi hòa. Kiểm tra bỏ từng miền chỉ mô tả độ ổn định. Không dùng ngưỡng regret hay suy luận kiểm soát sai số loại I.

Mặc định n = 0 cần khả dụng ở cả 8 tổ hợp. M0 là ứng viên duy nhất đạt điều kiện. EM có nghiệm biên ở Other. Thiếu hỗ trợ sắc tộc ngăn IW đầy đủ. IW rút gọn và tỷ lệ oracle train chỉ dùng phân tích độ nhạy. Báo cáo giảm sai số tuyệt đối nếu mẫu số recovery ≤ 10⁻⁶. Không có prevalence độc lập.

Khóa α = 0,025 cùng M0. Giữ M3 và fallback như Phase 2.1. Không thay pipeline bằng M1 hoặc pooled sau khi xem bảng so sánh. SHA-256 JSON sắp khóa, bỏ trường pipeline_hash, ghim trong tests/test_d1.py. Không chạy D2.

## 2026-12-17 · Phase 2

- Shift chỉ mô tả. Dùng SMD đích trừ nguồn, KS và Wasserstein cho số, JS theo bit với phân vị nguồn hoặc hợp mức và ô thiếu, cộng 10⁻⁶ mỗi ô. Logistic phân miền dự đoán ngoài fold với 5 fold, tách hộ. Prevalence đích chỉ dùng nhãn đã cấp.
- Theo [Vergouwe et al.](https://doi.org/10.1002/sim.7179), kiểm tra từng ràng buộc lồng nhau với cùng mô hình đầy đủ. Bậc tự do bằng chênh lệch hạng, không dùng số cây. M1 dịch intercept, M2 slope tự do (âm đảo thứ tự), M3 LR giữ các hướng spline và one-hot độc lập sau QR bảo toàn 1 và z. M3 XGBoost là mở rộng logistic thêm tuổi, BMI và giới trên logit cố định. Không phạt khi cập nhật. M2 cần 50 đơn vị, M3 cần ít nhất max(200, 25 × số tham số). Đây là quy tắc thận trọng của nghiên cứu. Khi chỉ so M0 với M1 dùng hai đuôi Poisson-binomial. Dừng tại lần đầu p ≥ α. Nếu kiểm định không khả dụng, giữ M0 và ghi lý do.
- [Phiên bản 2.0](results/nhanes_to_ifls/complete_study/phase2/validation/07cb85514ec70ed6/family_null.csv) dùng score theo cụm dựa trên [Rotnitzky và Jewell](https://doi.org/10.1093/biomet/77.3.485). LR chọn cập nhật sai 194/1.000 lần khi M0 đúng, vượt ngưỡng rà soát 7,5%. Loại phương án này. Bản 2.1 dùng một đại diện ngẫu nhiên mỗi hộ cho mọi kiểm định, rồi ước lượng trên đủ n nhãn với cùng cơ sở biến. Đây là mở rộng của dự án lấy ý tưởng từ [Hoffman et al.](https://doi.org/10.1093/biomet/88.4.1121), chỉ rút một lần. Cần các hộ độc lập, mô hình đúng trên đại diện và lưu ý thay đổi trọng số theo kích thước hộ, giảm lực kiểm định. Không khẳng định kiểm soát đúng 5%.
- π phải khai nguồn external hoặc oracle_train. EM cần hiệu chỉnh nguồn và giả định label shift. IW ước lượng odds ngoài fold nhân tỷ số cỡ mẫu, chặn [0,05, 20], chuẩn hóa trung bình 1. Nếu thiếu mức sắc tộc, báo unavailable. Biến thể bỏ race chỉ trong classifier miền không khôi phục hỗ trợ đầy đủ. Không chọn mặc định n=0 dựa trên mô phỏng.

## 2026-12-16 · trước thực nghiệm RQ1

- **Đối tượng.** Ước lượng khả năng phân loại đái tháo đường hiện mắc trong các mẫu phân tích cắt ngang. Giữ nhãn của 01 và 14 dù đo lường khác nhau để có thể tái lập. Không xem đây là theo dõi mắc mới. Không có trọng số thiết kế nên kết quả không đại diện toàn quốc. Xem NOTEBOOK14_AUDIT.md và REFERENCES.md.
- **Hai câu hỏi so sánh.** M0 dùng toàn bộ nguồn để tái lập, so với Target-trained trên cùng người bằng hiệu ghép cặp Target-trained − M0. Để ước lượng thay đổi khi chuyển miền, lấy 25% nguồn phân tầng theo nhãn với seed 42. Dùng đúng một fit trên 75% còn lại cho hai tập test, tính đích − nguồn. Kích thước train của M0 khác với fit này. Không lấy dự đoán in-sample làm tham chiếu. Không so trị số chênh lệch khác đơn vị.
- **Độ bất định.** CI percentile điểm một, 1.000 lần, không điều chỉnh đa so sánh. Giữ RNG 42 ở mỗi đích để tái lập chính xác các lượt lấy mẫu gốc. Dùng RNG độc lập ở source-test. Bootstrap hộ IFLS và cá nhân NHANES, có điều kiện trên dữ liệu train, phép chia và mô hình. Các miền LOGO có phần nguồn chung. Không gộp như nghiên cứu độc lập. Hiệu của độ lệch tuyệt đối là hiệu hai sai số, không phải trị tuyệt đối của hiệu. Bootstrap độ lệch gần 0 có thể bị lệch do điểm gấp, ưu tiên CI của chỉ số có dấu khi đánh giá mốc lý tưởng.
- **Ước lượng.** Giữ công thức 14 cho intercept và slope, giải hệ score logistic không phạt, kiểm tra hội tụ và tách hoàn toàn. Đối chiếu cả sai khác số học với BFGS. Tính AUROC, AP và O/E trên xác suất gốc. Dùng clipping cho logit và log loss. Không chọn ngưỡng.
- **Độ nhạy.** Khóa 8 biến chính và các phép bỏ biến trong protocol trước khi fit. Mỗi biến thể fit lại trên toàn nguồn giống M0, chỉ so với M0 trên cùng test bằng bootstrap ghép cặp. Bổ sung bỏ hút thuốc do khác ngưỡng 100 điếu. Bộ 4 biến còn tuổi, giới, BMI, đột quỵ, vẫn có sai khác đo lường. Không suy luận nguyên nhân hoặc chọn mô hình dựa trên IFLS.
- **Lịch sử tiếp cận.** IFLS-test đã được sử dụng cho baseline 14. RQ1 tiếp tục đánh giá trên fold cố định, chưa dùng kết quả này để chọn pipeline thích nghi. Để kiểm chứng độc lập hơn cần đoàn hệ mới.
- **Bảo mật.** Dự đoán chỉ nằm trong RAM khi tính CI. Lưu tổng hợp bootstrap theo lần, hash cả tập chỉ mục và số lượng, không lưu ID riêng. Kiểm tra fold bằng cách tái tạo từ dữ liệu và seed. Không commit dữ liệu thô hay kết quả mức người.
- **Giới hạn phạm vi.** Mọi mục sau RQ1 trong protocol là bản dự kiến. Chỉ chốt sau khi thẩm định tài liệu và thử nghiệm thích hợp ở pha sau. Không được dùng kết quả IFLS để điều chỉnh quy trình.

## 2026-12-16 · sau khi kiểm tra kết quả

- **Protocol được giữ nguyên.** SHA-256 `260397dedeac42735fa433b7662c15cc84c4356f3836261f72ad15b36973dc67`. Lưu bản chụp tại `results/nhanes_to_ifls/complete_study/configs/protocol.yaml`. Khi chốt các phần dự kiến cho giai đoạn sau, dùng bản có phiên bản riêng. Không cập nhật ngược cấu hình RQ1 đã chạy.
- **Sai khác số học.** Điểm AUROC, O/E, intercept lệch tối đa dưới 3 × 10⁻¹⁶. Điểm slope lệch tối đa 6,874 × 10⁻⁸. Cả hai cách ước lượng giải cùng bài toán logistic có intercept tự do. Tất cả dưới dung sai 10⁻⁵. Không thay đổi mô hình hay seed.
- **Độ nhạy.** Không chuyển sang 7 biến dù O/E của biến thể bỏ sắc tộc gần 1 hơn tại IFLS. Slope của cả hai họ vẫn dưới 1. Việc thay đổi bộ biến chính sau khi xem test sẽ gây thiên lệch lựa chọn. Xem [báo cáo](research_experiment_summary.md).
- **Vận hành.** Chạy tuần tự các miền, một luồng mỗi thư viện do máy chỉ còn khoảng 0,9 GiB RAM khả dụng khi kiểm tra. Mỗi mô hình chỉ fit một lần trong một miền và một cấu hình. Các checkpoint chứa chỉ số theo lần bootstrap, bảng gộp và hash, không chứa ID hay dự đoán từng người. Kiểm tra bản chạy độc lập bằng hash của CSV và Parquet, không đòi PDF giống từng byte vì metadata thời gian xuất có thể khác.
- **Quyết định còn mở.** Xác nhận mục tiêu suy luận theo mẫu hay theo dân số, đối chứng trọng số, cách định nghĩa M3 và xử lý phụ thuộc hộ khi n nhỏ, tiêu chí regret và cải thiện AUROC, độ rộng CI Riley và tính sẵn có của prevalence ngoài. Không có lựa chọn pipeline thích nghi nào được thực hiện ở đây. Xem [tài liệu gốc và các giả định](REFERENCES.md).
