# Kiểm toán NHANES–IFLS5 · 17/12/2026

**Kết luận.** Cả bốn câu hỏi có bằng chứng thực nghiệm. Không phát hiện nhãn test đi vào bước fit, chọn cập nhật hoặc tuning trên IFLS trong luồng đã kiểm tra. Không thể chứng minh độc lập tuyệt đối vì IFLS-test từng xuất hiện trong notebook 14. Đây là kiểm toán nội bộ mã, dữ liệu và log cục bộ. Hash kiểm tra thay đổi nội dung, không xác thực độc lập thời điểm đăng ký protocol.

[Báo cáo khoa học](research_experiment_summary.md) · [Notebook 15](notebooks/15_nhanes_ifls_complete_study.ipynb) · [Biên bản máy đọc](results/nhanes_to_ifls/complete_study/audit/verification.json) · [Danh mục notebook](results/nhanes_to_ifls/complete_study/audit/notebooks.csv) · [25 cặp hình](results/nhanes_to_ifls/complete_study/audit/figures.csv)

## Bằng chứng theo câu hỏi

| Phạm vi | Kiểm tra | Giới hạn |
|---|---|---|
| RQ1 E01–04 | 120 đối chiếu notebook 14, 1.600 ước lượng và 160.000 lượt bootstrap. Chạy độc lập trong replay_audit_2026-12-17T053416 mất 65 giây. 12 CSV, 1 manifest chia mẫu và 20 Parquet khớp từng byte | Bắt đầu từ NHANES đã xử lý và bảy tệp IFLS. Không tái tạo NHANES từ toàn bộ dữ liệu thô |
| RQ2 E01–09 | 13.000 lượt mô phỏng v2.1. Tái tạo chỉ số lấy mẫu của 5.600 lượt D1 và 1.400 lượt D2. Đối chiếu p-value, mức chọn, dự phòng, 10 chỉ số, oracle và regret. Tính lại lựa chọn α và n = 0 riêng trên D1 | Không khởi chạy chiến dịch D2 mới. Kiểm tra quyết định từ log không chứng minh mọi fit có thể tái lập từng bit |
| RQ3 E01–04 | 100 lượt mỗi ô, giữ cả lỗi. Wilson, bootstrap 10.000 lần theo cùng chỉ số lượt, phân tích duy trì và cận từ 1.000 mẫu hộ. Riley có đối chiếu công thức và ví dụ | Độ rộng đã có trong protocol gốc nhưng việc kiểm chứng số hoàn tất sau D2. Đây là so sánh hậu nghiệm. Không có bootstrap đầy đủ cho từng dự đoán M3 |
| RQ4 E01–05 | M0, U0-π, EM và IW cho hai họ ở năm đích, gồm tình trạng không khả dụng, CI ghép cặp và năm hệ số 0,8–1,2. Kiểm tra hash kết quả Phase 5 | Không có prevalence độc lập. Dịch intercept theo tỷ lệ train là mô phỏng. Không diễn giải là không cần thông tin nhãn |

## Kiểm tra rò rỉ dữ liệu

1. [Chia mẫu](results/nhanes_to_ifls/complete_study/audit/splits.csv). Đối chiếu hash thứ tự 25 tập thành phần. Các đích NHANES được loại khỏi nguồn tương ứng. Không có người trùng train/test trong từng đích. IFLS có 2.791 hộ train, 942 hộ test, giao bằng 0. Nhãn dùng cho phân tầng lúc chia ban đầu, sau đó lấy tiền tố hoán vị không nhìn nhãn. Tái tạo số ca, số hộ, số nhãn và hash mẫu từ seed. Các pseudo-domain chia sẻ nguồn. Việc bỏ từng miền khi tuning chỉ là phân tích độ ổn định.
2. [Đầu vào](src/study_data.py). Đọc đúng tám biến, loại ID, HbA1c, glucose, thuốc và tiền sử đái tháo đường khỏi X. Mã bệnh tim và đột quỵ dùng dòng F/H khác với dòng B tạo nhãn. Imputation, one-hot, spline học trong tập fit. Không dùng test làm đầu vào ước lượng tỷ lệ hay trọng số. Các hạn chế hài hòa có thể gây sai lệch đo lường.
3. [Mức cập nhật](src/model_updating.py). Khi có hộ, chọn một đại diện ngẫu nhiên mỗi hộ cho kiểm định. Fit dự đoán dùng tất cả nhãn đã cấp. Mô hình chỉ train đích và oracle là đối chứng. Tập test dùng để tính chỉ số, không hiệu chỉnh dự đoán. Oracle dùng sau dự đoán. D1 dùng test nội bộ để phát triển nên kết quả D1 có lạc quan do lựa chọn.
4. [Kiểm thử âm](tests/test_audit_study.py). Trên dữ liệu giả, đảo nhãn chưa cấp và nhãn test. Log kiểm định, mẫu và lựa chọn giữ nguyên mặc dù loss thay đổi. Các baseline phụ trong test giả được thay bằng dự đoán kiểm soát. Không coi kiểm thử này là bằng chứng duy nhất.
5. [Bản khóa](results/nhanes_to_ifls/complete_study/rq2/d1/pipeline_v1.json) ghi 04:47:06 UTC, D2 hoàn tất 05:17:26 UTC. Đối chiếu bốn YAML, SHA-256 chuẩn hóa, mã, phiên bản và dữ liệu. α = 0,025 và M0 ở n = 0. Protocol gốc chứa các mục dự kiến. Đọc theo thứ tự protocol.yaml, protocol_phase2.yaml, protocol_phase2_1.yaml, protocol_d1.yaml, pipeline_v1.json. Quy tắc hộ 2.1 thay phiên bản 2.0. Quy tắc kiểm định được dùng cho lựa chọn dự báo, không bảo đảm sai số loại I danh nghĩa.
6. Tỷ lệ IFLS-train chỉ đi vào neo mô phỏng của RQ4. Slope và O/E test dùng để phục hồi một số điểm M1/M2 cho phân tích cận RQ3 là thao tác đánh giá hậu nghiệm, không truyền ngược về pipeline. Khi không khớp chỉ số, giữ cả cận trên và dưới. Không có so sánh như thể IFLS là một cohort chưa từng được quan sát.

## Tái lập

Dùng Windows, Python 3.12.10 và thư mục diabetes-project. [Dependencies](requirements-study.txt) bổ sung công cụ notebook cho requirements ở thư mục cha. Cần quyền đọc dữ liệu khảo sát gốc, NHANES parquet đúng hash, baseline 14 và các kết quả đã lưu. Không công bố dữ liệu cá nhân. Tạo môi trường riêng nếu máy chưa có. Không chuẩn hóa lại xuống dòng của tệp đã khóa.

```powershell
..\.venv312\Scripts\python.exe -m unittest discover -s tests
..\.venv312\Scripts\python.exe -m src.audit_study
```

57 kiểm thử đạt. Lệnh audit xác minh dữ liệu, mô phỏng và bản khóa, tổng hợp bảng và hình trong audit/. Cần checkpoint RQ1 cục bộ. Nếu thiếu, tái tạo trong thư mục riêng bằng `python -m src.rq1 --run-name replay_audit`, kiểm tra với `src.verify_rq1.verify` rồi chỉ phục hồi checkpoint đã đối chiếu từ bản sao. D2 batches là cache bỏ qua trong Git, kiểm tra bổ sung khi có. Không xóa checkpoint để chạy lại. Để đọc kết quả tổng hợp, mở notebook 15 bằng kernel của môi trường này, giữ RECOMPUTE = False và chạy từ đầu. Notebook đã được thực thi trên kernel mới, 51 cell với 20 cell code và 76 output. Mọi bước mặc định đọc kết quả lưu, không gọi huấn luyện D2.

**Phạm vi repository.** Kiểm tra cú pháp và băm 33 tệp Python trong src và tests. Kiểm kê 14 notebook. Notebook 10–12 có kích thước 0 byte, không phải bằng chứng thực nghiệm. Notebook 01, 08, 09 có cell chưa ghi số lần chạy. Các notebook lịch sử được kiểm kê tĩnh, không chạy lại toàn bộ chuỗi mô hình cũ. Notebook 14 giữ nguyên, xem [kiểm toán riêng](NOTEBOOK14_AUDIT.md). Phạm vi kết luận là luồng complete_study, không chứng nhận các thí nghiệm ngoài luồng này.

**Giới hạn tái lập.** Khác biệt phiên bản hoặc xuống dòng có thể làm hash không khớp. Không thay giá trị ghim để vượt kiểm tra. Bản sao chỉ có Git không đủ để xác minh dữ liệu hạn chế hoặc mọi cache. Báo cáo theo từng chỉ số có CI bootstrap cho RQ1, RQ4 và các loss chính cùng regret D2. P10–P90 qua lượt lấy nhãn không phải CI theo hộ cho AUROC hay slope. Không có kiểm định tiền cứu về mức regret chấp nhận được.
