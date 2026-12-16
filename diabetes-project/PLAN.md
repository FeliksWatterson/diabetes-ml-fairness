# Kế hoạch NHANES → IFLS5

Đọc RESEARCH_SPEC.md (nguyên văn), PROGRESS.md (điểm dừng), DECISIONS.md, NOTEBOOK14_AUDIT.md và protocol.yaml trước khi tiếp tục. Đường dẫn tương đối từ diabetes-project. Baseline tại notebooks/14_ifls_transfer.ipynb và hai nhánh external_validation, figures/external_validation trong results/nhanes_to_ifls chỉ đọc. Mọi kết quả mới vào results/nhanes_to_ifls/complete_study. Dùng ../.venv312, không cập nhật gói toàn cục. Không đưa dữ liệu cá nhân, dự đoán cá nhân, ID, trọng số khảo sát cá nhân hay checkpoint chứa các trường này vào Git.

## Phase 1 · chỉ RQ1 trong lượt hiện tại

1. Kiểm kê code, nhãn, file nguồn, version và các bảng/hình cũ. Ghi rõ lịch sử đã xem IFLS. Lưu protocol trước lần fit mới. Đối chiếu SHA-256 của 8 nguồn với manifest cũ.
2. Tách logic hài hòa, kiểm tra join, tính duy nhất, miền giá trị, thiếu dữ liệu và tách hộ. Giữ đúng thứ tự hàng, fold và seed. Tách source trước fit. Kiểm tra trên dữ liệu giả, bao gồm tie, xác suất biên, mẫu suy biến, separation, unknown và kiểm tra rò rỉ.
3. E01 tái lập trên 5 đích × 2 họ × 2 phương pháp. Kiểm tra số mẫu, điểm, CI và số lượt hợp lệ với 120 dòng cũ. E02 fit 10 mô hình trên 75% nguồn và đánh giá hai nơi. E03 tính 7 chỉ số và 3 độ lệch. E04 bootstrap hai loại hiệu, phân tích độ nhạy định trước trên cùng đích.
4. Lưu checkpoint riêng từng quần thể, đối chiếu bootstrap và kết quả, tạo bảng/hình, notebook 15, báo cáo và cập nhật tiến độ. Kiểm tra lại artefact, không sửa notebook 14. Dừng, không chạy adaptive pipeline.

## Các giai đoạn sau, mỗi giai đoạn cần yêu cầu tiếp tục

- **2 · Phương pháp.** Kiểm tra tài liệu, khóa đặc tả M1–M3, basis, kiểm định đóng, quy tắc thất bại, shift và U0. Viết unit tests theo §14 và mô phỏng null, phụ thuộc hộ, phân tách, mất cân bằng, hội tụ và thiếu support. Không áp dụng LRT nếu điều kiện không hợp lệ. Chỉ qua cổng khi có bằng chứng thực nghiệm về hành vi kiểm định.
- **3 · D1.** Khóa tiêu chí trước tuning. Dùng chung permutation, fit và prediction giữa alpha. Chạy 5.600 tổ hợp kể cả n=0, lưu log, candidate availability, regret và so sánh U0 theo quyền thông tin. Đánh giá độ ổn định bỏ từng miền. Xuất pipeline_v1.json gồm version, hash, giờ khóa, quyết định và fallback. Kiểm tra bất biến trước D2.
- **4 · D2.** Chỉ khi pipeline đã khóa. Một chiến dịch 1.400 tổ hợp, resume theo khóa duy nhất. Không nhìn nhãn test để quyết định. Xuất mọi chiến lược ở §10, regret, oracle agreement, tần suất, thất bại, CI điều kiện và learning curves. Phân biệt biến động nhãn với biến động test.
- **5 · RQ3–4.** Dùng kết quả đã lưu. Wilson và bootstrap cùng repetition qua n, phân tích độ bền, n* hoặc kết luận không đạt. Kiểm chứng Riley theo ví dụ chính thức, báo blocker nếu chưa đạt. Tổng hợp U0 cả D1/D2, CI ghép cặp, recovery và sai lệch π tương đối.
- **6 · Tổng hợp.** Chạy kiểm thử tái lập không mở lại D2 để tuning, rà số liệu, protocol và hash, hoàn thiện notebook và research_experiment_summary.md theo §5, §15, checklist §17. Chưa được tuyên bố hoàn thành toàn nghiên cứu trước cổng này.

Sau mỗi giai đoạn lưu code, checkpoint, bảng cấp lần lặp, logs, manifests, cập nhật hai nhật ký và báo file thay đổi, lỗi và câu hỏi còn mở. Không dùng smoke làm kết quả chính.
