# Trạng thái nghiên cứu

## 2026-12-17 · checkpoint Phase 2

Đã hoàn thành triển khai và kiểm tra trên dữ liệu giả. **Dừng trước Phase 3.** Không dùng nhãn khảo sát cho các thử nghiệm cập nhật. Chưa chọn α, mặc định n=0 hay khóa pipeline-v1.

- Phase 1 đã xác minh 120 đối chiếu, 1.600 dòng tổng hợp và 160.000 dòng bootstrap. Không thay đổi notebook 14. Notebook 15 nay gồm 24 cell, đã chạy lại, bổ sung 2 cell code và 6 output cho Phase 2. Hash notebook ghi trong logs/tests.log của Phase 1 chỉ áp dụng cho bản cũ.
- Đọc protocol_phase2.yaml cùng **protocol_phase2_1.yaml** và DECISIONS.md. Mã trong src/shift_diagnosis.py, model_updating.py, zero_label.py, update_evaluation.py. Điều phối và hình trong src/phase2_validation.py và phase2_plots.py. Kiểm tra bằng src/verify_phase2.py và ba tệp test tương ứng.
- [Checkpoint hiện hành](results/nhanes_to_ifls/complete_study/phase2/checkpoint.json) trỏ đến [kết quả v2.1](results/nhanes_to_ifls/complete_study/phase2/validation/fece03e7925b55aa/). Đã qua 44/44 test, 64 lượt smoke riêng, 13.000 lượt kiểm chứng, 16 checkpoint Parquet, 112 dòng đánh giá tích hợp và 20 dòng không nhãn. Sáu CSV và 16 Parquet khớp từng byte với bản 8481f27b70c2a4e0. Không cộng các lần tái lập thành mẫu mới. Bản 07cb85514ec70ed6 là v2.0 đã loại.
- Từ diabetes-project dùng Python của ../.venv312 để chạy lần lượt `-m unittest discover -s tests`, `-m src.phase2_validation --smoke`, `-m src.phase2_validation`, `-m src.verify_phase2`. Script dùng lại các lô có hash hợp lệ. Chỉ có dữ liệu mô phỏng.
- Trước D1, cần thống nhất chấp nhận kiểm định xấp xỉ như quy tắc lựa chọn dự báo hay yêu cầu thẩm định thêm kiểm soát sai số. Chốt tiêu chí lựa chọn D1 và xử lý thiếu hỗ trợ của IW. Các test khóa cấu hình pipeline và bất biến D2 chờ Phase 3–4.

## 2026-12-16 · checkpoint cuối Phase 1

**Đã hoàn tất RQ1-E01 đến E04. Dừng tại đây.** Chưa bắt đầu Phase 2, chưa phát triển trên D1 hay đánh giá thích nghi trên D2. Các kết quả LOGO và IFLS5 ở giai đoạn này chỉ thuộc RQ1. Chưa có pipeline-v1. Không có blocker hiện tại cho Phase 1.

### Kết quả đã kiểm chứng

- [Báo cáo](research_experiment_summary.md) và [notebook 15](notebooks/15_nhanes_ifls_complete_study.ipynb) chứa Answer to RQ1. Notebook đã chạy 6 cell code, 7 hình nhúng. Đã kiểm tra định dạng, câu hỏi nguyên văn, không có cell báo lỗi.
- Kiểm toán notebook 14, notebook 01 và mã xử lý. Tám tệp đầu vào trùng SHA-256 với baseline, tách hộ không giao nhau, 120/120 dòng khớp trong dung sai. Không sửa tệp 14, dữ liệu hay kết quả cũ. Dùng Parquet đã kiểm tra, không chạy lại toàn bộ thu thập từ XPT.
- 5 đích × 2 họ × (M0, đối chứng, một fit development, 5 biến thể) = 80 lần fit mỗi đợt RQ1. Không fit lại trong bootstrap. Tất cả 1.600 dòng chỉ số/hiệu đều có 1.000 lượt hợp lệ. Trên IFLS5, Δ AUROC cùng fit là −0,0770 và −0,0814. O/E đích là 0,7561 và 0,7996. Phân biệt với M0 toàn nguồn có O/E 0,7251 và 0,7151.
- Đã chạy smoke giả lập trước thực nghiệm. [22/22 kiểm thử qua](results/nhanes_to_ifls/complete_study/logs/tests.log), gồm 8 kiểm thử mới. Chạy chính 55,81 giây và lặp từ đầu 56,49 giây trên máy này. [33 tệp trùng từng byte](results/nhanes_to_ifls/complete_study/manifests/verification.json) gồm 12 CSV, manifest split và 20 Parquet. Đã tính kiểm tra lại hiệu theo từng lần, CI và độ phân giải ảnh. Không coi lần tái lập RQ1 là một đợt D2 của pipeline thích nghi.

### Bản đồ tệp

- Đặc tả nguyên văn trong RESEARCH_SPEC.md. Trình tự và cổng kiểm tra trong PLAN.md. NOTEBOOK14_AUDIT.md, DECISIONS.md, REFERENCES.md và protocol.yaml ghi căn cứ, giới hạn, cấu hình và các đề xuất chưa khóa.
- `src/study_data.py` tạo cohort và split. `src/rq1.py` điều phối fit, ghép cặp, ghi kết quả và resume. `src/rq1_metrics.py` tính chỉ số. `src/rq1_plots.py` vẽ hình. `src/verify_rq1.py` xác minh và chạy lặp độc lập. `tests/test_rq1.py` dùng dữ liệu giả. Không sửa src/utils.py.
- [Thư mục mới](results/nhanes_to_ifls/complete_study/) có `rq1/` gồm internal_validation, external_validation, degradation, reference_gap, sensitivity, sensitivity_gap, baseline_comparison, roc, calibration, missing, ifls_eligibility và split_counts. Mỗi dòng chỉ số gắn với thí nghiệm gốc E01, E02 hoặc phép so sánh E04. E03 tính chung trong các bảng này.
- `figures/` có 7 cặp PNG 300 DPI và PDF. `configs/` lưu protocol và run identity. `manifests/` lưu 25 dòng về các tập, hash phiên bản code và dữ liệu, xác minh chạy lặp. `logs/` lưu thời điểm UTC và kiểm thử.
- `checkpoints/<target>/bootstrap.parquet` có 32.000 dòng mỗi đích với 10 chỉ số ở dạng rộng, ghép theo table, target, model, method, repetition. Ba tệp Parquet khác trong mỗi miền lưu metrics, calibration và ROC. complete.json xác nhận hoàn tất và SHA-256. Các checkpoint và thư mục chạy lặp chỉ lưu cục bộ, loại khỏi Git qua .gitignore. .gitattributes bảo toàn kiểu xuống dòng của các bảng đã băm.

### Tái lập từ thư mục diabetes-project trong PowerShell

Chọn môi trường sẵn có `../.venv312` trên Windows. Version chính trong [manifest](results/nhanes_to_ifls/complete_study/manifests/rq1.json), ngoài requirements gốc cần PyYAML 6.0.3, Pillow 13.0.0 và kernel Jupyter (ipykernel 7.4.0, nbformat 5.11.1, nbclient 0.11.0 cho kiểm tra bằng script). Không dùng Python -O.

```powershell
..\.venv312\Scripts\python.exe -m unittest discover -s tests -v
..\.venv312\Scripts\python.exe -m src.verify_rq1
```

Lệnh xác minh toàn bộ cần có checkpoint cục bộ đúng bản chạy này. Khi bị gián đoạn trong cùng môi trường, dùng `..\.venv312\Scripts\python.exe -m src.rq1` để tiếp tục theo miền. Với bản clone khác hoặc hash thay đổi, dùng `..\.venv312\Scripts\python.exe -m src.rq1 --run-name replay_fresh` để chạy riêng. Notebook 14 có thay đổi chưa commit từ trước, nên bản checkout mới có thể khác hash dù thuật toán giống. Không xóa marker để vượt kiểm tra. Khi có checkpoint gốc, `..\.venv312\Scripts\python.exe -m src.verify_rq1 --replay` sẽ tính lại từ đầu trong thư mục riêng và đối chiếu. Notebook 15 mặc định đọc bảng và hình tổng hợp đã kiểm tra, có thể bật RECOMPUTE trong cell đầu để chạy độc lập.

### Đầu vào cần xác nhận cho lượt sau

1. Thống nhất giữ phân tích theo mẫu làm chính hay cần thêm phân tích trọng số khảo sát và nhãn tương đồng. Giữ kết quả hiện tại làm mốc.
2. Trước Phase 2, thảo luận basis M3 cho hai họ, kiểm định hợp lệ khi có hộ, separation và mẫu nhỏ. Chốt cách xử lý thiếu support của race trong LOGO. Sau đó mới triển khai trên dữ liệu giả.
3. Trước khi chọn pipeline, chốt ngưỡng cải thiện AUROC, cách diễn giải regret, độ rộng CI Riley, và nguồn prevalence độc lập nếu có. Không dùng prevalence IFLS-test. Không chạy D2 trước khóa.

## 2026-12-16 · bắt đầu Phase 1

- Repository Git main tại ad6a2fd, notebook 14 đã có thay đổi cục bộ trước phiên. Không khôi phục hoặc ghi đè.
- Đã nhập RESEARCH_SPEC.md và kiểm kê baseline. Phạm vi duy nhất là RQ1. Các phase 2–6 chưa chạy.
- Đã xác nhận Python 3.12.10 hoạt động với ../.venv312 ngoài sandbox hạn chế Python gốc. Không cài thêm gói.
- Kế hoạch ban đầu gồm kiểm thử, đối chiếu E01, đánh giá E02–04, tạo notebook và báo cáo. Kết quả cuối giai đoạn ở trên.
