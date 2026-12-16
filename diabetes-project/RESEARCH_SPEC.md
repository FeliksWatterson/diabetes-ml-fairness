# MASTER TASK — NHANES–IFLS: Cross-population Model Updating Research

# 1. Vai trò và mục tiêu

Hãy đóng vai trò là một Senior Machine Learning Research Engineer có kiến thức chuyên sâu về:

- Clinical Prediction Models.
- Statistical Learning.
- External Validation.
- Domain Shift.
- Model Calibration.
- Transfer Learning.
- Model Updating.
- Statistical Inference.
- Reproducible Research.

Tôi đang thực hiện nghiên cứu khoa học về khả năng tổng quát hóa và cập nhật mô hình dự đoán đái tháo đường khi chuyển sang một quần thể khác, trong điều kiện số lượng nhãn địa phương hạn chế.

Mục tiêu cuối cùng là hoàn thiện thực nghiệm để báo cáo với giảng viên hướng dẫn theo từng Research Question, sau đó sử dụng kết quả để viết research paper.

Dữ liệu nghiên cứu:

- NHANES 2015–2018: Hoa Kỳ.
- IFLS5 2014–2015: Indonesia.
- D1: 4 pseudo-domain từ 4 nhóm sắc tộc NHANES.
- D2: External domain IFLS5.

Notebook hiện tại:

`14_ifls_transfer.ipynb`

Notebook này đã thực hiện một phần RQ1, bao gồm data harmonization, data splitting, Leave-One-Group-Out, Logistic Regression với spline, XGBoost, external validation, bootstrap confidence intervals và target-trained reference.

Hãy kiểm tra thực tế repository để xác nhận những nội dung đã hoàn thành.

Nhiệm vụ là kế thừa những phần đã làm đúng, hoàn thiện những phần còn thiếu và triển khai đầy đủ các thực nghiệm phục vụ cả 4 Research Questions.

Không chỉ đề xuất kế hoạch hoặc pseudocode. Hãy trực tiếp triển khai code, kiểm thử, chạy thực nghiệm và lưu kết quả trong repository theo từng giai đoạn.

---

# 2. Research Questions — Yêu cầu của giảng viên

## RQ1. Mô hình train trên NHANES mất bao nhiêu discrimination và calibration khi áp dụng cho một quần thể khác?

**Giả thuyết:** Calibration (nhất là calibration-in-the-large) hỏng nặng hơn AUROC.

**Cần làm:**

- Train logistic (có spline) và XGBoost trên NHANES.
- Áp dụng nguyên mô hình (M0) lên 4 nhóm sắc tộc NHANES theo leave-one-group-out, và lên IFLS-test.
- Tính AUROC, O/E, calibration intercept, slope, kèm bootstrap CI.
- So với mốc trần: mô hình train ngay trên quần thể đích.

## RQ2. Ở mỗi mức số nhãn n, pipeline đã khóa có chọn được mức cập nhật gần tốt bằng lựa chọn tốt nhất (nhìn lại sau khi biết kết quả) không, trên một quốc gia chưa thấy?

**Giả thuyết:** Regret nhỏ. Khi n nhỏ pipeline chủ yếu chọn chỉnh intercept, n tăng thì chuyển dần sang recalibration và revision.

**Cần làm:**

- Code pipeline: chẩn đoán shift, rồi closed testing chọn M0, M1, M2 hoặc M3.
- D1: chạy trên 4 pseudo-domain NHANES với n ∈ {0, 25, 50, 100, 200, 400, 800}, mỗi mức lặp 100 lần. Chọn tham số pipeline (α, lựa chọn mặc định khi n = 0) rồi khóa thành pipeline-v1.
- D2: chạy pipeline-v1 đúng một lần trên IFLS (mẫu nhãn lấy từ IFLS-train, đánh giá trên IFLS-test).
- So với các chiến lược cố định (luôn M0, M1, M2 hoặc M3), mô hình chỉ train trên n mẫu đích, mô hình pooled, và mốc trần.

## RQ3. Cần ít nhất bao nhiêu nhãn địa phương để calibration đạt tiêu chí, và con số này so với công thức Riley 2021 thế nào?

**Giả thuyết:** Calibration đạt tiêu chí với ít nhãn hơn nhiều so với mức cần để cải thiện discrimination.

**Cần làm:**

- Ghi tiêu chí "đạt" vào protocol.yaml trước khi chạy. Đề xuất: O/E trong 0,9–1,1 và slope trong 0,8–1,2 ở ít nhất 80% số lần lặp.
- Từ learning curve của D2, xác định n*.
- Tính cỡ mẫu theo Riley 2021, dùng tỷ lệ mắc và miscalibration quan sát được, rồi đối chiếu với n*.
- Đầu ra: n* kèm khoảng dao động, đánh dấu trên Hình 3.

## RQ4. Khi chưa có nhãn nào (n = 0), các cách cập nhật không dùng nhãn sửa được bao nhiêu?

**Giả thuyết:** Neo theo tỷ lệ mắc đã biết sửa được phần lớn calibration-in-the-large; importance weighting giúp ít.

**Cần làm:**

- So U0-π (dịch intercept theo tỷ lệ mắc), U0-EM và U0-IW với M0 tại n = 0, trên D1 và D2.
- Chạy sensitivity khi tỷ lệ mắc π đưa vào bị sai ±20%.

---

# 3. Kiểm tra repository trước khi triển khai

Đọc và kiểm tra:

- Toàn bộ `14_ifls_transfer.ipynb`, bao gồm code, Markdown và outputs.
- `src/utils.py`.
- Các notebook tiền xử lý NHANES.
- Các file dữ liệu NHANES và IFLS.
- Các module, configuration và dependencies liên quan.
- Các file CSV, figures và manifests đã được xuất từ thực nghiệm trước.
- Các tài liệu phương pháp luận có sẵn trong repository.

Xác định:

- Những thực nghiệm đã hoàn thành.
- Những thực nghiệm còn thiếu theo từng RQ.
- Những vấn đề phương pháp luận.
- Những nguy cơ Data Leakage.
- Những chức năng có thể tái sử dụng.
- Những phần cần sửa hoặc triển khai mới.

Không mặc định notebook hiện tại hoàn toàn đúng.

Nếu phát hiện lỗi, ghi rõ vị trí, nguyên nhân, ảnh hưởng đến kết quả và phương án sửa.

Tạo file `NOTEBOOK14_AUDIT.md` chứa bảng đánh giá chi tiết theo từng RQ.

Giữ nguyên notebook 14 làm baseline. Không ghi đè notebook này.

Tạo notebook tổng hợp mới, ví dụ:

`15_nhanes_ifls_complete_study.ipynb`

Có thể tách các chức năng tính toán phức tạp sang `src/` để tránh notebook quá dài và khó bảo trì.

---

# 4. Quản lý nhiệm vụ dài và tiến độ nghiên cứu

Do khối lượng thực nghiệm lớn, hãy chia công việc thành từng giai đoạn, không triển khai tất cả RQ đồng thời trong một lượt.

Trước khi triển khai, tạo:

- `RESEARCH_SPEC.md`: lưu toàn bộ đặc tả nghiên cứu và yêu cầu trong prompt này.
- `PLAN.md`: kế hoạch triển khai chi tiết.
- `PROGRESS.md`: tiến độ hiện tại, các công việc đã làm, các công việc tiếp theo.
- `DECISIONS.md`: ghi lại các quyết định phương pháp luận, lý do và tài liệu tham chiếu.
- `protocol.yaml`: protocol thực nghiệm.
- `NOTEBOOK14_AUDIT.md`: đánh giá notebook 14.

Những file này phải đủ chi tiết để một phiên Codex mới có thể tiếp tục công việc mà không cần đọc lại toàn bộ cuộc trò chuyện.

Thứ tự triển khai:

**Phase 1 — Repository Audit, Protocol và RQ1**

- Kiểm tra repository.
- Đánh giá notebook 14.
- Xây dựng protocol.
- Hoàn thiện RQ1.

**Phase 2 — Model Updating Methods**

- Xây dựng shift diagnosis.
- Xây dựng M0, M1, M2, M3.
- Xây dựng closed testing.
- Xây dựng U0-π, U0-EM và U0-IW.
- Unit tests và synthetic experiments.

**Phase 3 — D1 Development**

- Thực nghiệm trên 4 pseudo-domain NHANES.
- Lựa chọn α.
- Lựa chọn default strategy tại n = 0.
- Lựa chọn cấu hình pipeline.
- Khóa pipeline-v1.

**Phase 4 — D2 External Evaluation**

- Chạy pipeline-v1 đã khóa trên IFLS.
- Đánh giá learning curves, regret và các baseline.
- Đánh giá zero-label methods trên IFLS.

**Phase 5 — RQ3 và RQ4 Analysis**

- Xác định n*.
- Tính sample size Riley 2021.
- Phân tích zero-label adaptation.
- Prevalence sensitivity analysis.

**Phase 6 — Final Research Outputs**

- Tổng hợp kết quả.
- Hoàn thiện notebook.
- Kiểm thử khả năng tái lập.
- Viết báo cáo kết quả theo từng RQ.

Sau mỗi phase:

- Lưu toàn bộ code.
- Lưu outputs và checkpoint.
- Cập nhật `PROGRESS.md`.
- Cập nhật `DECISIONS.md`.
- Ghi rõ blockers nếu có.
- Báo cáo các file đã tạo hoặc chỉnh sửa.

Không đánh dấu một phase hoàn thành nếu các thực nghiệm bắt buộc của phase đó chưa được chạy hoặc chưa có kết quả hợp lệ.

---

# 5. Yêu cầu bắt buộc về Markdown và cấu trúc notebook

Notebook phải được tổ chức theo Research Questions, không chỉ theo các bước kỹ thuật lập trình.

Ở đầu notebook, tạo Markdown cell ghi nguyên văn:

- RQ1.
- RQ2.
- RQ3.
- RQ4.
- Giả thuyết tương ứng.
- Các thực nghiệm cần thực hiện.

**Trước mỗi code cell hoặc cụm code cell thực hiện một thí nghiệm, bắt buộc tạo Markdown cell chỉ rõ RQ mà thí nghiệm đó phục vụ.**

Markdown cần trình bày:

1. Mã RQ.
2. Nguyên văn nội dung RQ.
3. Giả thuyết cần kiểm chứng.
4. Experiment ID.
5. Mục đích thực nghiệm.
6. Phương pháp thực hiện.
7. Dữ liệu sử dụng.
8. Metrics.
9. Thực nghiệm này trả lời phần nào của RQ.

Ví dụ:

## RQ1 — External Validation

**Research Question:** Mô hình train trên NHANES mất bao nhiêu discrimination và calibration khi áp dụng cho một quần thể khác?

**Giả thuyết:** Calibration, nhất là calibration-in-the-large, hỏng nặng hơn AUROC.

### Experiment RQ1-E02 — Source Internal Validation

**Mục đích:** Xác định hiệu năng của mô hình trên dữ liệu nguồn chưa được sử dụng để huấn luyện.

**Phương pháp:** Held-out internal validation trên source domain.

**Dữ liệu:** NHANES source-development và source-test.

**Metrics:** AUROC, O/E, calibration intercept, calibration slope và bootstrap CI.

**Ý nghĩa:** Xây dựng mốc tham chiếu để định lượng mức suy giảm khi chuyển từ source sang target.

Sau Markdown này mới đến code thực nghiệm.

Nếu một phần code phục vụ nhiều RQ, ghi rõ tất cả các RQ liên quan và nội dung của chúng.

Ví dụ:

`RQ2 + RQ3 — Learning curves theo ngân sách nhãn địa phương`

Các hàm và bước tiền xử lý dùng chung được đánh dấu:

`Shared Methodology — RQ1/RQ2/RQ3/RQ4`

Sau mỗi cụm thực nghiệm quan trọng, phải có:

- Bảng kết quả.
- Biểu đồ nếu phù hợp.
- Markdown giải thích bản chất của kết quả.
- Ý nghĩa thống kê.
- Ý nghĩa khoa học.
- Hạn chế.

Cuối mỗi RQ tạo mục:

`Answer to RQx`

Trong đó trả lời trực tiếp câu hỏi nghiên cứu bằng số liệu thực nghiệm.

Không chỉ mô tả code làm gì mà phải giải thích tại sao cần thực hiện thí nghiệm đó và kết quả cho biết điều gì.

Markdown sử dụng tiếng Việt, giữ nguyên thuật ngữ chuyên ngành tiếng Anh khi cần.

Code, function names, variable names và filenames sử dụng tiếng Anh.

---

# 6. Data Integrity and Safety

Các yêu cầu bắt buộc:

- Không chỉnh sửa hoặc xóa dữ liệu gốc.
- Không ghi đè notebook 14.
- Không ghi đè các kết quả thực nghiệm baseline.
- Chỉ chỉnh sửa các file trong repository nghiên cứu.
- Không truy cập những thư mục không liên quan.
- Không thay đổi môi trường Python toàn cục.
- Không gửi dữ liệu nghiên cứu lên dịch vụ bên ngoài.
- Không tự ý cài đặt hoặc nâng cấp dependencies nếu có nguy cơ phá vỡ môi trường hiện tại.
- Sử dụng virtual environment hiện có hoặc môi trường riêng của dự án.
- Sử dụng Git để quản lý thay đổi nếu repository đã được khởi tạo.
- Không commit dữ liệu cá nhân, dữ liệu nhạy cảm hoặc file dữ liệu lớn ngoài quy định dự án.
- Không sử dụng các lệnh phá hủy dữ liệu.
- Yêu cầu xác nhận trước khi thực hiện thao tác có nguy cơ mất dữ liệu.

Có thể truy cập Internet để đọc tài liệu khoa học hoặc documentation chính thức nếu được cấp quyền, nhưng không tải dữ liệu nghiên cứu lên Internet.

---

# 7. Protocol và nguyên tắc chống Data Leakage

Tạo `protocol.yaml` trước khi chạy các thực nghiệm mới.

Protocol phải bao gồm:

- Random seeds.
- Feature sets.
- Outcome definition.
- Model configurations.
- Source domain.
- D1 pseudo-domains.
- D2 external domain.
- Data splitting rules.
- Label budgets.
- Number of repetitions.
- Bootstrap settings.
- M0–M3 definitions.
- Shift diagnosis methods.
- Closed testing procedure.
- Alpha search space.
- Pipeline selection objective.
- Primary metric.
- Regret definition.
- Calibration success criteria.
- Discrimination improvement criteria.
- Zero-label adaptation methods.
- Fallback rules.
- Sensitivity analysis.
- Riley sample size settings.
- Rules for missing or invalid results.

Thông số chính:

- Seed: kế thừa từ notebook 14 nếu phù hợp.
- Label budgets: [0, 25, 50, 100, 200, 400, 800].
- Repetitions: 100.
- Bootstrap repetitions: 1000 cho những phân tích yêu cầu bootstrap.
- Confidence level: 95%.

## Nguyên tắc sử dụng dữ liệu

1. Chỉ sử dụng D1 để phát triển và lựa chọn cấu hình pipeline.
2. Không sử dụng IFLS-test để tuning.
3. Không sử dụng IFLS-test để fit preprocessing.
4. Không sử dụng IFLS-test để fit calibration parameters.
5. Không sử dụng IFLS-test để chọn feature set hoặc threshold.
6. Không sử dụng prevalence từ IFLS-test làm đầu vào adaptation.
7. IFLS-train là nguồn lấy n nhãn địa phương và dữ liệu đích chưa có nhãn.
8. Giữ nguyên household-based split của IFLS nếu không phát hiện lỗi.
9. Kiểm tra không trùng household giữa IFLS-train và IFLS-test.
10. Tất cả phương pháp trong cùng repetition phải sử dụng cùng tập n nhãn và cùng target-test.
11. Không sử dụng nhãn nằm ngoài ngân sách n, ngoại trừ empirical ceiling và các oracle simulations đã ghi rõ.
12. Sau khi khóa pipeline-v1, không thay đổi cấu hình dựa trên kết quả D2.

Lưu ý quan trọng: notebook 14 đã đánh giá M0 trên IFLS-test. Vì vậy, không được tuyên bố IFLS-test là một tập dữ liệu hoàn toàn chưa từng được tiếp cận.

Cần báo cáo minh bạch rằng IFLS đã được sử dụng cho baseline evaluation, nhưng không được sử dụng để lựa chọn cấu hình adaptive pipeline.

Nếu cần mức kiểm chứng độc lập nghiêm ngặt hơn, ghi rõ hạn chế và đề xuất external cohort mới. Không tự ý thay đổi thiết kế dữ liệu hiện tại.

Diễn giải yêu cầu D2 chạy đúng một lần là một đợt đánh giá cuối cùng theo pipeline đã khóa, bao gồm đầy đủ 100 repetitions ở mỗi mức n, không phải chỉ một lần lấy mẫu nhãn.

---

# 8. Shared Methodology — Data Preparation

Kế thừa 8 non-laboratory predictors:

- age
- sex
- race_ethnicity
- bmi
- smoking_status
- physical_activity
- heart_attack
- stroke

Outcome:

`diabetes_label`

Kiểm tra các bước:

- Data harmonization.
- Missing value imputation.
- Categorical encoding.
- Feature transformation.
- Spline transformation.
- Unseen categorical levels.
- Outcome construction.
- Eligibility criteria.
- Cohort selection.
- Data splitting.

Đặc biệt kiểm tra:

- Race/ethnicity của IFLS được ánh xạ về Other.
- Nhóm sắc tộc target trong LOGO chưa xuất hiện khi fit source model.
- Physical activity có tỷ lệ missing cao.
- Khác biệt định nghĩa smoking status.
- Khác biệt định nghĩa physical activity.
- Heart attack trong IFLS có thể là proxy cho nhóm bệnh tim rộng hơn.
- Khác biệt định nghĩa diabetes giữa NHANES và IFLS.
- Selection bias liên quan đến yêu cầu HbA1c hợp lệ.
- Complex survey design và survey weights.

Giữ feature set 8 biến của notebook 14 làm baseline để bảo đảm khả năng so sánh, trừ khi phát hiện lỗi nghiêm trọng cần báo cáo.

Đề xuất sensitivity analyses:

- Không có race_ethnicity.
- Không có physical_activity.
- Không có heart_attack.
- Feature set chỉ gồm những biến được harmonize tốt hơn.

Các sensitivity analyses phải được quy định trước và không được dùng để lựa chọn feature set chính dựa trên IFLS-test.

Báo cáo rõ nghiên cứu đang dự đoán prevalent diabetes từ dữ liệu cắt ngang, không tự diễn giải thành nguy cơ phát triển bệnh trong tương lai.

---

# 9. RQ1 — External Validation

## RQ1-E01 — Reproduce Existing Baseline

Tái lập thực nghiệm hiện tại của notebook 14:

- Logistic Regression với spline.
- XGBoost.
- M0 trên 4 pseudo-domain NHANES.
- M0 trên IFLS-test.
- Target-trained reference trên từng miền đích.

Đọc cấu hình mô hình chính xác từ notebook 14.

Không tự ý thay đổi hyperparameters.

Đối chiếu kết quả mới với outputs hiện có và giải thích mọi khác biệt đáng kể.

## RQ1-E02 — Source Internal Validation

Notebook hiện tại cần được kiểm tra xem đã có mốc internal validation trên source hay chưa.

Nếu chưa có, bổ sung:

- Internal validation cho từng lượt LOGO.
- Internal validation cho trường hợp toàn NHANES.

Ưu tiên fit một mô hình trên source-development subset rồi đánh giá cùng mô hình đó trên:

- Source held-out test.
- Target test.

Điều này cho phép đo mức suy giảm source → target của cùng một mô hình.

Có thể bổ sung out-of-fold predictions nhưng phải ghi rõ sự khác biệt về training sample size và model fitting.

Không dùng in-sample predictions làm mốc internal validation.

Giữ riêng kết quả M0 huấn luyện trên toàn bộ source như notebook 14.

## RQ1-E03 — Discrimination and Calibration

Tính:

- AUROC.
- O/E.
- Calibration intercept.
- Calibration slope.
- Brier Score.
- Log Loss.
- Average Precision.

Định nghĩa:

O/E = sum(y) / sum(p).

Calibration intercept được tính bằng logistic regression sử dụng logit(p) làm offset với slope cố định bằng 1.

Calibration slope được tính bằng logistic regression với intercept tự do.

Sử dụng probability clipping để tránh logit vô hạn.

Tính bootstrap CI 95%, 1000 repetitions.

- NHANES: bootstrap theo cá nhân trong baseline, ghi rõ hạn chế về survey design.
- IFLS: ưu tiên cluster bootstrap theo household.
- Khi so sánh hai mô hình trên cùng tập test, sử dụng paired bootstrap.
- Khi so sánh source-test và target-test là hai tập khác nhau, không sử dụng paired bootstrap.

Xuất estimate, CI low, CI high và số bootstrap repetitions hợp lệ.

## RQ1-E04 — Performance Degradation

Tính:

- AUROC target − AUROC source.
- Chênh lệch calibration trước và sau khi chuyển miền.
- Chênh lệch giữa M0 và target-trained reference trên cùng target-test.

Báo cáo các độ lệch calibration:

- abs(log(O/E)).
- abs(calibration intercept).
- abs(calibration slope − 1).

Có thể bổ sung tỷ lệ suy giảm AUROC tương đối với mốc ngẫu nhiên 0.5.

Không trực tiếp so sánh độ lớn của AUROC gap với O/E gap hoặc slope gap như thể chúng có cùng đơn vị.

Đánh giá giả thuyết calibration suy giảm mạnh hơn discrimination một cách thận trọng, sử dụng các metric riêng biệt, độ lệch khỏi giá trị lý tưởng và uncertainty.

Target-trained reference được xem là empirical benchmark, không phải cận trên toán học tuyệt đối.

## RQ1 Outputs

- Source internal validation table.
- External validation table.
- Performance degradation table.
- M0 versus target-trained comparison.
- AUROC forest plot.
- Calibration metrics forest plot.
- ROC curves.
- Calibration curves.
- Bootstrap confidence intervals.
- Sensitivity analysis.
- Answer to RQ1.

---

# 10. RQ2 — Adaptive Model Updating Pipeline

## RQ2-E01 — Shift Diagnosis

Phân tích sự khác biệt source và target bằng:

- Standardized Mean Difference (SMD).
- Kolmogorov–Smirnov Statistic.
- Wasserstein Distance.
- Jensen–Shannon Divergence.
- Missingness shift.
- Source/target domain classifier AUROC.
- Distribution of predicted probabilities.
- Distribution of linear predictors.
- Prevalence shift khi thông tin nhãn được phép sử dụng.

Sử dụng các metric phù hợp với kiểu dữ liệu liên tục hoặc phân loại.

Ghi rõ binning, normalization và smoothing.

Không kết luận pure covariate shift, label shift hoặc concept shift chỉ từ sự khác biệt phân phối biên.

Tại n = 0, không sử dụng outcome labels của target.

Tại n > 0, chỉ sử dụng n nhãn được cấp.

Phải xác định rõ cách shift diagnosis tham gia vào decision pipeline.

Nếu shift diagnosis chỉ được dùng để mô tả và giải thích, ghi rõ điều đó. Không tuyên bố nó điều khiển quá trình lựa chọn mô hình nếu thực tế không có cơ chế như vậy.

## RQ2-E02 — Model Updating Methods

Đặt:

z(x) = logit(p0(x))

Trong đó p0(x) là xác suất dự đoán từ source model M0.

### M0 — No update

p(x) = sigmoid(z(x))

Giữ nguyên source model.

### M1 — Intercept adjustment

p(x) = sigmoid(a + z(x))

Chỉ ước lượng intercept a bằng n nhãn địa phương.

### M2 — Logistic recalibration

p(x) = sigmoid(a + b*z(x))

Ước lượng intercept a và slope b bằng n nhãn địa phương.

Giải thích ảnh hưởng của slope đối với ranking và AUROC.

Nếu áp dụng ràng buộc slope dương, phải sử dụng phương pháp kiểm định tương thích.

### M3 — Model revision

Đối với LR spline:

- Cập nhật các hệ số mô hình trên feature basis đã học từ source.
- Xây dựng revision sao cho các candidate models có quan hệ nested phù hợp.

Đối với XGBoost:

Ưu tiên thiết kế revision dựa trên source logit:

p(x) = sigmoid(a + b*z(x) + g(x))

Trong đó g(x) là thành phần hiệu chỉnh dựa trên features.

Xác định cụ thể cấu trúc g(x), số tham số, cách regularization và điều kiện khả dụng.

Nếu sử dụng fixed feature basis:

- Kiểm tra rank deficiency.
- Kiểm tra collinearity.
- Kiểm tra nested relationships.

Không mặc định XGBoost retraining và logistic recalibration là nested models.

Không sử dụng số cây hoặc số leaf của XGBoost làm degrees of freedom cho likelihood ratio test thông thường.

Không áp dụng chi-square likelihood ratio test tùy tiện lên penalized likelihood.

Định nghĩa M3 ở đây là hướng đề xuất, cần kiểm tra tài liệu và tính hợp lệ trước khi triển khai chính thức.

## RQ2-E03 — Closed Testing

Nghiên cứu phương pháp của Vergouwe et al. (2017):

*A closed testing procedure to select an appropriate method for updating prediction models.*

Triển khai phương pháp dựa trên bài báo gốc hoặc tài liệu phương pháp luận đáng tin cậy.

Xác định:

- Null hypotheses.
- Alternative hypotheses.
- Nested model relationships.
- Test statistics.
- Degrees of freedom.
- Significance level α.
- Decision rules.
- Conditions for validity.

Không tự tạo chuỗi kiểm định p-value độc lập rồi gọi đó là closed testing.

Đối với LR spline, xây dựng closed testing phù hợp với nested models.

Đối với XGBoost, nếu phương pháp gốc không áp dụng trực tiếp, cần xây dựng extension hợp lệ hoặc phương pháp thay thế có cơ sở.

Ghi rõ đây là extension nếu không phải phương pháp nguyên bản.

Thực hiện simulation hoặc unit tests để kiểm tra:

- Nested model relationships.
- Type I error dưới null.
- Correct model selection.
- Small sample behavior.
- Separation.
- Non-convergence.
- Single-class samples.
- Household dependence nếu có.

Nếu chưa tìm được phương pháp kiểm định phù hợp, ghi rõ blocker. Không sử dụng kiểm định sai chỉ để hoàn thành notebook.

Lưu test statistics, p-values, selected models và fallback reasons.

## RQ2-E04 — Label-budget Sampling

Sử dụng:

n = [0, 25, 50, 100, 200, 400, 800]

100 repetitions tại mỗi mức n.

Lấy mẫu không hoàn lại từ target-train.

Trong primary analysis, lấy mẫu ngẫu nhiên không sử dụng nhãn để lựa chọn đối tượng.

Không stratify theo nhãn chưa được cấp nếu điều đó không phù hợp với bối cảnh thu thập nhãn thực tế.

Có thể dùng cùng random permutation để tạo nested subsets giữa các mức n trong cùng repetition.

Ghi nhận:

- Seed.
- Sample IDs hoặc sample hash.
- n_labels.
- n_positive.
- n_negative.
- Number of households.
- Candidate availability.
- Convergence status.

Nếu n nhỏ và thiếu ca dương hoặc ca âm, sử dụng fallback đã định nghĩa trong protocol.

Không âm thầm loại bỏ các repetitions thất bại.

## RQ2-E05 — Baseline Strategies

So sánh các chiến lược:

1. Always M0.
2. Always M1.
3. Always M2.
4. Always M3.
5. Local-only model: train trên n nhãn đích.
6. Pooled model: train trên source data và n nhãn đích.
7. Target-trained reference: train trên toàn bộ target-train.
8. Adaptive pipeline.
9. Hindsight oracle.

Tất cả phương pháp phải sử dụng cùng ngân sách thông tin địa phương, ngoại trừ target-trained reference và oracle scenarios được ghi rõ.

Quy định cách huấn luyện pooled model, weighting và hyperparameters.

Tại n = 0, các phương pháp cần outcome labels phải được đánh dấu unavailable hoặc sử dụng fallback đã khóa.

Ghi rõ requested method và effective method nếu xảy ra fallback.

## RQ2-E06 — Hindsight Oracle and Regret

Đề xuất sử dụng Log Loss làm primary loss.

Lý do: nghiên cứu quan tâm đến chất lượng xác suất dự đoán, không chỉ ranking.

Trong mỗi target, model family, n và repetition:

OracleLoss = min(LogLoss(Mk))

Trong đó Mk là candidate M0–M3 khả dụng dưới cùng ngân sách nhãn.

Regret = LogLoss(pipeline) − OracleLoss.

Oracle chỉ được sử dụng sau khi đã tạo dự đoán trên test.

Không sử dụng oracle để lựa chọn phương pháp tại D2.

Nếu pipeline tại n = 0 được phép chọn một zero-label method, cần xác định tập candidate oracle có cùng quyền truy cập thông tin. Không so sánh các candidate có ngân sách thông tin khác nhau như thể chúng tương đương.

Báo cáo:

- Mean regret.
- Median regret.
- IQR.
- 90th và 95th percentile regret.
- Maximum regret.
- Oracle agreement rate.
- Regret của các fixed strategies.
- Tỷ lệ regret dưới ngưỡng định trước nếu có.

Có thể bổ sung Brier-based regret.

Ngưỡng "regret nhỏ" phải được quy định và giải thích trước D2. Nếu chưa có ngưỡng hợp lý, báo cáo regret liên tục và không tự khẳng định regret nhỏ.

## RQ2-E07 — D1 Development

Thực hiện trên:

- White NH.
- Black NH.
- Hispanic.
- Other.

Hai model families:

- LR spline.
- XGBoost.

Bảy mức n, 100 repetitions.

Tổng cộng:

4 × 2 × 7 × 100 = 5600 scenario-repetitions.

Đây chưa phải tổng số lượt model fitting thực tế.

Tìm kiếm α trên D1.

Grid đề xuất:

[0.01, 0.025, 0.05, 0.10, 0.20]

Xác định cấu hình pipeline dựa trên regret, hiệu năng và độ ổn định theo quy tắc đã ghi trong protocol.

Không coi việc lựa chọn α tối ưu hóa regret là bằng chứng tự động bảo đảm kiểm soát Type I error ở mức α danh nghĩa.

Nếu khả thi, sử dụng leave-one-pseudo-domain-out ở cấp phát triển pipeline để đánh giá độ ổn định.

Đánh giá zero-label methods trên D1 trước khi lựa chọn default strategy tại n = 0.

Phân biệt:

- Trường hợp không có thông tin prevalence bên ngoài.
- Trường hợp có thông tin prevalence bên ngoài.
- Oracle-prevalence simulation.

Không sử dụng prevalence oracle như một nguồn thông tin miễn phí trong thiết kế zero-label thực tế.

## RQ2-E08 — Freeze Pipeline-v1

Sau D1, lưu:

`pipeline_v1.json`

hoặc YAML tương đương.

Bao gồm:

- Selected α.
- Default strategy at n = 0.
- M3 configuration.
- Shift diagnosis rules.
- Decision rules.
- Primary metric.
- Fallback rules.
- Random seeds.
- Protocol hash.
- Pipeline hash.
- Freeze timestamp.
- Code version hoặc Git commit.

Tạo kiểm tra tự động bảo đảm configuration không thay đổi trong D2.

Không thay đổi pipeline sau khi bắt đầu D2.

## RQ2-E09 — D2 External Evaluation

Áp dụng pipeline-v1 trên IFLS.

Tại mỗi model family và mỗi mức n:

- Lấy 100 mẫu nhãn từ IFLS-train.
- Cập nhật mô hình theo pipeline đã khóa.
- Đánh giá trên IFLS-test cố định.

Tổng cộng:

2 × 7 × 100 = 1400 scenario-repetitions.

Tính:

- AUROC.
- O/E.
- Calibration intercept.
- Calibration slope.
- Brier Score.
- Log Loss.
- Regret.
- Selected update level.

So sánh đầy đủ các baseline.

Phân biệt:

- Uncertainty do lấy mẫu n nhãn.
- Uncertainty do kích thước tập test.

Không coi 100 repetitions sử dụng cùng IFLS-test là 100 external validation cohorts độc lập.

Sử dụng paired cluster bootstrap khi đánh giá uncertainty trên IFLS-test nếu phù hợp.

Nếu bootstrap chỉ thực hiện trên predictions đã fit, ghi rõ CI có điều kiện trên các mô hình và mẫu cập nhật hiện có.

## RQ2 Outputs

- Shift diagnosis tables.
- Shift diagnosis plots.
- Closed testing decision logs.
- Candidate availability tables.
- D1 tuning results.
- Frozen pipeline-v1.
- D2 evaluation results.
- Learning curves.
- Regret curves.
- Selection frequency stacked bar charts.
- Oracle agreement rate.
- Baseline comparison tables.
- Failure và fallback rates.
- Answer to RQ2.

---

# 11. RQ3 — Minimum Local Label Budget

## RQ3-E01 — Calibration Success Criteria

Ghi trước trong protocol:

Calibration success nếu đồng thời:

- 0.9 ≤ O/E ≤ 1.1.
- 0.8 ≤ calibration slope ≤ 1.2.

Yêu cầu:

Ít nhất 80% repetitions đạt đồng thời hai tiêu chí.

Sử dụng kết quả D2 đã lưu từ RQ2.

Không fit lại hoặc thay đổi pipeline để đạt tiêu chí.

Các repetitions thất bại phải được xử lý theo protocol, không âm thầm loại bỏ khỏi mẫu số.

## RQ3-E02 — Determine n*

Với mỗi model family:

SuccessRate(n) = số repetitions đạt calibration criteria / tổng repetitions.

n* = mức n nhỏ nhất trong grid có SuccessRate(n) ≥ 0.8.

Tính uncertainty của success rate.

Có thể dùng Wilson interval để mô tả Monte Carlo uncertainty có điều kiện trên tập test cố định.

Đánh giá độ ổn định của n* bằng bootstrap phù hợp, ưu tiên giữ sự phụ thuộc giữa các mức n trong cùng repetition và household clustering.

Nếu success rate không đơn điệu, báo cáo đường cong thực tế và thực hiện sensitivity với tiêu chí duy trì mức đạt ở các ngân sách lớn hơn.

Nếu không có mức nào đạt:

Báo cáo "Chưa đạt trong phạm vi n ≤ 800".

Không tự ngoại suy hoặc bịa đặt n*.

## RQ3-E03 — Minimum Labels for Discrimination

Định nghĩa trước tiêu chí cải thiện discrimination có ý nghĩa.

Ví dụ đề xuất:

AUROC tăng ít nhất 0.01 so với M0, kèm bằng chứng về độ ổn định hoặc confidence interval.

Ghi rõ đây là ngưỡng đề xuất, cần được giải thích và quy định trong protocol.

Tính số nhãn cần thiết để đạt tiêu chí discrimination.

So sánh với n* của calibration.

Lưu ý:

M1 và M2 với slope dương không thay đổi ranking, nên không cải thiện AUROC về mặt lý thuyết.

## RQ3-E04 — Riley 2021

Tham chiếu:

Riley et al. (2021).

*Minimum sample size for external validation of a clinical prediction model with a binary outcome.*

Sử dụng:

- Công thức chính thức từ bài báo.
- Supplementary materials.
- Package `pmvalsampsize` nếu phù hợp.
- Hoặc implementation Python đã được kiểm chứng với công thức hoặc ví dụ chính thức.

Không sử dụng heuristic 10 events per variable hoặc 100 events rồi gọi đó là Riley 2021.

Xác định các inputs cần thiết:

- Target prevalence.
- Anticipated O/E.
- Anticipated calibration slope.
- Linear predictor distribution.
- Anticipated AUROC nếu cần.
- Desired precision.
- Confidence interval widths.

Quy định mục tiêu precision trước D2.

Có thể sử dụng prevalence và miscalibration quan sát được trong D2 để đối chiếu hậu nghiệm theo RQ3, nhưng không dùng để tinh chỉnh pipeline.

Báo cáo sample size cần thiết cho từng metric, số expected events và sample size tổng hợp.

Phân biệt rõ:

- Empirical n*: số nhãn cần để cập nhật mô hình đạt calibration mong muốn.
- Riley N: số mẫu cần để ước lượng hiệu năng với precision mong muốn trong external validation.

Hai đại lượng không có cùng mục đích thống kê và không được diễn giải như hai công thức tương đương.

Nếu không thể triển khai hoặc kiểm chứng công thức Riley, báo cáo blocker rõ ràng.

## RQ3 Outputs

- Calibration success rate table.
- Learning curves.
- n* cho LR spline và XGBoost.
- Uncertainty của n*.
- Minimum label budget for discrimination improvement.
- Riley sample size table.
- Empirical n* versus Riley N.
- Figure 3: calibration success learning curve, đường 80% và vị trí n*.
- Answer to RQ3.

---

# 12. RQ4 — Zero-label Adaptation

## RQ4-E01 — U0-π

Sử dụng target prevalence π từ nguồn thông tin bên ngoài hoặc oracle-prevalence simulation được ghi rõ.

Tìm intercept a thỏa mãn:

mean(sigmoid(z(x) + a)) = π

Sử dụng target-train covariates chưa có nhãn để tính mean.

Có thể dùng numerical root finding.

Sau khi xác định a, đánh giá trên target-test.

Không sử dụng target-test labels để xác định π.

Phân biệt rõ external prevalence thực tế với prevalence oracle lấy từ aggregate target-train labels.

## RQ4-E02 — U0-EM

Triển khai EM-based label shift adaptation dựa trên phương pháp của Saerens, Latinne và Decaestecker (2002):

*Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure.*

Sử dụng:

- Source prior.
- Source model probabilities.
- Unlabeled target-train covariates.

Kiểm tra:

- Source calibration.
- Convergence.
- Tolerance.
- Maximum iterations.
- Numerical stability.
- Estimated target prevalence.

Nếu cần source calibration, chỉ sử dụng dữ liệu nguồn hợp lệ, không dùng target labels.

Ghi rõ giả định label shift.

Không giả định EM chắc chắn hoạt động nếu class-conditional distributions thay đổi.

## RQ4-E03 — U0-IW

Triển khai importance weighting cho covariate shift.

Ước lượng:

w(x) = p_target(x) / p_source(x)

Có thể dùng domain classifier để phân biệt source và target, sau đó chuyển domain probabilities thành density ratios và hiệu chỉnh sampling proportions.

Sử dụng target-train covariates chưa có nhãn và source labels.

Quy định:

- Domain classifier configuration.
- Cross-fitting hoặc regularization.
- Weight clipping.
- Weight normalization.
- Effective Sample Size (ESS).
- Weight diagnostics.
- Common support.

Dùng weights để refit hoặc cập nhật source model theo phương pháp đã quy định.

Kiểm tra vấn đề lack of support, đặc biệt với biến race_ethnicity trong LOGO.

Không sử dụng target outcome labels.

Không giả định importance weighting sẽ cải thiện calibration nếu concept shift hoặc measurement shift tồn tại.

## RQ4-E04 — Zero-label Comparison

So sánh:

- M0.
- U0-π.
- U0-EM.
- U0-IW.

Thực hiện trên D1 và D2, cho cả LR spline và XGBoost.

Tính:

- AUROC.
- O/E.
- Calibration intercept.
- Calibration slope.
- Brier Score.
- Log Loss.
- Bootstrap CI.

Tính calibration error recovery:

Recovery = (Error_M0 − Error_updated) / Error_M0.

Error có thể là:

- abs(log(O/E)).
- abs(calibration intercept).

Nếu Error_M0 gần 0, recovery ratio có thể không ổn định. Khi đó báo cáo absolute error reduction và ghi rõ lý do.

Recovery âm nghĩa là phương pháp cập nhật làm calibration tệ hơn.

## RQ4-E05 — Prevalence Sensitivity Analysis

Thực hiện với prevalence input:

- 0.8 × π.
- 0.9 × π.
- 1.0 × π.
- 1.1 × π.
- 1.2 × π.

Đây là sai lệch tương đối ±20%, không phải ±20 điểm phần trăm.

Giới hạn prevalence trong miền hợp lệ.

Phân tích ảnh hưởng đến:

- O/E.
- Calibration intercept.
- Calibration slope.
- AUROC.
- Brier Score.
- Log Loss.

Nếu U0-EM và U0-IW không sử dụng external prevalence, giữ chúng làm reference không đổi trong phân tích này.

Có thể bổ sung sensitivity riêng cho source prior của EM và weight clipping của IW.

## RQ4 Outputs

- Zero-label adaptation comparison table.
- Estimated prevalence table.
- Calibration error recovery table.
- EM convergence diagnostics.
- Importance weight diagnostics.
- Calibration curves.
- Prevalence sensitivity plots.
- Answer to RQ4.

Lưu ý dependency: các phương pháp zero-label dùng để chọn default strategy tại n = 0 phải được xây dựng và đánh giá trên D1 trước khi freeze pipeline.

---

# 13. Output Management

Tạo thư mục kết quả mới, không ghi đè outputs baseline.

Cấu trúc đề xuất:

results/nhanes_to_ifls/complete_study/

- rq1/
- rq2/d1/
- rq2/d2/
- rq3/
- rq4/
- figures/
- configs/
- manifests/
- logs/
- checkpoints/

Lưu toàn bộ kết quả cấp repetition dưới dạng CSV hoặc Parquet.

Không chỉ lưu các giá trị trung bình.

Schema đề xuất:

- rq
- experiment_id
- dataset
- stage
- target
- model
- method
- n_labels
- repetition
- seed
- n_positive
- n_negative
- selected_method
- effective_method
- metric
- estimate
- ci_low
- ci_high
- status
- fallback_reason

Lưu prediction-level outputs khi cần cho paired comparison và bootstrap, với cơ chế bảo vệ dữ liệu phù hợp.

Lưu:

- Data hashes.
- Split manifests.
- Protocol hash.
- Pipeline hash.
- Library versions.
- Random seeds.
- Model configurations.
- Execution logs.
- Runtime information.

Mỗi biểu đồ cần có:

- Tiêu đề.
- Tên trục.
- Đơn vị.
- Legend.
- Confidence intervals hoặc uncertainty bands nếu phù hợp.
- Dataset và experiment description.

Lưu PNG tối thiểu 300 DPI và PDF hoặc SVG nếu phù hợp.

Biểu đồ cần rõ ràng, chuyên nghiệp, phù hợp với academic paper.

---

# 14. Reproducibility and Testing

Tạo unit tests cho:

- Data split leakage.
- Household leakage.
- Reproducible label sampling.
- Probability range.
- Calibration intercept.
- Calibration slope.
- Nested model relationships.
- Closed testing decision logic.
- AUROC invariance đối với M1 và M2 có slope dương.
- Regret không âm ngoài sai số số học.
- Oracle không tham gia pipeline selection.
- Single-class samples.
- Missing values.
- Unseen categorical categories.
- Separation.
- Convergence failures.
- Importance weight stability.
- Pipeline freeze integrity.
- D2 configuration integrity.

Chạy smoke tests bằng synthetic data hoặc D1 với số repetitions nhỏ.

Chỉ sau khi smoke tests thành công mới chạy full experiments.

Không sử dụng IFLS-test làm tập debug hoặc smoke test cho adaptive pipeline.

Tối ưu thời gian tính toán:

- Cache source models.
- Cache source predictions.
- Cache transformed features.
- Cache test predictions.
- Cache split manifests.
- Không fit lại M0 trong mỗi repetition nếu source data không đổi.
- Tái sử dụng candidate fits giữa các giá trị α nếu hợp lệ.
- Sử dụng parallel processing phù hợp với tài nguyên máy tính.
- Tránh nested parallelism gây quá tải CPU và RAM.
- Checkpoint sau từng nhóm thực nghiệm.
- Hỗ trợ resume sau khi chương trình bị gián đoạn.

Có thể tạo hai chế độ:

- Smoke mode.
- Full experiment mode.

Smoke mode chỉ dùng để kiểm tra code.

Không báo cáo smoke outputs như kết quả nghiên cứu chính thức.

Không giảm 100 repetitions hoặc 1000 bootstrap repetitions một cách âm thầm vì giới hạn tài nguyên.

Nếu không thể chạy full experiments, lưu checkpoint và báo cáo rõ phần chưa hoàn thành.

---

# 15. Scientific Reporting

Tạo file:

`research_experiment_summary.md`

Cấu trúc:

## RQ1

- Research question.
- Hypothesis.
- Experimental design.
- Results.
- Statistical evidence.
- Scientific interpretation.
- Answer to RQ1.
- Limitations.

## RQ2

Cùng cấu trúc, bổ sung:

- Regret.
- Oracle comparison.
- Model selection frequencies.
- Pipeline generalization.

## RQ3

Cùng cấu trúc, bổ sung:

- n*.
- Uncertainty.
- Riley comparison.
- Calibration versus discrimination sample efficiency.

## RQ4

Cùng cấu trúc, bổ sung:

- Zero-label performance.
- Calibration error recovery.
- Prevalence sensitivity.

Cuối báo cáo có:

- Cross-RQ discussion.
- Overall conclusion.
- Methodological limitations.
- Practical implications.
- Future research directions.

Không ép kết quả thực nghiệm phù hợp với giả thuyết.

Nếu giả thuyết không được ủng hộ, báo cáo đúng như vậy.

Không suy diễn quan hệ nhân quả từ các phân tích quan sát.

Không tuyên bố novelty nếu chưa kiểm tra literature.

Không tạo số liệu giả, citation giả hoặc kết quả chưa chạy.

---

# 16. Methodological References

Kiểm tra và sử dụng tài liệu gốc phù hợp, bao gồm:

1. Vergouwe et al. (2017). *A closed testing procedure to select an appropriate method for updating prediction models.*

2. Riley et al. (2021). *Minimum sample size for external validation of a clinical prediction model with a binary outcome.*

3. Saerens, Latinne & Decaestecker (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure.*

4. Tài liệu chính thức của `pmvalsampsize`.

5. Tài liệu về calibration-in-the-large, calibration slope, importance weighting, label shift và clinical prediction model updating.

Kiểm tra chính xác công thức, DOI, tác giả và giả định từ nguồn gốc.

Lưu tài liệu tham chiếu trong `DECISIONS.md` hoặc file references riêng.

Nếu một phương pháp là đề xuất mở rộng thay vì phương pháp đã được công bố, phải ghi rõ.

---

# 17. Tiêu chí hoàn thành toàn bộ nghiên cứu

Chỉ đánh dấu nghiên cứu hoàn thành khi:

- Cả 4 RQ đều có thực nghiệm trực tiếp phục vụ trả lời.
- Mỗi phần code có Markdown ghi rõ RQ và nguyên văn nội dung RQ.
- Có protocol được thiết lập trước thực nghiệm tương ứng.
- Có D1 development.
- Có pipeline-v1 đã khóa.
- Có D2 evaluation đúng thiết kế.
- Có đầy đủ M0–M3.
- Có đầy đủ baseline strategies.
- Có đúng 7 mức label budget.
- Có 100 repetitions mỗi mức.
- Có regret analysis.
- Có selection frequency analysis.
- Có n* hoặc kết luận chưa đạt trong phạm vi ngân sách.
- Có Riley comparison hoặc blocker rõ ràng.
- Có U0-π, U0-EM, U0-IW.
- Có prevalence sensitivity ±20%.
- Có bootstrap confidence intervals theo thiết kế.
- Có đầy đủ tables và figures.
- Có logs, manifests và checkpoints.
- Notebook có khả năng chạy lại trong môi trường phù hợp.
- Không có Data Leakage đã biết.
- Có báo cáo khoa học theo từng RQ.
- Không có kết quả thực nghiệm được bịa đặt.

---

# 18. Yêu cầu bắt đầu ngay — Phase 1

Trong lượt làm việc đầu tiên, chỉ tập trung vào Phase 1:

1. Đọc và kiểm tra repository.
2. Review toàn bộ notebook 14.
3. Tạo `NOTEBOOK14_AUDIT.md`.
4. Tạo `RESEARCH_SPEC.md`.
5. Tạo `PLAN.md`.
6. Tạo `PROGRESS.md`.
7. Tạo `DECISIONS.md`.
8. Xây dựng `protocol.yaml`.
9. Tạo notebook tổng hợp mới.
10. Kế thừa các phần data preparation và experimental design hợp lệ.
11. Hoàn thiện các thực nghiệm còn thiếu của RQ1.
12. Chạy kiểm thử và thực nghiệm RQ1.
13. Lưu đầy đủ outputs.
14. Viết Answer to RQ1 dựa trên kết quả thực tế.

Những nội dung phương pháp luận của RQ2–RQ4 chưa được xác nhận có thể ghi là provisional trong protocol, nhưng phải hoàn thiện và khóa trước khi chạy thực nghiệm tương ứng.

Không tự ý chuyển sang Phase 2 hoặc bắt đầu full D1/D2 experiments trong lượt đầu tiên.

Sau khi hoàn thành Phase 1, dừng tại checkpoint và báo cáo:

- Notebook 14 đã đáp ứng những yêu cầu nào.
- Những vấn đề đã phát hiện.
- Những thay đổi đã thực hiện.
- Các file mới được tạo.
- Kết quả thực nghiệm RQ1.
- Những gì còn thiếu.
- Những quyết định cần người nghiên cứu hoặc giảng viên xác nhận.
- Đề xuất bước tiếp theo.

Nếu gặp blocker, hoàn thành tối đa các phần có thể thực hiện, lưu tiến độ và báo cáo trung thực.

Ưu tiên theo thứ tự:

1. Tính đúng đắn khoa học.
2. Tính hợp lệ thống kê.
3. Không có Data Leakage.
4. Khả năng tái lập.
5. Khả năng trả lời Research Questions.
6. Chất lượng trình bày.
7. Hiệu quả tính toán.

Hãy bắt đầu thực hiện Phase 1 ngay bây giờ.