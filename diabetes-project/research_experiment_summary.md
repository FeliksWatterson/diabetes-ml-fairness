# Chuyển và cập nhật mô hình phân loại đái tháo đường hiện mắc từ NHANES sang IFLS5

**Báo cáo khoa học · 17/12/2026**

[Notebook 15](notebooks/15_nhanes_ifls_complete_study.ipynb) · [Kiểm toán và tái lập](AUDIT.md) · [Phương pháp và tài liệu](REFERENCES.md) · [Quyết định](DECISIONS.md)

## Tóm tắt

Nghiên cứu cắt ngang đánh giá hai họ mô hình trên bốn nhóm NHANES và một mẫu IFLS5. Cả hai giảm AUROC khoảng 0,08 khi chuyển sang IFLS. Với 800 nhãn địa phương, XGBoost sau cập nhật giảm log loss trung bình nhưng chỉ 56% lượt đạt cả hai tiêu chí calibration. LR spline gặp nhiều lỗi ước lượng. Giả lập một nguồn tỷ lệ mắc chính xác giúp sửa mức dự đoán trung bình nhưng không sửa độ dốc. Kết quả chỉ áp dụng cho mẫu đủ điều kiện và quy trình đã thử.

| Câu hỏi | Bằng chứng chính | Kết luận |
|---|---|---|
| RQ1 · Chuyển miền | Δ AUROC −0,077 và −0,081, cả hai CI dưới 0 | Cả xếp hạng và calibration suy giảm |
| RQ2 · Chọn cập nhật | Regret ở 800 nhãn là 0,00913 và 0,00572 | Lợi ích tùy họ mô hình, chưa có ngưỡng để gọi là gần oracle |
| RQ3 · Ngân sách | Tỷ lệ đạt cao nhất 10% và 56%, yêu cầu 80% | Chưa xác định được n* đến 800 nhãn |
| RQ4 · Không nhãn | O/E mô phỏng đạt 1,001 và 0,997, slope còn 0,669 và 0,531 | Phải phân biệt tỷ lệ ngoài thực sự với tỷ lệ lấy từ nhãn train |

Khi có hai giá trị, thứ tự là LR spline rồi XGBoost. D1 dùng để phát triển. D2 dùng một lần cho đánh giá Adaptive theo bản khóa. IFLS-test đã xuất hiện trong notebook 14. Không có đoàn hệ xác nhận độc lập thứ hai.

## RQ1 · Suy giảm hiệu năng khi chuyển miền

**Mô hình train trên NHANES mất bao nhiêu discrimination và calibration khi áp dụng cho một quần thể khác?**

**Giả thuyết.** Calibration (nhất là calibration-in-the-large) hỏng nặng hơn AUROC.

### Thiết kế và cách đọc

Mẫu NHANES 2015–2018 gồm 10.832 người lớn có nhãn, trong đó 2.274 ca dương. Với mỗi nhóm sắc tộc, lấy ba nhóm còn lại làm nguồn và giữ 25% nhóm đích để kiểm tra, phân tầng theo nhãn. Khi chuyển sang IFLS5 2014–2015, dùng toàn NHANES làm nguồn. Có 6.242 trong 31.895 người lớn IFLS5 có HbA1c hợp lệ, 6.238 người xác định được nhãn, 607 ca dương. Tập train gồm 4.678 người thuộc 2.791 hộ. Tập test gồm 1.560 người thuộc 942 hộ khác, 152 ca dương (9,74%). [Số lượng và hash từng tập](results/nhanes_to_ifls/complete_study/manifests/splits.csv).

Mỗi họ mô hình dùng cùng tám biến gồm tuổi, giới, sắc tộc, BMI, hút thuốc, vận động, tiền sử bệnh tim và đột quỵ. LR spline dùng tuổi và BMI với spline bậc ba, bốn nút phân vị. XGBoost dùng 200 cây sâu tối đa 3. Giữ đúng các thiết lập khác của notebook 14. Các bước điền thiếu, one-hot và spline chỉ học trên tập huấn luyện tương ứng. Nhóm sắc tộc bị giữ lại trong LOGO có khối one-hot toàn 0 tại nguồn khi dự đoán. Ở IFLS5, các mã sắc tộc hợp lệ đều được ánh xạ về Other, một nhóm đã xuất hiện ở nguồn.

| So sánh | Tập huấn luyện | Tập đánh giá | Chiều hiệu và bootstrap |
|---|---|---|---|
| E01, E04 · Đối chứng thực nghiệm | M0 toàn nguồn và Target-trained toàn train đích | Cùng test đích | Học tại đích trừ M0, ghép cặp |
| E02, E04 · Chuyển miền | Một fit Source-dev trên 75% nguồn | 25% nguồn giữ lại và test đích | Đích trừ nguồn, hai mẫu độc lập |
| E04 · Độ nhạy | Mỗi bộ rút gọn và M0 học trên toàn nguồn | Cùng test đích | Bộ rút gọn trừ M0, ghép cặp |

E03 tính AUROC, O/E, calibration intercept với hệ số logit cố định bằng 1, slope với intercept tự do, Brier, log loss và Average Precision. Các hệ số ước lượng trên test chỉ dùng để đánh giá. Mỗi khoảng tin cậy (CI) 95% dùng phân vị 2,5% và 97,5% của 1.000 lượt lấy mẫu lại theo người NHANES hoặc hộ IFLS5. Với hiệu ghép cặp, dùng chính các người hoặc hộ được rút ở cả hai vế. Với hai test riêng, dùng hai luồng ngẫu nhiên độc lập. Toàn bộ 1.600 dòng ước lượng kể cả độ nhạy có đủ 1.000 lượt hợp lệ.

### E01 · Kết quả gốc được tái lập

Cả 120 dòng của [bảng đối chiếu](results/nhanes_to_ifls/complete_study/rq1/baseline_comparison.csv) khớp dung sai 10⁻⁵. Sai khác tối đa dưới 6,88 × 10⁻⁸ ở ước lượng điểm và dưới 2,91 × 10⁻⁷ ở cận CI. Sai khác điểm tập trung ở slope do giải hệ score trực tiếp thay cho tối ưu BFGS. Số người, số ca, số thiếu, các ước lượng AP và Brier có sẵn cũng khớp.

**IFLS5-test, hai cách huấn luyện trên cùng tập đánh giá**

| Mô hình | AUROC [CI 95%] | O/E [CI 95%] | Intercept [CI 95%] | Slope [CI 95%] |
|---|---|---|---|---|
| LR · M0 | 0,7167 [0,6756, 0,7597] | 0,7251 [0,6148, 0,8405] | −0,4112 [−0,6114, −0,2260] | 0,6691 [0,5184, 0,8608] |
| LR · tại đích | 0,7392 [0,6994, 0,7832] | 1,0107 [0,8608, 1,1706] | 0,0128 [−0,1773, 0,1912] | 0,9403 [0,7348, 1,2097] |
| XGBoost · M0 | 0,7014 [0,6615, 0,7427] | 0,7151 [0,6075, 0,8332] | −0,4483 [−0,6569, −0,2485] | 0,5313 [0,4119, 0,6685] |
| XGBoost · tại đích | 0,7400 [0,6993, 0,7823] | 1,0081 [0,8585, 1,1753] | 0,0100 [−0,1836, 0,2003] | 0,8255 [0,6551, 1,0253] |

O/E là số ca quan sát chia tổng xác suất. Với 152 ca ghi nhận, tổng xác suất của hai M0 tương đương khoảng **210 và 213 ca**. Đây là tổng xác suất trên cả mẫu, độc lập với ngưỡng phân loại. Ở nhóm 10% có điểm M0 cao nhất, mỗi nhóm 156 người, LR dự đoán trung bình 40,0% so với 25,0% ghi nhận, XGBoost dự đoán 44,6% so với 19,9% ghi nhận. Các nhóm được chia riêng theo mô hình. [Dữ liệu phân vị](results/nhanes_to_ifls/complete_study/rq1/calibration.csv) · [Đường hiệu chỉnh](results/nhanes_to_ifls/complete_study/figures/calibration_curves.pdf) · [Đường ROC](results/nhanes_to_ifls/complete_study/figures/roc_curves.pdf).

### E02–E04 · Khi cùng một mô hình được đánh giá trên hai miền

Với IFLS5 là đích, một mô hình của mỗi họ học trên 8.124 người Mỹ. Tập kiểm tra nguồn có 2.708 người, 568 ca dương (20,97%). Bảng dưới dùng mô hình này ở cả hai cột. Các giá trị IFLS5 vì vậy khác kết quả M0 ở bảng trước.

| Chỉ số | LR spline, nguồn → đích | Δ LR [CI 95%] | XGBoost, nguồn → đích | Δ XGBoost [CI 95%] |
|---|---|---|---|---|
| AUROC | 0,7914 → 0,7144 | −0,0770 [−0,1221, −0,0271] | 0,7910 → 0,7096 | −0,0814 [−0,1238, −0,0332] |
| O/E | 1,0108 → 0,7561 | −0,2547 [−0,3876, −0,1142] | 1,0172 → 0,7996 | −0,2176 [−0,3594, −0,0658] |
| Intercept | 0,0167 → −0,3556 | −0,3723 [−0,5946, −0,1571] | 0,0268 → −0,2953 | −0,3222 [−0,5579, −0,0879] |
| Slope | 0,9643 → 0,6718 | −0,2926 [−0,4833, −0,0716] | 0,9295 → 0,5503 | −0,3793 [−0,5361, −0,1983] |
| Brier | 0,1374 → 0,0860 | −0,0514 [−0,0645, −0,0389] | 0,1365 → 0,0882 | −0,0483 [−0,0614, −0,0352] |
| Log loss | 0,4203 → 0,3034 | −0,1169 [−0,1536, −0,0793] | 0,4187 → 0,3102 | −0,1085 [−0,1472, −0,0691] |
| AP | 0,4470 → 0,2195 | −0,2275 [−0,2943, −0,1462] | 0,4668 → 0,2046 | −0,2622 [−0,3300, −0,1904] |

Mọi hiệu được tính trước làm tròn. Intercept âm cho thấy mức dự đoán chung quá cao. Slope dưới 1 cho thấy logit dự đoán quá phân tán. Khi chuyển sang IFLS5, sai số tuyệt đối của intercept tăng 0,3389 [0,1178, 0,5158] ở LR và 0,2685 [0,0487, 0,4594] ở XGBoost. Sai số tuyệt đối của slope so với 1 tăng 0,2926 và 0,3793. Trị tuyệt đối của log(O/E) tăng 0,2688 và 0,2066. Xem [chi tiết các hiệu](results/nhanes_to_ifls/complete_study/rq1/degradation.csv). AP, Brier và log loss phụ thuộc vào tỷ lệ dương và thành phần mẫu. Brier và log loss thấp hơn giữa hai miền vẫn có thể đi kèm hiệu chỉnh kém hơn.

**Bốn miền giả lập NHANES.** Mỗi dòng là hai lượt đánh giá trên cùng tập đích với hai họ mô hình riêng.

| Đích | Δ AUROC LR [CI 95%] | Δ AUROC XGBoost [CI 95%] | Δ intercept LR [CI 95%] | Δ intercept XGBoost [CI 95%] |
|---|---|---|---|---|
| White NH | +0,0075 [−0,0335, 0,0492] | +0,0210 [−0,0200, 0,0601] | −0,6944 [−0,9170, −0,4876] | −0,5970 [−0,8188, −0,3841] |
| Black NH | −0,0295 [−0,0723, 0,0140] | −0,0239 [−0,0679, 0,0206] | −0,0855 [−0,3326, 0,1508] | −0,1692 [−0,4118, 0,0619] |
| Hispanic | −0,0165 [−0,0579, 0,0267] | −0,0192 [−0,0633, 0,0234] | +0,1386 [−0,0776, 0,3738] | +0,1700 [−0,0462, 0,4097] |
| Other | +0,0192 [−0,0256, 0,0609] | +0,0221 [−0,0227, 0,0666] | +0,3170 [0,0345, 0,5702] | +0,3853 [0,0942, 0,6413] |

Cả tám CI của Δ AUROC đều chứa 0. Chưa có bằng chứng về tương đương. Tại White NH, O/E đích là 0,6460 và 0,6823, tức dự đoán cao hơn quan sát. Tại Other, O/E là 1,2658 và 1,3383, tức dự đoán thấp hơn quan sát. Ở hai nhóm này, CI của thay đổi intercept và O/E đều loại 0. Tại Black NH và Hispanic, CI của hai thay đổi đều chứa 0. Các kết quả này cho thấy vì sao cần kiểm tra mức dự đoán chung bên cạnh xếp hạng.

![Hiệu đích trừ nguồn, cùng mô hình](results/nhanes_to_ifls/complete_study/figures/degradation_forest.png)

*Hình 1. Cột đầu biểu diễn thay đổi AUROC. Ba cột sau biểu diễn thay đổi độ lệch khỏi giá trị lý tưởng. Giá trị dương ở ba cột này là xấu đi. Các trục khác thang đo.*

### E04 · Học tại đích và độ nhạy

Trên cùng IFLS5-test, [so sánh ghép cặp](results/nhanes_to_ifls/complete_study/rq1/reference_gap.csv) cho thấy đối chứng học tại đích cao hơn M0 về AUROC 0,0225 [0,0068, 0,0380] ở LR và 0,0386 [0,0107, 0,0652] ở XGBoost. Log loss giảm 0,0178 và 0,0302, Brier giảm 0,0057 và 0,0107. CI của cả bốn hiệu loss loại 0. AP tăng 0,0283 và 0,0475 nhưng cả hai CI chứa 0. Kích thước train khác nhau, nên không thể quy lợi thế này chỉ cho yếu tố quốc gia. Ở Hispanic, AUROC của đối chứng thấp hơn M0 theo ước lượng điểm.

| Biến thể trên IFLS5 | Δ AUROC LR [CI 95%] | Δ AUROC XGBoost [CI 95%] | O/E LR và XGBoost | Slope LR và XGBoost |
|---|---|---|---|---|
| Bỏ sắc tộc | +0,0030 [0,0002, 0,0059] | +0,0078 [0,0019, 0,0140] | 0,9592 và 0,9521 | 0,6993 và 0,6015 |
| Bỏ vận động | −0,0038 [−0,0089, 0,0012] | −0,0033 [−0,0089, 0,0027] | 0,7169 và 0,7178 | 0,6546 và 0,5242 |
| Bỏ bệnh tim | −0,0062 [−0,0117, −0,0013] | −0,0055 [−0,0091, −0,0020] | 0,7209 và 0,7160 | 0,6474 và 0,5144 |
| Bỏ hút thuốc | −0,0005 [−0,0030, 0,0022] | +0,0008 [−0,0030, 0,0049] | 0,7172 và 0,7047 | 0,6672 và 0,5352 |
| Tuổi, giới, BMI, đột quỵ | −0,0066 [−0,0150, 0,0018] | +0,0001 [−0,0082, 0,0085] | 0,9446 và 0,9521 | 0,6665 và 0,5838 |

Bỏ sắc tộc làm giảm sai số tuyệt đối của intercept 0,3598 ở LR và 0,3861 ở XGBoost. Tuy vậy, slope còn thấp ở cả hai họ. Việc bỏ hút thuốc hầu như không thay đổi AUROC trong mẫu này. Các phép bỏ biến đồng thời thay đổi hệ số hoặc cấu trúc cây và không xác định được tác động nhân quả của cách hỏi hay mã hóa. Giữ nguyên tám biến chính theo protocol. [Bảng từng biến thể](results/nhanes_to_ifls/complete_study/rq1/sensitivity.csv) · [Chênh lệch ghép cặp](results/nhanes_to_ifls/complete_study/rq1/sensitivity_gap.csv) · [Hình độ nhạy](results/nhanes_to_ifls/complete_study/figures/sensitivity_forest.pdf).

### Answer to RQ1

**Giả thuyết được ủng hộ một phần.** Tại White NH và Other, hai họ mô hình đều lệch về mức dự đoán chung dù thay đổi AUROC chưa rõ. Khi chuyển NHANES sang IFLS5, khả năng phân biệt giảm khoảng 0,08 AUROC ở cả hai họ, đồng thời tổng xác suất quá cao và slope giảm. Không thể kết luận một cách tổng quát rằng hiệu chỉnh suy giảm “nặng hơn” bằng cách so trực tiếp các chênh lệch khác đơn vị. Mức sai lệch có ý nghĩa sử dụng còn phụ thuộc bối cảnh quyết định.

### Giới hạn và hàm ý

- Đã xem IFLS5-test trong notebook 14. RQ1 giữ nguyên fold để đối chiếu. Không sử dụng tập này để chọn biến, ngưỡng hay cấu hình cập nhật thích nghi. Muốn kiểm chứng độc lập hơn cần đoàn hệ khác.
- Các CI có điều kiện trên một cách chia và mô hình đã fit, không có bất định do huấn luyện lại. Các hiệu sai số tuyệt đối có điểm gấp ở mốc lý tưởng. Ưu tiên CI của chỉ số có dấu khi diễn giải. Nhiều so sánh thăm dò chưa điều chỉnh bội. Bốn nguồn LOGO chồng lấn.
- Không áp dụng trọng số khảo sát, PSU và strata của NHANES hoặc đầy đủ thiết kế IFLS. Bootstrap hộ xử lý một phần phụ thuộc. Không suy rộng thành ước lượng toàn quốc.
- Hai khảo sát khác tiêu chí glucose, yêu cầu HbA1c, ngưỡng hút thuốc, môi trường vận động và phạm vi bệnh tim. Vận động thiếu 21,79% ở IFLS5 và 0,23% ở NHANES. Sai khác có thể phản ánh thành phần mẫu, lựa chọn người xét nghiệm hoặc cách đo. Chưa có bằng chứng để phân loại cơ chế dịch chuyển.
- Từ dữ liệu này, kiểm tra cả intercept lẫn slope là cần thiết trước khi nghiên cứu cập nhật. Chưa thể chỉ định một phương pháp cập nhật, số nhãn tối thiểu hoặc ngưỡng quyết định lâm sàng.

## RQ2 · Lựa chọn mức cập nhật

**Câu hỏi.** Theo từng ngân sách nhãn, pipeline có chọn được mức cập nhật gần với phương án tốt nhất khi nhìn lại không? Giả thuyết dự kiến regret thấp và chuyển dần từ chỉnh intercept sang hiệu chỉnh slope rồi sửa hệ số.

Với z là logit nguồn, M0 giữ xác suất, M1 thêm intercept, M2 ước lượng intercept và hệ số của z. M3 bổ sung các hướng nhận dạng được trong basis LR hoặc tuổi, BMI, giới cho XGBoost. M3 của XGBoost là lớp hiệu chỉnh, không huấn luyện lại cây. Các mô hình lồng nhau sử dụng ước lượng không phạt. Mức tối đa phụ thuộc số đơn vị độc lập và hạng ma trận. M2 cần 50 đơn vị, M3 cần ít nhất 200 và 25 đơn vị mỗi tham số. Đây là quy tắc bảo vệ của nghiên cứu.

Theo [Vergouwe và cộng sự](https://doi.org/10.1002/sim.7179), so từng mức với cùng mô hình đầy đủ khả dụng, dừng khi p ≥ α. Dùng tỷ số hợp lý hoặc kiểm định số ca Poisson–binomial khi chỉ xét M1. Chọn đại diện hộ, giới hạn chiều, kiểm định số ca và sửa XGBoost là các mở rộng. Nếu kiểm định hoặc fit được chọn thất bại, Adaptive quay về M0. Chiến lược cố định lùi đến mức khả dụng. Local-only và Pooled lần lượt học từ n nhãn hoặc gộp với nguồn, mỗi người trọng số 1. Mọi đối chiếu dùng cùng test. Oracle chỉ nhìn lại log loss thấp nhất của các ứng viên đồng ngân sách sau dự đoán. Khi n = 0, xét M0, EM và IW đầy đủ khả dụng. Khi có nhãn, xét M0–M3. Regret bằng loss của chiến lược trừ loss của oracle.

### Kiểm chứng trước khi cập nhật · Kiểm chứng phương pháp trên dữ liệu giả

Với α mô phỏng 5%, [kiểm tra theo họ](results/nhanes_to_ifls/complete_study/phase2/validation/fece03e7925b55aa/family_null.csv) trên 800 người thuộc 600 hộ cho tỷ lệ cập nhật sai khi M0 đúng là 6,6% [5,22%, 8,31%] ở LR và 5,9% [4,60%, 7,54%] ở XGBoost. Khoảng Wilson phản ánh bất định Monte Carlo trong từng thiết kế. Khi M2 đúng ở 400 hộ đôi, 39/500 lần chọn M3. Kết quả cho thấy sai số có thể cao hơn danh nghĩa. Xem [quyết định đổi kiểm định](DECISIONS.md).

Trong một mẫu mô phỏng label shift với tỷ lệ sinh nhãn 22% → 12%, neo đúng tỷ lệ đưa O/E từ 0,609 lên 0,998 với LR và từ 0,614 lên 1,010 với XGBoost. EM ước lượng 13,44% và 14,21%. IW gần như không thay đổi O/E. Không suy rộng sang Indonesia. [Bảng mô phỏng](results/nhanes_to_ifls/complete_study/phase2/validation/fece03e7925b55aa/zero_label.csv).

### Phát triển trên NHANES

[Notebook 15](notebooks/15_nhanes_ifls_complete_study.ipynb) · [Kết quả D1](results/nhanes_to_ifls/complete_study/rq2/d1/) · [Cấu hình khóa](results/nhanes_to_ifls/complete_study/rq2/d1/pipeline_v1.json)

**Câu hỏi.** Khi thay đổi số nhãn tại đích, lựa chọn bằng kiểm định đóng gần oracle đến đâu? Có thể cải thiện calibration khi chưa có nhãn không? Giả thuyết ban đầu dự kiến regret nhỏ và mức cập nhật tăng theo n.

**Thiết kế.** Giữ lại lần lượt White NH, Black NH, Hispanic và Other. LR spline và XGBoost học trên ba nhóm khác. Mỗi nhóm có 100 hoán vị độc lập với nhãn trong tập train, lấy các tiền tố lồng nhau. Cùng test cho mọi chiến lược. Không dùng trọng số khảo sát. Cả bốn nhóm nằm trong NHANES và cùng tham gia chọn cấu hình. Bỏ từng nhóm chỉ đánh giá độ ổn định của tuning.

**Kết quả D1.** Chọn α = 0,025 ở 3/4 lần bỏ một nhóm. Khi bỏ White NH, α = 0,01 thắng. M0 là mặc định khi chưa có nhãn. EM gặp nghiệm biên ở Other và IW thiếu hỗ trợ sắc tộc ở cả bốn nhóm.

Trong 4.800 lượt có nhãn, log loss trung bình của pipeline là 0,42184, thấp hơn M0 (0,42461), cao hơn M1 cố định (0,42052) và mô hình gộp (0,41855). Regret trung bình 0,00613, trung vị 0,00109, P95 0,02832 và tối đa 0,58384. Có 32,65% lượt đạt cùng loss với oracle trong sai số 10⁻¹². Chưa có ngưỡng để kết luận regret nhỏ.

Ở n = 25, pipeline giữ M0 trong 770/800 lượt. Đến n = 800, M0 vẫn chiếm 402/800 lượt, M1 tăng lên 338, M2 và M3 lần lượt là 14 và 46. Dữ liệu chưa ủng hộ giả thuyết M1 chiếm đa số khi ít nhãn. α đã qua lựa chọn nên không suy ra kiểm soát sai số loại I danh nghĩa.

**Độ bất định.** IQR regret 0,00587, P90 0,01983. Cực đại ở White NH, LR spline, n = 50, lượt 68 có 11 ca dương. M2 giữ AUROC 0,807 nhưng slope calibration trên test chỉ 0,174. Giữ lượt này trong phân tích. Bốn mẫu một lớp làm Adaptive lùi về M0 và Local-only không fit được. Dải 10–90% phản ánh biến thiên mẫu nhãn trên test cố định. Các lần n = 0 trùng nhau.

**Không nhãn.** Domain AUROC bằng 1 do nhóm phân chia theo sắc tộc. Không thể kết luận cơ chế shift từ kết quả này. EM tăng log loss ở 6 tổ hợp khả dụng. Ví dụ White NH với LR tăng 0,245 (CI 95% ghép cặp 0,216 đến 0,273), Hispanic với XGBoost tăng 0,003 (−0,010 đến 0,015). Dùng 1.000 bootstrap cá nhân, cố định mô hình. Xem [CI và độ nhạy](results/nhanes_to_ifls/complete_study/rq2/d1/zero.csv) và [phục hồi calibration](results/nhanes_to_ifls/complete_study/rq2/d1/recovery.csv). Không có tỷ lệ hiện mắc ngoài khảo sát. Đầu vào mô phỏng ±20% quanh tỷ lệ train và IW bỏ sắc tộc khỏi bước ước lượng trọng số không tham gia chọn mặc định.

### RQ2-E09 · Đánh giá trên IFLS5

[Hiệu năng](results/nhanes_to_ifls/complete_study/rq2/d2/summary.csv) · [So sánh ghép cặp](results/nhanes_to_ifls/complete_study/rq2/d2/paired_ci.csv) · [Lựa chọn](results/nhanes_to_ifls/complete_study/rq2/d2/selection.csv) · [Thất bại](results/nhanes_to_ifls/complete_study/rq2/d2/availability.csv)

**Câu hỏi và giả thuyết.** Pipeline khóa từ NHANES có tiến gần oracle khi chuyển sang Indonesia? Dự kiến ít nhãn chủ yếu chỉnh intercept, sau đó tăng dần độ phức tạp.

**Thiết kế.** 10.832 người NHANES làm nguồn. Hai họ dùng cùng 100 hoán vị của 4.678 người train đích ở bảy ngân sách. Kiểm định trên một người mỗi hộ, fit trên toàn bộ nhãn được cấp. Cùng 1.560 người test thuộc 942 hộ, 152 ca. Baseline IFLS từng được xem ở RQ1. Không chọn lại cấu hình. P10–P90 qua lượt rút nhãn, CI percentile từ 1.000 mẫu hộ ghép cặp trên test cho log loss, Brier và regret. Không sử dụng trọng số khảo sát.

**Kết quả D2.** Với 25 nhãn, cả hai họ đều giữ M0 trong 100/100 lượt. Với 50 nhãn, log loss trung bình tăng so với M0 ở cả hai họ. Giả thuyết M1 chiếm ưu thế khi ít nhãn chưa được ủng hộ.

Ở 800 nhãn, XGBoost chọn M2 trong 65 lượt và M3 trong 25 lượt. Log loss giảm từ 0,31799 xuống 0,29713, chênh lệch −0,02086 (CI 95% −0,02906 đến −0,01166). O/E trung bình chuyển từ 0,715 lên 1,008. M3 cố định vẫn có log loss thấp hơn Adaptive trung bình 0,00568. Regret trung bình là 0,00572, đạt cùng loss với oracle ở 26% lượt.

LR spline ở 800 nhãn có log loss 0,30377 so với 0,30513 của M0. Chênh lệch −0,00136 (CI 95% −0,00262 đến +0,00002) chưa cho thấy cải thiện rõ. Trong 82 lần giữ M0, 67 lần mô hình đầy đủ bị phân tách và 7 lần ma trận thông tin kém điều kiện. Regret trung bình 0,00913, trùng oracle ở 3% lượt.

**Trả lời RQ2.** Lợi ích phụ thuộc họ mô hình và số nhãn. Không có ngưỡng định trước để kết luận regret nhỏ. Các khoảng theo hộ có điều kiện trên các lượt fit, chưa hiệu chỉnh đa so sánh. Kết quả phản ánh một tập test IFLS5 duy nhất. Giữ nguyên pipeline-v1.

![Hiệu năng, regret, tỷ lệ thành công và fallback](results/nhanes_to_ifls/complete_study/audit/ifls.png)

**Hình tổng hợp.** Mỗi điểm tóm tắt 100 lượt trên một tập test. Ở ô A, giá trị âm có lợi cho Adaptive. Thanh sai số là CI 95% theo hộ có điều kiện trên các mô hình đã fit. Ở ô C, đường đứt là yêu cầu 80%. [Số liệu hình](results/nhanes_to_ifls/complete_study/audit/ifls.csv)

### Answer to RQ2

Ở 800 nhãn, CI 95% của regret là 0,00362–0,01472 cho LR và 0,00314–0,00856 cho XGBoost, tính lại oracle trong từng mẫu hộ. XGBoost tốt hơn M0 về log loss nhưng kém M3 cố định 0,00568 (CI 0,00288–0,00854). LR gặp nhiều fallback. Với 25 nhãn cả hai luôn giữ M0. Dữ liệu không ủng hộ dự đoán M1 sẽ chiếm ưu thế ở ngân sách thấp. Không thể kết luận gần tối ưu từ một giá trị regret khi thiếu ngưỡng định trước. Phân tích nhiều ngân sách mang tính thăm dò.

## RQ3 · Nhu cầu nhãn và độ chính xác kiểm định

[Hình 3](results/nhanes_to_ifls/complete_study/rq3/figure3.png) · [Độ ổn định n*](results/nhanes_to_ifls/complete_study/rq3/stability.csv) · [Riley](results/nhanes_to_ifls/complete_study/rq3/riley.csv) · [Zero-label và CI](results/nhanes_to_ifls/complete_study/rq4/metrics.csv) · [Độ nhạy](results/nhanes_to_ifls/complete_study/rq4/sensitivity.csv)

**RQ3-E01–E03. Cần ít nhất bao nhiêu nhãn địa phương để calibration đạt tiêu chí?** Giả thuyết là calibration cần ít nhãn hơn discrimination. Mỗi ngân sách có 100 lượt Adaptive. Thành công cần đồng thời O/E trong [0,9; 1,1] và slope trong [0,8; 1,2]. n* là mức đầu tiên đạt ít nhất 80%. Tiêu chí phân biệt riêng dùng mức tăng AUROC ≥ 0,01 so với M0 trong ít nhất 80% lượt. Đây là tiêu chí ổn định thăm dò. Fallback tính trượt, kể cả khi M0 thay thế có chỉ số tốt. Quyết định hợp lệ giữ M0 vẫn được đánh giá.

Trên D1, Black NH đạt ngay ở n = 0 cho cả hai họ, Hispanic chỉ đạt với LR. White NH đạt tại 800 (81% LR, 86% XGBoost), Other chưa đạt. Xác suất không đạt qua 10.000 mẫu bootstrap lượt lặp ở White NH lần lượt là 33,82% và 3,51%. Giữ chung chỉ số lượt qua các mức n để bảo toàn cấu trúc lồng nhau.

### Answer to RQ3

**IFLS5 chưa đạt n* trong phạm vi n ≤ 800 ở cả hai họ.** LR đạt cao nhất 10% tại 400 rồi giảm còn 2% tại 800 (74 lượt fallback). XGBoost đạt 56% tại 800, khoảng Wilson 95% 46,2–65,3%. Đòi hỏi duy trì ở mọi mức lớn hơn cũng không đạt. Cả 10.000 mẫu bootstrap lượt lặp đều chưa đạt. Wilson chỉ mô tả bất định Monte Carlo trên cùng test. Ở n = 0 chỉ có một quyết định xác định. Tỷ lệ tăng AUROC ≥ 0,01 cao nhất là 0% và 25%. Không thể xếp thứ tự hai nhu cầu nhãn hay ngoại suy ra ngoài lưới.

**Độ nhạy theo hộ.** Không lưu xác suất cá nhân của mọi lượt. Với M0 dùng lại điểm nguồn tái tạo. Với M1/M2, suy ra hệ số biến đổi logit từ tỷ số slope rồi tìm offset theo O/E đã lưu, chỉ giữ khi khớp cả 10 chỉ số trong 10⁻⁷ và không bị clipping. Chỉ dùng để kiểm tra hậu nghiệm. Trong mỗi mẫu hộ, tính lại O/E và chia slope M0 cho hệ số biến đổi. Với M3 và các lượt không khôi phục được, xét hai cận trượt hết hoặc đạt hết. Ngay cả cận trên cũng không có mẫu nào trong 1.000 lần lấy lại hộ đạt 80% tại bất kỳ n nào. Đây là phân tích cận có điều kiện trên mẫu nhãn, không phải bootstrap đầy đủ toàn quy trình.

**RQ3-E04. Riley 2021.** n* đếm nhãn cập nhật. Riley N đếm người cần để ước lượng hiệu năng khi kiểm định ngoài. Dùng M0, tỷ lệ 152/1.560, phân phối logit thực nghiệm và hiệu năng đã quan sát để đối chiếu hậu nghiệm. Protocol ban đầu nêu độ rộng toàn phần CI 95% lần lượt 0,2 cho O/E, 0,2 cho slope, 0,1 cho AUROC. Kiểm chứng công thức sau D2. Không coi đây là thiết kế tiền cứu hoặc cỡ mẫu đã hiệu chỉnh phụ thuộc hộ.

Với O/E, đảo độ rộng CI trên thang log liên tục. Với slope, dùng thông tin Fisher sau khi loại intercept, trọng số p(1−p) theo đường calibration quan sát. Với AUROC, giải bất đẳng thức độ rộng CI như trong pmvalsampsize. Lấy trần từng N và chọn giá trị lớn nhất. Thứ tự O/E, slope, AUROC cho LR là 1.884, 4.024, 1.134 và XGBoost là 1.832, 2.718, 1.177. Slope quyết định tổng N ở cả hai họ, khoảng 392 và 265 ca. Nếu đặt intercept = 0 và slope = 1 riêng cho tính thông tin như mã gói, N tương ứng là 4.383 và 3.605.

Ví dụ pmvalsampsize với tỷ lệ 0,018, AUROC 0,8, logit chuẩn trung bình −5, SD 2,5 và độ rộng O/E bằng 1 cho 905, 4.544, 4.252. Dùng bước SE 0,0001 khớp 905 (đảo liên tục cho 906). Tích phân Gauss–Hermite cho 4.554 thay vì 4.544 mô phỏng, lệch 0,22%. AUROC khớp 4.252. [Riley và cộng sự](https://doi.org/10.1002/sim.9025) · [Mã tính](https://github.com/cran/pmvalsampsize/blob/master/R/pmvalsampsize_bin.R) · [Ví dụ](https://pmvalsampsize.readthedocs.io/en/latest/example.html).

![Hình 3](results/nhanes_to_ifls/complete_study/rq3/figure3.png)

## RQ4 · Cập nhật không nhãn

**RQ4-E01–E05. Khi chưa có nhãn nào (n = 0), các cách cập nhật không dùng nhãn sửa được bao nhiêu?** Giả thuyết neo theo tỷ lệ mắc đã biết sửa được phần lớn sai lệch mức dự đoán trung bình và IW giúp ít. Dùng lại bảng D1, điểm và chẩn đoán D2. Do thiếu xác suất cá nhân, tái tạo riêng M0 và IW từ nhãn nguồn, kiểm tra khớp 10 chỉ số đã lưu trước khi báo cáo. Không chạy lại Adaptive. Không có tỷ lệ mắc độc lập. U0-π mô phỏng dùng tỷ lệ tổng hợp từ nhãn train đích, không dùng nhãn test để neo. Dịch intercept sao cho xác suất trung bình trên X train đích bằng đầu vào. Đánh giá trên test, CI 95% ghép cặp từ 1.000 mẫu cá nhân NHANES hoặc hộ IFLS, giữ nguyên dự đoán.

**Không có tỷ lệ ngoài.** EM cần xác suất nguồn được hiệu chuẩn và phân phối X trong từng lớp ổn định. O/E nội bộ nguồn cho hai họ gần 1 (1,011 và 1,017), slope 0,964 và 0,930. EM gặp nghiệm biên trên IFLS và Other. Ở sáu tổ hợp D1 khả dụng, log loss đều tăng. IW giả định có hỗ trợ chung và P(Y|X) ổn định. Hồi quy logistic phân miền 5 fold, giữ hộ cùng fold, hiệu chỉnh tỷ số cỡ mẫu, chặn trọng số trong [0,05; 20] rồi chuẩn hóa trung bình 1. D1 thiếu hỗ trợ sắc tộc. IW bỏ sắc tộc ở bước tính trọng số chỉ là độ nhạy. IFLS có AUC phân miền 0,953, 83,1% trọng số bị chặn, ESS khoảng 1.194/10.832. Log loss tăng 0,01607 ở LR (CI 0,01072 đến 0,02110) và 0,01026 ở XGBoost (0,00165 đến 0,01897). Không có bằng chứng nên thay mặc định M0.

**Khi có tỷ lệ mô phỏng.** O/E trên D1 nằm trong 0,965–1,032 khi dùng đúng tỷ lệ train. Trên IFLS, 455/4.678 ≈ 9,73% đưa O/E từ 0,725 lên 1,001 và từ 0,715 lên 0,997. Sai số tuyệt đối log(O/E) giảm 99,75% và 99,15%. Recovery là mức giảm chia sai số ban đầu, chỉ báo giảm tuyệt đối nếu mẫu số ≤ 10⁻⁶. Log loss giảm 0,00728 và 0,00834. AUROC không đổi, slope vẫn là 0,669 và 0,531. Với đầu vào thấp hơn 20% tương đối, O/E lần lượt 1,254 và 1,248. Cao hơn 20% cho 0,832 và 0,830. Như vậy lợi ích phụ thuộc độ chính xác của tỷ lệ cung cấp và chưa khắc phục được slope.

![Độ nhạy O/E](results/nhanes_to_ifls/complete_study/rq4/o_e.png)

### Answer to RQ4

Không có nguồn prevalence độc lập trong nghiên cứu. [EM](https://doi.org/10.1162/089976602753284446) và [IW](https://www.jmlr.org/papers/v8/sugiyama07a.html) không cho thấy cải thiện nhất quán. Khi neo bằng tỷ lệ train mô phỏng, CI 95% của chênh lệch log loss so với M0 là −0,01330 đến −0,00088 và −0,01497 đến −0,00115. Các CI này giữ cố định đầu vào prevalence. Chúng không bao gồm sai số ước lượng tỷ lệ ngoài.

## Thảo luận liên RQ

RQ1 cho thấy đồng thời lệch mức dự đoán trung bình và lệch slope. Điều đó giải thích giới hạn của hiệu chỉnh chỉ dịch intercept ở RQ4. RQ2 và RQ3 cho thấy giảm log loss trung bình không bảo đảm đạt calibration trong từng mẫu nhãn. Ví dụ XGBoost ở 400 nhãn có O/E trung bình 1,002 nhưng chỉ 30/100 lượt đạt cả hai mục tiêu. Tỷ lệ đạt giảm của LR ở 800 nhãn đi cùng việc mô hình đầy đủ thường không ước lượng được. Không thể suy ra nhãn bổ sung gây hại.

### Giới hạn phương pháp

Tập đích đã được xem ở bước baseline. Các miền D1 chia sẻ nguồn và các ngân sách dùng mẫu lồng nhau. Không diễn giải 100 lượt như 100 nghiên cứu độc lập. Bootstrap hộ chỉ xử lý một phần thiết kế khảo sát. Không có trọng số dân số, hiệu chỉnh đa so sánh hay tái huấn luyện trong CI test. Định nghĩa nhãn, điều kiện có HbA1c và phép ánh xạ biến khác nhau. Đối chiếu Riley dùng giả định quan sát độc lập, kiểm chứng sau D2. Phân tích hộ của n* là cận do thiếu dự đoán cá nhân. Kết quả không xác lập cơ chế shift hoặc quan hệ nhân quả.

### Hàm ý và hướng tiếp theo

Báo cáo cả O/E, slope, log loss và tần suất fallback khi đánh giá chuyển miền. Trong nghiên cứu tiếp theo, cần đăng ký trước ngưỡng regret, đánh giá phiên bản có xử lý phân tách trên dữ liệu phát triển mới, thu thập prevalence độc lập cùng định nghĩa bệnh và xác nhận trên đoàn hệ chưa từng xem. Cần khảo sát tác động của trọng số và phụ thuộc hộ trước khi suy rộng. Không thay đổi pipeline-v1 theo kết quả IFLS.

### Kết luận

Cập nhật có thể cải thiện chất lượng xác suất trong một số điều kiện. Chưa có bằng chứng rằng một trong hai họ đạt calibration ổn định ở ngân sách đã thử. Không dùng kết quả này để ấn định một số nhãn tối thiểu cho triển khai lâm sàng.
