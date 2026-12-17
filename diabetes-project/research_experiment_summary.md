# Khi chuyển mô hình dự đoán đái tháo đường từ NHANES sang IFLS5

**Báo cáo Phase 1 · 16/12/2026 · RQ1**

[Notebook 15](notebooks/15_nhanes_ifls_complete_study.ipynb) · [Protocol đã chạy](results/nhanes_to_ifls/complete_study/configs/protocol.yaml) · [Kiểm toán baseline](NOTEBOOK14_AUDIT.md) · [Nguồn và công thức](REFERENCES.md)

**Kết quả chính.** Khi giữ cố định mô hình học trên 8.124 người NHANES, AUROC giảm khoảng 0,08 khi đánh giá trên IFLS5. Tổng số ca dự đoán cao hơn số ca ghi nhận, đặc biệt ở nhóm có điểm cao. Trong các lượt giữ lại một nhóm sắc tộc NHANES, mức dự đoán chung có thể lệch rõ dù khoảng tin cậy của thay đổi AUROC vẫn chứa 0. Kết quả chỉ áp dụng cho phân loại đái tháo đường **hiện mắc** trong các mẫu khảo sát đủ điều kiện.

## RQ1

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

## Phase 2 · Kiểm chứng phương pháp trên dữ liệu giả

Với α mô phỏng 5%, [kiểm tra theo họ](results/nhanes_to_ifls/complete_study/phase2/validation/fece03e7925b55aa/family_null.csv) trên 800 người thuộc 600 hộ cho tỷ lệ cập nhật sai khi M0 đúng là 6,6% [5,22%, 8,31%] ở LR và 5,9% [4,60%, 7,54%] ở XGBoost. Khoảng Wilson phản ánh bất định Monte Carlo trong từng thiết kế. Khi M2 đúng ở 400 hộ đôi, 39/500 lần chọn M3. Kết quả cho thấy sai số có thể cao hơn danh nghĩa. Xem [quyết định đổi kiểm định](DECISIONS.md).

Trong một mẫu mô phỏng label shift với tỷ lệ sinh nhãn 22% → 12%, neo đúng tỷ lệ đưa O/E từ 0,609 lên 0,998 với LR và từ 0,614 lên 1,010 với XGBoost. EM ước lượng 13,44% và 14,21%. IW gần như không thay đổi O/E. Không suy rộng sang Indonesia. [Bảng mô phỏng](results/nhanes_to_ifls/complete_study/phase2/validation/fece03e7925b55aa/zero_label.csv).

## Phạm vi các câu hỏi còn lại trên dữ liệu khảo sát

| Câu hỏi | Trạng thái | Bằng chứng phải bổ sung |
|---|---|---|
| RQ2 | Chưa chạy | Kiểm định thích hợp, D1 development, khóa pipeline, D2 theo ngân sách, regret và đối chứng |
| RQ3 | Chưa chạy | Learning curve, n*, độ bất định và đối chiếu Riley |
| RQ4 | Chưa chạy | Các phương pháp U0, giả định, recovery và độ nhạy prevalence |

Phần thảo luận liên RQ và kết luận toàn nghiên cứu dành cho Phase 6. [Tiến độ và hướng dẫn tái lập](PROGRESS.md).
