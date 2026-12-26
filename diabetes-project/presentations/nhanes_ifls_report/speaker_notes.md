## 1. Dự đoán đái tháo đường hiện mắc

Bài trình bày nghiên cứu khả năng áp dụng mô hình học từ dữ liệu Hoa Kỳ sang một mẫu tại Indonesia. Đối tượng dự đoán là tình trạng đái tháo đường hiện mắc tại thời điểm khảo sát, không phải nguy cơ phát bệnh trong tương lai.

Mạch báo cáo gồm bốn câu hỏi: hiệu năng thay đổi ra sao khi chuyển quần thể, chọn mức cập nhật bằng cách nào, cần bao nhiêu nhãn địa phương và có thể làm gì khi chưa có nhãn cá nhân. Hai họ mô hình được theo dõi song song là hồi quy logistic với spline và XGBoost.

Điểm cần giữ trong suốt bài là giảm sai số trung bình chưa đồng nghĩa với calibration ổn định. Các kết quả dùng thí nghiệm đã lưu và pipeline đã khóa; không chọn lại cấu hình dựa trên IFLS.

Nguồn: Báo cáo nghiên cứu NHANES–IFLS5, 17/12/2026
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 2. Xếp hạng đúng chưa bảo đảm xác suất đúng

Discrimination là khả năng xếp người có bệnh cao hơn người không bệnh. AUROC khoảng 0,7 nghĩa là trong các cặp ngẫu nhiên gồm một ca dương và một ca âm, mô hình xếp đúng khoảng 70% theo quy ước có tính điểm hòa. Nó không cho biết xác suất 20% có đúng là 20% hay không.

Calibration xét sự phù hợp của xác suất với tần suất quan sát. Ví dụ, trong một nhóm được dự đoán 20%, ta muốn khoảng 20 trong 100 người có bệnh. O/E bằng 1 và slope bằng 1 là các mốc lý tưởng; intercept bằng 0.

Đánh giá calibration dùng nhãn test để đo mức lệch của dự đoán đã cố định. Hiệu chỉnh mô hình là học phép sửa bằng nhãn train rồi mới dự đoán test. Các hệ số calibration được báo cáo trên test không được dùng ngược để sửa dự đoán trong pipeline.

Nguồn: Riley và cs. (2024), BMJ e074820; REFERENCES.md
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 3. Bốn câu hỏi nghiên cứu

RQ1 đánh giá cả khả năng phân biệt và calibration khi đổi quần thể. Để không trộn ảnh hưởng của đổi tập huấn luyện với đổi nơi kiểm tra, nghiên cứu có một phép so sánh cùng mô hình trên hai tập test.

RQ2 hỏi quy trình chọn mức cập nhật theo lượng nhãn có gần phương án tốt nhất khi nhìn lại hay không. Oracle là mốc nhìn lại, không phải một mô hình có thể lựa chọn trước khi biết kết quả test. RQ3 định nghĩa một ngưỡng thành công cụ thể để tìm ngân sách nhãn nhỏ nhất trong lưới đã thử.

RQ4 đánh giá khi chưa có nhãn cá nhân tại đích. Tuy nhiên tỷ lệ mắc tổng hợp cũng là thông tin về nhãn. Vì vậy phải tách trường hợp có nguồn tỷ lệ bên ngoài độc lập khỏi mô phỏng dùng tỷ lệ từ train. Bốn câu hỏi được trả lời bằng kết quả thực tế, kể cả khi giả thuyết ban đầu không được ủng hộ.

Nguồn: RESEARCH_SPEC.md, mục 2; báo cáo khoa học, RQ1–RQ4
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 4. Hai khảo sát, tám đầu vào chung

NHANES cung cấp 10.832 người lớn có nhãn. IFLS bắt đầu từ 31.895 lượt phỏng vấn người lớn, nhưng chỉ 6.242 có HbA1c hợp lệ và 6.238 xác định được nhãn. Việc cần xét nghiệm hợp lệ tạo một bước chọn mẫu đáng kể; mẫu cuối không đại diện tự động cho mọi người được phỏng vấn.

Tám đầu vào là tuổi, giới, sắc tộc, BMI, hút thuốc, vận động, tiền sử bệnh tim và đột quỵ. Tuổi và BMI thiếu được điền trung vị; các biến phân loại dùng giá trị thường gặp nhất. Tất cả phép biến đổi chỉ học trong tập huấn luyện tương ứng.

Nhãn kết hợp tiền sử hoặc thuốc và xét nghiệm, nhưng NHANES còn có glucose, còn IFLS yêu cầu HbA1c hợp lệ. Vận động thiếu 21,79% tại IFLS so với 0,23% tại NHANES. Other là quy tắc ánh xạ đầu vào của mô hình Mỹ, không khẳng định các dân tộc Indonesia tương đương một nhóm sinh học Mỹ.

Nguồn: protocol.yaml; RQ1, ifls_eligibility.csv và missing.csv; RAND IFLS5
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 5. Nguồn được chia riêng cho phép kiểm tra nội bộ

Đọc sơ đồ từ trái sang phải. Toàn bộ 10.832 người NHANES là source. Khi cần đánh giá nội bộ, source được tách thành development 8.124 người và source_test 2.708 người. Hai phần này cộng lại bằng source; không phải ba tập độc lập.

Ở phía đích, 6.238 người IFLS được chia thành target_train 4.678 và target_test 1.560. Các hộ được tách hoàn toàn: 2.791 hộ train và 942 hộ test không giao nhau. Nhãn địa phương để cập nhật chỉ được lấy trong target_train. Mọi chiến lược cùng đánh giá trên target_test.

Với bốn pseudo-domain NHANES, mỗi lần giữ lại một nhóm sắc tộc làm đích, ba nhóm còn lại làm nguồn. Đây là leave-one-group-out. Số source ở dòng Black NH là tổng ba nhóm khác, không phải số người Black NH. Bảng đầy đủ theo đúng thứ tự cột nằm ở phụ lục.

Nguồn: manifests/splits.csv; protocol.yaml, split
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 6. Hai họ mô hình, nhiều cách huấn luyện và cập nhật

LR spline dùng đường cong bậc ba với bốn nút phân vị cho tuổi và BMI. XGBoost kết hợp các cây tăng cường. Hai họ dùng cùng tám đầu vào, nhưng cơ chế biểu diễn khác nhau.

Mỗi họ mô hình có một M0 học trên toàn nguồn. Source-dev là một fit riêng chỉ học trên 75% nguồn. Target-trained học từ đầu trên toàn train đích và là mốc đối chứng thực nghiệm, không phải M1. Với IFLS, số người học của ba cách lần lượt là 10.832, 8.124 và 4.678.

Các mức M1 đến M3 bắt đầu từ mô hình nguồn và dùng số nhãn địa phương được cấp. M1 chỉ dịch intercept, M2 học thêm slope của logit nguồn, M3 thêm các hướng hiệu chỉnh theo họ mô hình. M3 XGBoost chỉ thêm lớp hiệu chỉnh logistic, không học lại cây.

Có hai phép so sánh cần nhớ. Phép thứ nhất so hai mô hình khác nhau, M0 và Target-trained, trên cùng test đích. Phép thứ hai giữ nguyên một Source-dev và so kết quả trên test nguồn với test đích. Nhờ phân biệt này, người xem hiểu vì sao AUROC IFLS của M0 khác AUROC IFLS của Source-dev.

Nguồn: protocol.yaml; protocol_phase2.yaml; protocol_phase2_1.yaml
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 7. RQ1  AUROC giảm khoảng 0,08 khi sang IFLS

Bảng này chỉ dùng Source-dev. Trong mỗi họ, mô hình học một lần từ 8.124 người NHANES rồi dự đoán 2.708 người test nguồn và 1.560 người IFLS-test. Không thay mô hình giữa hai cột.

AUROC giảm từ khoảng 0,79 xuống 0,71. Chênh lệch đích trừ nguồn là âm ở cả hai họ và khoảng tin cậy 95% đều nằm dưới 0. Đồng thời O/E đích thấp hơn 1, intercept âm và slope thấp hơn 1, cho thấy tổng dự đoán quá cao và logit quá phân tán.

Khoảng tin cậy dùng 1.000 lượt bootstrap, theo người tại nguồn và theo hộ tại IFLS, với hai luồng lấy mẫu độc lập. Chúng giữ nguyên mô hình đã fit. Trong bốn miền NHANES, các CI chênh lệch AUROC chứa 0, nhưng điều đó không chứng minh tương đương. Không so trực tiếp độ lớn AUROC và O/E để nói chỉ số nào hỏng nặng hơn vì khác thang đo.

Nguồn: rq1/internal_validation.csv, external_validation.csv, degradation.csv
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 8. RQ1  Học tại đích cải thiện calibration so với M0

Khác slide trước, M0 ở đây học toàn bộ 10.832 người NHANES. Đối chứng Target-trained học từ đầu trên 4.678 người IFLS-train. Cả hai dự đoán cùng 1.560 người IFLS-test, nên có thể dùng bootstrap hộ ghép cặp để đo chênh lệch.

M0 dự đoán tổng xác suất tương đương khoảng 210 hoặc 213 ca trong khi test có 152 ca. O/E vì vậy chỉ khoảng 0,72. Target-trained có O/E gần 1 hơn và slope gần 1 hơn. AUROC cũng cao hơn theo ước lượng điểm, với chênh lệch ghép cặp có CI nằm trên 0 ở cả hai họ.

Đây không phải bảng đã hiệu chỉnh M0. Các hệ số calibration trên test chỉ là phép đo chất lượng dự đoán. Target-trained là một mô hình khác được học từ đầu. Nó là đối chứng thực nghiệm, không phải giới hạn hiệu năng lý thuyết; hai tập huấn luyện còn khác cả kích thước và thành phần mẫu.

Nguồn: rq1/external_validation.csv, reference_gap.csv; CI đầy đủ ở phụ lục
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 9. D1 chọn cấu hình, D2 áp dụng bản đã khóa

D1 gồm bốn nhóm NHANES, hai họ mô hình, bảy mức nhãn và 100 lượt mỗi mức. Các mức là 0, 25, 50, 100, 200, 400 và 800. Mỗi lượt lấy tiền tố lồng nhau của một hoán vị train đích, không chọn mẫu dựa trên nhãn, và dùng chung mẫu cho các ứng viên.

D1 chọn alpha bằng 0,025 và mặc định không nhãn là M0, rồi khóa pipeline trước D2. Closed testing so M0, tiếp theo M1 và M2 với cùng mô hình đầy đủ đủ điều kiện. Dừng ở mức đầu tiên có p lớn hơn hoặc bằng alpha; nếu bác bỏ hết thì chọn mức đầy đủ.

Mô hình đầy đủ phụ thuộc số đơn vị độc lập và hạng thiết kế. Khi có hộ, lấy một người ngẫu nhiên mỗi hộ để kiểm định rồi dùng mọi nhãn được cấp để fit. Nếu mô hình đầy đủ, kiểm định hoặc fit được chọn thất bại, Adaptive về M0 và ghi lỗi. Alpha đã qua lựa chọn nên không được hiểu là bảo đảm sai số kiểm định đúng 2,5%.

Nguồn: protocol_d1.yaml; pipeline_v1.json; Vergouwe và cs. (2017), doi:10.1002/sim.7179
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 10. RQ2  D1 chưa cho thấy Adaptive luôn tốt nhất

Log loss càng thấp càng tốt. Bảng tóm tắt 4.800 lượt có nhãn ở D1 cho thấy Adaptive tốt hơn M0 theo trung bình mô tả, nhưng M1 cố định và Pooled còn thấp hơn. Kết quả D1 dùng để phát triển nên có thể lạc quan do lựa chọn cấu hình.

Oracle nhìn lại loss thấp nhất trong các M0 đến M3 khả dụng ở cùng ngân sách. Regret bằng loss chiến lược trừ loss oracle. Ví dụ minh họa, nếu chiến lược có loss 0,30 và oracle 0,29 thì regret là 0,01. Đây là ví dụ về phép tính, không phải một dòng dữ liệu nghiên cứu.

Regret trung bình của Adaptive là 0,00613, nhưng chưa có ngưỡng đăng ký trước để gọi là nhỏ. Ở 25 nhãn, 770 trên 800 lượt giữ M0, trái với giả thuyết M1 sẽ chiếm đa số. Alpha 0,025 thắng ở ba trong bốn phép bỏ một nhóm; đây chỉ là kiểm tra độ ổn định, không phải đánh giá độc lập mới.

Có bốn mẫu chỉ một lớp khiến Adaptive fallback về M0 và Local-only không fit được. Các lượt này vẫn được ghi nhận, không bị loại để làm đẹp kết quả.

Nguồn: rq2/d1/positive_budgets.csv, selection.csv; pipeline_v1.json
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 11. RQ2  Lợi ích cập nhật phụ thuộc họ mô hình

Mỗi đường biểu diễn log loss trung bình trên 100 lượt lấy nhãn, tất cả đánh giá cùng tập IFLS-test. Trục ngang liệt kê các ngân sách theo lưới, không phải các khoảng số học bằng nhau. M0 là đường nền cố định vì không dùng nhãn địa phương.

Hai họ có diễn biến khác nhau. XGBoost giảm loss ở ngân sách lớn, còn LR gặp nhiều lỗi khi mô hình đầy đủ khó ước lượng. Ở 50 nhãn, trung bình Adaptive tăng loss ở cả hai họ. Vì thế không nên diễn giải cập nhật là luôn có lợi.

Các đường ở đây chỉ là trung bình mô tả. Dải P10 đến P90 ở phụ lục mô tả biến thiên do thay mẫu nhãn trên cùng test; nó không phải khoảng tin cậy bootstrap hộ. Slide tiếp theo sử dụng CI của hiệu log loss tại 800 nhãn để đánh giá mức độ chắc chắn của phép so sánh với M0.

Nguồn: rq2/d2/summary.csv; đường là trung bình lượt, không phải CI
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 12. RQ2  Tại 800 nhãn, XGBoost cải thiện rõ hơn

Bảng trình bày kết quả D2 tại 800 nhãn. Hiệu được tính bằng Adaptive trừ M0 nên âm là có lợi cho Adaptive. Với XGBoost, CI của hiệu loss hoàn toàn dưới 0. Với LR, CI còn chứa 0, nên chưa có bằng chứng rõ về cải thiện.

Sự khác biệt còn nằm ở khả năng ước lượng. LR có 74 lượt fallback: 67 do phân tách và 7 do ma trận thông tin kém điều kiện. Trong 82 lần chọn M0, chỉ 74 lần là quay về vì lỗi; không được đồng nhất mọi lựa chọn M0 với fallback. XGBoost không có fallback tại mức này.

XGBoost chọn M2 trong 65 lượt và M3 trong 25 lượt. Tuy tốt hơn M0, Adaptive vẫn kém M3 cố định về log loss trung bình 0,00568, với CI dương. Regret vẫn dương ở cả hai họ. Tất cả CI có điều kiện trên các mô hình đã fit và một tập test; chưa có điều chỉnh đa so sánh.

Nguồn: audit/ifls.csv; rq2/d2/paired_ci.csv, selection.csv, availability.csv
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 13. RQ3  Chưa đạt n* trong phạm vi 800 nhãn

Mỗi lượt chỉ thành công khi đồng thời đạt cả khoảng O/E và khoảng slope. Sau đó đếm tỷ lệ thành công ở mỗi mức nhãn. n sao là mức đầu tiên trong lưới mà ít nhất 80 trên 100 lượt cùng đạt. Fallback vì lỗi được tính trượt; lựa chọn hợp lệ giữ M0 vẫn được đánh giá bình thường.

XGBoost đạt 56% ở 800 nhãn, còn LR chỉ 2%. LR cao nhất 10% tại 400 nhãn, sau đó giảm cùng với tỷ lệ fallback tăng. Ta không thể kết luận thêm nhãn gây hại từ kết quả này vì thiết kế mô hình đầy đủ và khả năng fit cũng thay đổi theo ngân sách.

Khoảng Wilson cho XGBoost ở 800 là khoảng 46,2 đến 65,3%, vẫn dưới yêu cầu 80%. Nó chỉ mô tả biến thiên Monte Carlo có điều kiện trên test chung. Không đạt trong lưới không cho biết cần chính xác bao nhiêu nhãn ngoài 800. Phân tích cận bootstrap hộ ở phụ lục cũng chưa đạt, nhưng không phải bootstrap lại toàn quy trình.

Nguồn: rq3/success.csv, budgets.csv; n* = mức đầu tiên đạt ≥80% lượt
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 14. RQ3  Riley N phục vụ kiểm định ngoài

Riley N và n sao trả lời hai câu hỏi khác nhau. n sao là lượng nhãn train để cập nhật đủ ổn định. Riley N là số người trong nghiên cứu kiểm định ngoài để ước lượng hiệu năng với độ rộng khoảng tin cậy đã chọn. Không dùng Riley N làm dự báo trực tiếp cho n sao.

Đối chiếu này dùng M0, tỷ lệ test 152 trên 1.560, phân phối logit thực nghiệm và calibration quan sát được. Độ rộng toàn phần CI 95% là 0,2 cho O/E, 0,2 cho slope và 0,1 cho AUROC. Tính từng cỡ mẫu, làm tròn lên và lấy lớn nhất.

Slope quyết định N ở cả hai họ: 4.024 cho LR và 2.718 cho XGBoost, tương ứng khoảng 392 và 265 ca. Đây là đối chiếu hậu nghiệm, công thức được kiểm chứng sau D2 và giả định quan sát độc lập. Chưa hiệu chỉnh phụ thuộc hộ, vì vậy không phải cỡ mẫu sẵn sàng áp dụng cho một khảo sát cụm mới.

Nguồn: rq3/riley.csv; Riley và cs. (2021), doi:10.1002/sim.9025
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 15. RQ4  Neo tỷ lệ sửa mức trung bình, không sửa slope

Ba phương án không dùng nhãn cá nhân cần được phân biệt về thông tin. U0-pi nhận tỷ lệ mắc tổng hợp và dịch intercept để xác suất trung bình trên train đích khớp tỷ lệ đó. Nghiên cứu không có tỷ lệ ngoài độc lập, nên dùng 455 trên 4.678 từ nhãn IFLS-train để mô phỏng.

U0-EM ước lượng prior từ điểm dự đoán nhưng cần giả định label shift và xác suất nguồn tốt. Nó gặp nghiệm biên trên IFLS nên không khả dụng. U0-IW học trọng số nguồn để gần phân bố đầu vào đích, nhưng cần hỗ trợ chung và quan hệ outcome theo đầu vào ổn định. Trên IFLS, trọng số bị chặn nhiều và loss tăng ở cả hai họ.

Neo đúng tỷ lệ mô phỏng đưa O/E về gần 1, nhưng AUROC và slope giữ nguyên vì chỉ dịch intercept. Slope vẫn 0,669 và 0,531. Như vậy kết quả ủng hộ khả năng sửa mức trung bình trong tình huống có prior phù hợp, chưa chứng minh cập nhật hoàn toàn không cần thông tin nhãn.

ESS là cỡ mẫu hiệu dụng sau trọng số. AUC phân biệt nguồn và đích khoảng 0,953 mô tả khác biệt đầu vào, không chứng minh cơ chế covariate shift. D1 thiếu hỗ trợ sắc tộc nên IW đầy đủ không khả dụng; EM gặp nghiệm biên ở Other.

Nguồn: rq4/metrics.csv, diagnostics.csv, sensitivity.csv; Saerens (2002); Sugiyama (2007)
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 16. RQ4  Hiệu quả phụ thuộc độ chính xác của tỷ lệ mắc

Trục ngang là hệ số nhân tỷ lệ mắc lấy từ train, gồm 0,8 đến 1,2. Hệ số 0,8 nghĩa là thấp hơn 20% tương đối, không phải trừ 20 điểm phần trăm. Với mức nền khoảng 9,73%, hai đầu vào biên xấp xỉ 7,78% và 11,67%.

Khi đầu vào đúng tỷ lệ train, O/E trên test gần 1 ở cả hai họ. Nếu đưa tỷ lệ quá thấp, mô hình dự đoán thiếu ca và O/E tăng lên khoảng 1,25. Nếu đưa tỷ lệ quá cao, O/E giảm còn khoảng 0,83 vì dự đoán thừa ca. Hai đường rất gần nhau nên dùng cả màu và ký hiệu để phân biệt.

Phân tích này cố định năm hệ số, không chọn hệ số tốt nhất từ test. Khoảng tin cậy của các phép so sánh zero-label giữ cố định prior, không bao gồm sai số của một nguồn tỷ lệ bên ngoài. Cần nguồn prevalence độc lập, cùng định nghĩa bệnh và phù hợp quần thể trước khi suy luận khả năng ứng dụng.

Nguồn: rq4/sensitivity.csv; oracle_train, đánh giá trên IFLS-test
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 17. Giới hạn xác nhận và phạm vi suy luận

Kiểm toán đã đối chiếu split, mẫu nhãn, bản khóa và bằng chứng thí nghiệm; báo cáo có 57 kiểm thử đạt và không phát hiện rò rỉ nhãn trực tiếp trong luồng được kiểm tra. IFLS-train và test không trùng hộ. Tuy nhiên điều này khác với việc có một đoàn hệ hoàn toàn chưa từng xem.

IFLS-test đã xuất hiện trong notebook 14. D2 không tuning lại trên IFLS nhưng kết quả vẫn không phải xác nhận độc lập lần đầu. Một trăm lượt dùng chung test và các ngân sách dùng mẫu lồng nhau, không phải một trăm nghiên cứu độc lập. CI test giữ nguyên mô hình fit, không gồm bất định huấn luyện lại.

Ngoài ra, định nghĩa nhãn, cách đo biến và lựa chọn người có xét nghiệm khác nhau giữa khảo sát. Không áp dụng trọng số dân số hay toàn bộ cấu trúc khảo sát. Separation, fallback và xấp xỉ kiểm định giới hạn diễn giải. Kết luận phù hợp cho mẫu nghiên cứu và cấu hình đã thử, không phải khuyến cáo lâm sàng hay ước lượng toàn quốc.

Nguồn: AUDIT.md; DECISIONS.md; báo cáo khoa học, Giới hạn phương pháp
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 18. Cải thiện trung bình chưa đủ để triển khai

RQ1 cho thấy AUROC và calibration đều suy giảm khi chuyển từ NHANES sang IFLS. RQ2 cho thấy cập nhật có lợi tùy họ mô hình: XGBoost cải thiện loss rõ hơn ở 800 nhãn, trong khi LR gặp nhiều fallback và chưa có bằng chứng cải thiện rõ theo CI.

RQ3 chưa tìm được n sao trong phạm vi 800 nhãn. Đây là giới hạn của lưới nghiên cứu, không phải bằng chứng rằng không thể đạt ở ngân sách lớn hơn. RQ4 cho thấy prior mô phỏng phù hợp sửa tốt mức dự đoán chung nhưng không sửa slope; EM và IW không cung cấp cơ sở thay thế mặc định M0.

Bước tiếp theo là đánh giá trên một đoàn hệ chưa từng xem, có nguồn tỷ lệ mắc độc lập và cùng định nghĩa outcome. Cần xác định trước regret chấp nhận được và thẩm định cách xử lý separation trên dữ liệu phát triển mới. Không sửa pipeline-v1 dựa trên các kết quả IFLS hiện tại. Mục tiêu là kiểm chứng calibration ổn định, thay vì chỉ theo đuổi một trung bình tốt hơn.

Nguồn: Báo cáo khoa học, Answer to RQ1–RQ4; giữ nguyên pipeline-v1
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 19. Phụ lục A  Số lượng từng tập

Mỗi dòng là một thí nghiệm chọn quần thể đích, không phải số người thuộc sắc tộc ở cột source. Ví dụ Black NH có source 8.473 là người của ba nhóm khác; Black NH đích gồm 1.769 train và 590 test.

Với IFLS, toàn 10.832 người NHANES là source, còn IFLS không nằm trong nguồn. M0 dùng toàn source; Source-dev chỉ dùng development. Target-trained dùng toàn target_train. Kiểm tra phép cộng development với source_test bằng source ở mọi dòng để tránh đếm đôi.

Nguồn: manifests/splits.csv
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 20. Phụ lục B  Ánh xạ biến cần được diễn giải thận trọng

Tuổi được giới hạn từ 18 trở lên và chặn trên ở 80. BMI dùng cân nặng chia bình phương chiều cao, chỉ giữ phép đo có cờ hợp lệ. IFLS ghép bằng hhid14 và pid14, đồng thời kiểm tra pidlink trên các dòng khớp.

Sắc tộc hợp lệ của IFLS được ánh xạ Other để dùng không gian đầu vào Mỹ, còn mã thiếu giữ NA. Không diễn giải đây là tương đương về dân tộc. Hút thuốc ở IFLS dựa vào lịch sử sử dụng sản phẩm và tình trạng hiện tại, khác mốc 100 điếu của NHANES.

Vận động dùng thời lượng mạnh nhân hai cộng vừa, nhưng khoảng thời lượng cắt ngưỡng 150 phút giữ thiếu. IFLS hỏi nhiều môi trường, NHANES tập trung giải trí. Biến bệnh tim IFLS rộng hơn nhồi máu. Các khác biệt có thể tạo sai lệch đo lường, không thể xác định tác động nhân quả bằng phép bỏ biến.

Nguồn: protocol.yaml; RAND IFLS5 (2016); CDC/NCHS, bảng hỏi NHANES
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 21. Phụ lục C  Calibration của LR spline

Mỗi ô trình bày ước lượng điểm và khoảng tin cậy 95%. Đây là đánh giá xác suất đã dự đoán, không phải dùng test để học một phép hiệu chỉnh. M0 học toàn NHANES, Target-trained học toàn IFLS-train.

O/E dưới 1 là tổng dự đoán cao hơn số ca quan sát. Intercept ở đây là calibration-in-the-large, ước lượng với hệ số logit cố định bằng 1. Slope được ước lượng cùng một intercept tự do khác. Do đó không lấy intercept trong bảng này ghép với slope thành một phương trình hiệu chỉnh mới.

Khi so hai mô hình, cần CI của hiệu ghép cặp trong reference_gap.csv; việc hai CI riêng chồng nhau không phải phép kiểm định chênh lệch. CI giữ nguyên mô hình, chỉ lấy lại hộ test.

Nguồn: rq1/external_validation.csv, RQ1-E01; REFERENCES.md
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 22. Phụ lục C  Calibration của XGBoost

Mỗi ô trình bày ước lượng điểm và khoảng tin cậy 95%. Đây là đánh giá xác suất đã dự đoán, không phải dùng test để học một phép hiệu chỉnh. M0 học toàn NHANES, Target-trained học toàn IFLS-train.

O/E dưới 1 là tổng dự đoán cao hơn số ca quan sát. Intercept ở đây là calibration-in-the-large, ước lượng với hệ số logit cố định bằng 1. Slope được ước lượng cùng một intercept tự do khác. Do đó không lấy intercept trong bảng này ghép với slope thành một phương trình hiệu chỉnh mới.

Khi so hai mô hình, cần CI của hiệu ghép cặp trong reference_gap.csv; việc hai CI riêng chồng nhau không phải phép kiểm định chênh lệch. CI giữ nguyên mô hình, chỉ lấy lại hộ test.

Nguồn: rq1/external_validation.csv, RQ1-E01; REFERENCES.md
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 23. Phụ lục D  Closed testing và xử lý thất bại

Ký hiệu z là logit của M0. M1 có một intercept tự do cộng offset z. M2 ước lượng intercept và hệ số z. M3 LR dùng các hướng basis nguồn nhận dạng được, giữ hằng số và z; M3 XGBoost thêm tuổi, BMI và giới lên z cố định.

M2 cần ít nhất 50 đơn vị độc lập. M3 cần ít nhất 200 và 25 đơn vị trên tham số, đồng thời kiểm tra hạng và điều kiện ma trận. Khi mô hình đầy đủ chỉ là M1, dùng kiểm định số ca Poisson-binomial; các mức còn lại dùng tỷ số hợp lý theo giả định của quy trình.

Nếu fit đầy đủ, kiểm định hay refit được chọn lỗi, Adaptive trả M0 và ghi lý do. Chiến lược cố định lùi dần mức khả dụng. Với hộ, kiểm định trên một đại diện ngẫu nhiên mỗi hộ và fit trên mọi nhãn cấp. Mô phỏng cho thấy sai số có thể vượt danh nghĩa; không tuyên bố kiểm soát alpha sau tuning.

Nguồn: protocol_phase2.yaml; protocol_phase2_1.yaml; Vergouwe và cs. (2017)
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 24. Phụ lục E  Lựa chọn mức cập nhật tại IFLS

Bảng giữ nguyên mọi lượt, kể cả thất bại. Tại 25 nhãn cả hai họ đều trả M0. Với LR, tỷ lệ M0 không giảm đều khi tăng số nhãn vì mức mô hình đầy đủ và khả năng ước lượng thay đổi.

Tại 800 nhãn, LR có 82 lượt M0, 13 M1, 3 M2 và 2 M3. Trong 82 lượt M0 có 74 fallback, gồm 67 separation và 7 điều kiện ma trận. XGBoost có 1 M0, 9 M1, 65 M2 và 25 M3, không fallback. Không được loại các lượt lỗi khỏi tỷ lệ thành công của RQ3.

Nguồn: rq2/d2/selection.csv, availability.csv
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 25. Phụ lục F  Các đối chứng tại 800 nhãn

Bảng bổ sung các đối chứng ngoài M0 và Adaptive. Local-only học từ đầu bằng đúng 800 nhãn địa phương. Pooled học lại trên nguồn cộng 800 nhãn, mỗi người có cùng trọng số. Target-trained dùng toàn bộ 4.678 nhãn train nên có ngân sách khác.

Các hàng M1 đến M3 là chiến lược yêu cầu mức cố định, nhưng thực tế có thể lùi xuống mức khả dụng theo quy tắc đã khóa. Oracle chỉ chọn giữa các ứng viên đồng thông tin, không tự động gồm Target-trained. Bảng trung bình là mô tả; so sánh thống kê phải dùng CI ghép cặp tương ứng và chú ý nhiều phép so sánh.

Nguồn: rq2/d2/summary.csv; M1–M3 cố định có thể lùi mức khả dụng
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 26. Phụ lục G  Hai nguồn bất định khác nhau

P10 và P90 là phân vị qua các mẫu nhãn đã lấy trong train. Nó cho biết người nghiên cứu có thể thấy kết quả khác đến đâu khi đổi nhóm người được cấp nhãn, trong khi test vẫn giữ nguyên. Vì vậy không gọi dải này là CI 95%.

Bootstrap hộ lấy lại các hộ trong IFLS-test, giữ nguyên dự đoán và tính lại chỉ số hay hiệu ghép cặp. Trong D2, CI của loss trung bình và regret được tổng hợp qua các lượt fit; oracle được tính lại trong từng mẫu bootstrap. Điều này phản ánh biến thiên test có điều kiện trên các fit, không bao gồm học lại mô hình.

Đối với n sao, còn có bootstrap theo lượt lặp giữ chung chỉ số qua các ngân sách. Phân tích hộ của n sao chỉ là cận vì thiếu một số xác suất cá nhân M3: phần chưa biết được cho trượt hết hoặc đạt hết. Không trình bày cận này như bootstrap đầy đủ toàn bộ quy trình.

Nguồn: rq2/d2/summary.csv, paired_ci.csv; Rutter (2000)
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 27. Phụ lục H  Tài liệu phương pháp

Các tài liệu này là căn cứ cho đánh giá ngoài, cập nhật mô hình và cỡ mẫu kiểm định. Quy trình nghiên cứu có những mở rộng so với phương pháp gốc, gồm hiệu chỉnh score XGBoost, đại diện hộ, ngưỡng kích thước và lựa chọn alpha theo D1. Vì vậy không mặc định mọi bảo đảm lý thuyết của bài gốc được bảo toàn.

Riley 2021 liên quan cỡ mẫu kiểm định ngoài chứ không trực tiếp cho số nhãn cập nhật. Tài liệu đánh giá BMJ nhấn mạnh cần xem cả discrimination, calibration và độ bất định. Chi tiết áp dụng trong repository nằm ở REFERENCES.md và nhật ký quyết định.

Nguồn: REFERENCES.md
https://doi.org/10.1136/bmj-2023-074819
https://doi.org/10.1136/bmj-2023-074820
https://doi.org/10.1002/sim.7179
https://doi.org/10.1002/sim.9025
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 28. Phụ lục I  Nguồn dữ liệu và cập nhật không nhãn

Saerens và cộng sự trình bày điều chỉnh prior bằng EM trong giả định phân bố đầu vào theo từng lớp ổn định. Sugiyama và cộng sự trình bày importance weighting khi quan hệ outcome theo đầu vào không đổi và có hỗ trợ chung. Những giả định này không được xác nhận chỉ bằng domain classifier có AUC cao.

Bảng hỏi RAND IFLS5 và CDC NHANES là nguồn đối chiếu cách hỏi hút thuốc, vận động, tiền sử bệnh và thông tin xét nghiệm. Hướng dẫn IFLS còn mô tả trọng số riêng cho mẫu có xét nghiệm máu. Do nghiên cứu hiện tại không sử dụng đầy đủ trọng số và thiết kế khảo sát, kết quả giới hạn ở mẫu đủ điều kiện.

Nguồn: REFERENCES.md; RAND; CDC/NCHS
https://doi.org/10.1162/089976602753284446
https://www.jmlr.org/papers/v8/sugiyama07a.html
https://www.rand.org/content/dam/rand/pubs/working_papers/WR1100/WR1143z3/RAND_WR1143z3.pdf
https://www.rand.org/content/dam/rand/pubs/working_papers/WR1100/WR1143z2/RAND_WR1143z2.pdf
https://wwwn.cdc.gov/nchs/nhanes/tutorials/varianceestimation.aspx
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 29. Phụ lục J  Nhãn hiện mắc có khác biệt giữa khảo sát

NHANES gắn dương tính khi có chẩn đoán, dùng insulin hoặc thuốc đái tháo đường, hoặc HbA1c từ 6,5% trở lên, hoặc glucose hợp lệ từ 126 mg/dL trở lên. Nhãn âm cần tiền sử không hoặc borderline và HbA1c dưới 6,5%, đồng thời không có điều kiện dương tính. Các trường hợp chưa xác định được nhãn bị loại.

IFLS yêu cầu mọi người trong mẫu phân tích có HbA1c sửa đổi hợp lệ. Dương tính nếu CD05-B xác nhận tiền sử, US18AC xác nhận dùng thuốc, hoặc HbA1c từ 6,5% trở lên. Âm tính khi CD05-B không có tiền sử và không có điều kiện dương tính. Đây là cách tạo outcome của nghiên cứu, không thay cho quy trình chẩn đoán lâm sàng.

Hai định nghĩa không hoàn toàn tương đương. Glucose chỉ góp phần vào nhãn NHANES, còn IFLS có điều kiện chọn mẫu theo HbA1c. Các biến xét nghiệm, thuốc và tiền sử đái tháo đường tạo nhãn được loại khỏi tám đầu vào để tránh rò rỉ trực tiếp.

Nguồn: protocol.yaml, data; src/study_data.py
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md

## 30. Phụ lục K  Tiền xử lý và hai họ mô hình

Với tuổi và BMI thiếu, lấy trung vị từ tập train. Với biến phân loại thiếu, lấy mode từ tập train. One-hot giữ các mức đã học; mức chưa gặp được bỏ qua khi dự đoán. Trong LOGO, sắc tộc đích không có ở nguồn nên khối mã hóa sắc tộc có thể toàn 0. IFLS hợp lệ được đưa về Other đã có ở nguồn.

LR spline là hồi quy logistic với biểu diễn phi tuyến của tuổi và BMI. Spline bậc ba nối các đoạn cong trơn tại bốn nút theo phân vị của train. Nó cho phép quan hệ với log-odds đổi độ cong thay vì ép một đường thẳng; không phải chia người thành bốn nhóm tuổi để học bốn mô hình riêng.

XGBoost kết hợp nhiều cây qua boosting. Cấu hình nền có 200 cây, sâu tối đa 3 và learning rate 0,05; các tham số khác giữ theo protocol. Khi M3 cập nhật XGBoost, cây nguồn vẫn cố định, chỉ học một lớp hiệu chỉnh logistic. Toàn bộ bước điền thiếu, mã hóa và spline không được học từ test.

Nguồn: protocol.yaml, preprocessing và models; AUDIT.md
D:/nckh/diabetes-ml-fairness/diabetes-project/research_experiment_summary.md
