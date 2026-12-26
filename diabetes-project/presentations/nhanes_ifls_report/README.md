# Báo cáo NHANES–IFLS5

- `NHANES_IFLS5_bao_cao_editable.pptx`: bản trình chiếu chỉnh sửa được, 18 slide chính và 12 slide phụ lục. Có speaker notes cho cả 30 slide, bảng native và 5 biểu đồ native với bảng dữ liệu Excel nhúng.
- `NHANES_IFLS5_bao_cao.pdf`: bản xem nhanh xuất từ PowerPoint.
- `speaker_notes.md`: ghi chú thuyết trình dạng văn bản.

Trình bày slide 1–18 trong khoảng 15–20 phút. Các slide 19–30 phục vụ hỏi đáp. Tên tác giả và đơn vị để trống để người trình bày điền.

Số liệu đọc từ các bảng đã lưu trong `results/nhanes_to_ifls/complete_study/`. Phân biệt M0 toàn nguồn, Source-dev 75% nguồn và Target-trained toàn train đích. Không thay pipeline, không huấn luyện lại D2. Các mục provisional và checkpoint cũ trong tài liệu được hiểu theo lịch sử phiên bản; quyết định cuối dùng protocol bổ sung, pipeline-v1, báo cáo khoa học và AUDIT.md.

Kiểm tra: PowerPoint mở và xuất được PPTX/PDF; 30 bản render đã được rà soát; kiểm tra kích thước textbox và ô bảng không ghi nhận tràn chữ. Cấu trúc tệp có 30 trang ghi chú, 5 biểu đồ native và 5 workbook nhúng. Biểu đồ đọc trực tiếp CSV; bảng CI giữ nguyên chiều hiệu và cách tính bất định. Mã dựng và bản render nằm trong `build/`.

Để dựng lại từ thư mục dự án, dùng Node chạy `build/content.js`, rồi PowerShell chạy `build/run.ps1` trong thư mục báo cáo. Cần PowerPoint desktop để xuất PDF/render; script chỉ đọc kết quả thí nghiệm đã lưu. Không chạy mô hình nghiên cứu.
