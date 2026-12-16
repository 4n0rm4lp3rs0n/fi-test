# V4.3: diễn giải đúng phân tích cờ prefix P5

Ngày cập nhật: 2026-12-15

## Phạm vi và vai trò của P5

P5 là phân tích hậu kiểm: loại 16 seed có cờ ở arm raw_d1 khỏi cả raw_d1 và canonical_mut, còn 164 cặp. Cờ `best_gen20_differs_from_event_log` được tạo trong nhánh D1 chạy dài hơn khi best-so-far ở generation 20 khác best-so-far tính từ 68 event đầu. V4.3 dùng đúng prefix 68 call để chọn finalist và tính outcome; cờ đến từ trạng thái nhánh dài hơn và chỉ có ở arm raw.

Vì vậy P5 điều kiện hóa trên một biến phụ thuộc vào quỹ đạo raw sau prefix. Đây không phải sensitivity trung tính, không kiểm định tác động nhân quả của cờ, và không nên dùng để nói rằng canonical_mut có hại hoặc rằng 16 seed có cờ là lỗi của hệ thống. Phân tích chính 180 cặp không lọc theo cờ và không bị thay đổi bởi P5.

## Kết quả

| Endpoint | canonical_mut − raw_d1 | 95% CI | Holm p |
|---|---:|---:|---:|
| Kiến trúc mới / proposal | −0,028283 | [−0,034926; −0,021923] | 9,97×10⁻¹² |
| True validation đã chọn | −0,000476 | [−0,000892; −0,000049] | 0,0459 |

Trên 180 cặp đăng ký trước, contrast true validation là −0,000339 [−0,000745; +0,000062], Holm p=0,1549. Trên 164 cặp không cờ, contrast là −0,000476. Chênh lệch giữa hai estimate là do 16 seed được gắn cờ; không được diễn giải p=0,0459 như bằng chứng canonical_mut có hại vì tập con được chọn theo một sự kiện hậu prefix ở arm raw.

## Kiểm tra 180 cell

Đã kiểm tra đủ 180 raw_d1 cell và 180 canonical_mut cell. Có đúng 16 raw_d1 cell mang cờ. True validation trung bình của raw_d1 là 0,942122 ở 16 seed có cờ và 0,943163 ở 164 seed không cờ; canonical_mut lần lượt là 0,943186 và 0,942688. Contrast ghép cặp trong 16 seed là +0,001064 canonical_mut−raw_d1 (10 thắng, 2 hòa, 4 thua). Đây là mô tả của nhóm được điều kiện hóa, không phải hiệu ứng của cờ.

Mã runner định nghĩa trực tiếp cờ bằng cách so best ở generation 20 với best trong 68 event đầu. Tuy nhiên, cell V4.3 và raw event log đã lưu không giữ lịch sử/evaluation sau call 68 theo từng seed; vì thế không thể tái dựng độc lập từng sự kiện cải thiện sau prefix chỉ từ các file đã lưu. Không chạy lại benchmark để tạo dữ liệu mới.

Máy đọc và script: `prefix_flag_audit_all180.json`, `prefix_flag_sensitivity.json`, `v4/src/v4_3/prefix_flag_sensitivity.py`.

Kết luận confirmatory V4.3 vẫn dựa trên đủ 180 seed. P5 chỉ là mô tả hậu kiểm có chọn mẫu.
