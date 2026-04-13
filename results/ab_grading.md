# A/B Comparison: baseline_dense vs variant_hybrid_rerank
_Generated: 2026-04-13 17:34_

## Metric Summary

| Metric | Baseline | Variant | Delta | Winner |
|--------|----------|---------|-------|--------|
| Faithfulness | 4.70 | 4.80 | +0.10 | ≈ Tie |
| Relevance | 4.80 | 4.90 | +0.10 | ✓ Variant |
| Context Recall | 4.80 | 4.50 | -0.30 | ✓ Baseline |
| Completeness | 4.20 | 3.80 | -0.40 | ✓ Baseline |

## Per-Question Breakdown

| ID | Category | Query | Baseline (F/R/Rc/C) | Variant (F/R/Rc/C) | Better |
|----|----------|-------|--------------------|--------------------|--------|
| gq01 | SLA | SLA xử lý ticket P1 đã thay đổi như thế nào so với phiên bản | 5/5/5/4 | 5/5/5/4 | Tie |
| gq02 | Cross-Document | Khi làm việc remote, tôi phải dùng VPN và được kết nối trên  | 5/5/4/4 | 5/5/5/4 | Variant |
| gq03 | Refund | Đơn hàng mua trong chương trình Flash Sale và đã kích hoạt s | 5/5/5/5 | 5/5/5/4 | Baseline |
| gq04 | Refund | Nếu chọn nhận store credit thay vì hoàn tiền, tôi được bao n | 5/5/5/4 | 5/5/5/4 | Tie |
| gq05 | Access Control | Contractor từ bên ngoài công ty có thể được cấp quyền Admin  | 2/3/4/2 | 3/4/4/2 | Variant |
| gq06 | Cross-Document | Lúc 2 giờ sáng xảy ra sự cố P1, on-call engineer cần cấp quy | 5/5/5/4 | 5/5/5/4 | Tie |
| gq07 | Insufficient Context | Công ty sẽ phạt bao nhiêu nếu team IT vi phạm cam kết SLA P1 | 5/5/5/5 | 5/5/1/2 | Baseline |
| gq08 | HR Policy | Nhân viên phải báo trước bao nhiêu ngày để xin nghỉ phép năm | 5/5/5/5 | 5/5/5/5 | Tie |
| gq09 | IT Helpdesk | Mật khẩu tài khoản công ty cần đổi định kỳ không? Nếu có, hệ | 5/5/5/4 | 5/5/5/4 | Tie |
| gq10 | Refund | Chính sách hoàn tiền hiện tại áp dụng cho đơn hàng đặt trước | 5/5/5/5 | 5/5/5/5 | Tie |

## Analysis

- **Variant wins**: 2/10 questions
- **Baseline wins**: 2/10 questions
- **Ties**: 6/10 questions

### Questions Where Variant Excels

- **[gq02]** Khi làm việc remote, tôi phải dùng VPN và được kết nối trên tối đa bao nhiêu thi (Δ=+1)
- **[gq05]** Contractor từ bên ngoài công ty có thể được cấp quyền Admin Access không? Nếu có (Δ=+2)

### Questions Where Baseline Excels

- **[gq03]** Đơn hàng mua trong chương trình Flash Sale và đã kích hoạt sản phẩm có được hoàn (Δ=-1)
- **[gq07]** Công ty sẽ phạt bao nhiêu nếu team IT vi phạm cam kết SLA P1? (Δ=-7)

## Takeaways

TODO: Điền nhận xét của nhóm vào đây sau khi xem kết quả.

- Variant tốt hơn baseline ở **câu nào**? Vì sao?
- Biến nào (hybrid / rerank / transform) đóng góp nhiều nhất?
- Có câu nào variant lại kém hơn không? Nguyên nhân?