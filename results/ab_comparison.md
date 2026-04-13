# A/B Comparison: baseline_dense vs variant_hybrid_rerank
_Generated: 2026-04-13 16:32_

## Metric Summary

| Metric | Baseline | Variant | Delta | Winner |
|--------|----------|---------|-------|--------|
| Faithfulness | 4.80 | 4.80 | N/A | ≈ Tie |
| Relevance | 5.00 | 4.90 | -0.10 | ≈ Tie |
| Context Recall | 4.60 | 4.50 | -0.10 | ≈ Tie |
| Completeness | 4.40 | 4.40 | N/A | ≈ Tie |

## Per-Question Breakdown

| ID | Category | Query | Baseline (F/R/Rc/C) | Variant (F/R/Rc/C) | Better |
|----|----------|-------|--------------------|--------------------|--------|
| q01 | SLA | SLA xử lý ticket P1 là bao lâu? | 5/5/5/5 | 5/5/5/5 | Tie |
| q02 | Refund | Khách hàng có thể yêu cầu hoàn tiền trong bao nhiêu ngày? | 5/5/5/5 | 5/5/5/5 | Tie |
| q03 | Access Control | Ai phải phê duyệt để cấp quyền Level 3? | 5/5/5/4 | 4/5/5/4 | Baseline |
| q04 | Refund | Sản phẩm kỹ thuật số có được hoàn tiền không? | 5/5/5/5 | 5/5/5/5 | Tie |
| q05 | IT Helpdesk | Tài khoản bị khóa sau bao nhiêu lần đăng nhập sai? | 5/5/5/5 | 5/5/5/4 | Baseline |
| q06 | SLA | Escalation trong sự cố P1 diễn ra như thế nào? | 5/5/5/5 | 5/5/5/5 | Tie |
| q07 | Access Control | Approval Matrix để cấp quyền hệ thống là tài liệu nào? | 4/5/5/3 | 5/5/5/5 | Variant |
| q08 | HR Policy | Nhân viên được làm remote tối đa mấy ngày mỗi tuần? | 5/5/5/5 | 5/5/5/5 | Tie |
| q09 | Insufficient Context | ERR-403-AUTH là lỗi gì và cách xử lý? | 5/5/1/3 | 5/5/1/3 | Tie |
| q10 | Refund | Nếu cần hoàn tiền khẩn cấp cho khách hàng VIP, quy trình có  | 4/5/5/4 | 4/4/4/3 | Baseline |

## Analysis

- **Variant wins**: 1/10 questions
- **Baseline wins**: 3/10 questions
- **Ties**: 6/10 questions

### Questions Where Variant Excels

- **[q07]** Approval Matrix để cấp quyền hệ thống là tài liệu nào? (Δ=+3)

### Questions Where Baseline Excels

- **[q03]** Ai phải phê duyệt để cấp quyền Level 3? (Δ=-1)
- **[q05]** Tài khoản bị khóa sau bao nhiêu lần đăng nhập sai? (Δ=-1)
- **[q10]** Nếu cần hoàn tiền khẩn cấp cho khách hàng VIP, quy trình có khác không? (Δ=-3)

## Takeaways

TODO: Điền nhận xét của nhóm vào đây sau khi xem kết quả.

- Variant tốt hơn baseline ở **câu nào**? Vì sao?
- Biến nào (hybrid / rerank / transform) đóng góp nhiều nhất?
- Có câu nào variant lại kém hơn không? Nguyên nhân?