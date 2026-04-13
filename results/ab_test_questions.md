# A/B Comparison: baseline_dense vs variant_hybrid_rerank
_Generated: 2026-04-13 20:59_

## Metric Summary

| Metric | Baseline | Variant | Delta | Winner |
|--------|----------|---------|-------|--------|
| Faithfulness | 4.86 | 1.57 | -3.29 | ✓ Baseline |
| Relevance | 5.00 | 1.57 | -3.43 | ✓ Baseline |
| Context Recall | 5.00 | 1.57 | -3.43 | ✓ Baseline |
| Completeness | 4.71 | 1.57 | -3.14 | ✓ Baseline |

## Per-Question Breakdown

| ID | Category | Query | Baseline (F/R/Rc/C) | Variant (F/R/Rc/C) | Better |
|----|----------|-------|--------------------|--------------------|--------|
| q01 | SLA | SLA xử lý ticket P1 là bao lâu? | 5/5/5/5 | 5/5/5/5 | Tie |
| q02 | Refund | Khách hàng có thể yêu cầu hoàn tiền trong bao nhiêu ngày? | 5/5/5/5 | 1/1/1/1 | Baseline |
| q03 | Access Control | Ai phải phê duyệt để cấp quyền Level 3? | 5/5/5/5 | 1/1/1/1 | Baseline |
| q04 | Refund | Sản phẩm kỹ thuật số có được hoàn tiền không? | 5/5/5/5 | 1/1/1/1 | Baseline |
| q05 | IT Helpdesk | Tài khoản bị khóa sau bao nhiêu lần đăng nhập sai? | 5/5/5/5 | 1/1/1/1 | Baseline |
| q06 | SLA | Escalation trong sự cố P1 diễn ra như thế nào? | 5/5/5/5 | 1/1/1/1 | Baseline |
| q07 | Access Control | Approval Matrix để cấp quyền hệ thống là tài liệu nào? | 4/5/5/3 | 1/1/1/1 | Baseline |

## Analysis

- **Variant wins**: 0/7 questions
- **Baseline wins**: 6/7 questions
- **Ties**: 1/7 questions

### Questions Where Variant Excels


### Questions Where Baseline Excels

- **[q02]** Khách hàng có thể yêu cầu hoàn tiền trong bao nhiêu ngày? (Δ=-16)
- **[q03]** Ai phải phê duyệt để cấp quyền Level 3? (Δ=-16)
- **[q04]** Sản phẩm kỹ thuật số có được hoàn tiền không? (Δ=-16)
- **[q05]** Tài khoản bị khóa sau bao nhiêu lần đăng nhập sai? (Δ=-16)
- **[q06]** Escalation trong sự cố P1 diễn ra như thế nào? (Δ=-16)
- **[q07]** Approval Matrix để cấp quyền hệ thống là tài liệu nào? (Δ=-13)

## Takeaways

TODO: Điền nhận xét của nhóm vào đây sau khi xem kết quả.

- Variant tốt hơn baseline ở **câu nào**? Vì sao?
- Biến nào (hybrid / rerank / transform) đóng góp nhiều nhất?
- Có câu nào variant lại kém hơn không? Nguyên nhân?