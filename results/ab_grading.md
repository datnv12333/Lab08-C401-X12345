# A/B Comparison: baseline_dense vs variant_hybrid_rerank
_Generated: 2026-04-13 17:18_

## Metric Summary

| Metric | Baseline | Variant | Delta | Winner |
|--------|----------|---------|-------|--------|
| Faithfulness | 5.00 | 5.00 | N/A | ≈ Tie |
| Relevance | 5.00 | 5.00 | N/A | ≈ Tie |
| Context Recall | 4.67 | 5.00 | +0.33 | ✓ Variant |
| Completeness | 4.00 | 4.00 | N/A | ≈ Tie |

## Per-Question Breakdown

| ID | Category | Query | Baseline (F/R/Rc/C) | Variant (F/R/Rc/C) | Better |
|----|----------|-------|--------------------|--------------------|--------|
| gq01 | SLA | SLA xử lý ticket P1 đã thay đổi như thế nào so với phiên bản | 5/5/5/4 | 5/5/5/4 | Tie |
| gq02 | Cross-Document | Khi làm việc remote, tôi phải dùng VPN và được kết nối trên  | 5/5/4/4 | 5/5/5/4 | Variant |
| gq03 | Refund | Đơn hàng mua trong chương trình Flash Sale và đã kích hoạt s | 5/5/5/4 | 5/5/5/4 | Tie |

## Analysis

- **Variant wins**: 1/3 questions
- **Baseline wins**: 0/3 questions
- **Ties**: 2/3 questions

### Questions Where Variant Excels

- **[gq02]** Khi làm việc remote, tôi phải dùng VPN và được kết nối trên tối đa bao nhiêu thi (Δ=+1)

### Questions Where Baseline Excels


## Takeaways

TODO: Điền nhận xét của nhóm vào đây sau khi xem kết quả.

- Variant tốt hơn baseline ở **câu nào**? Vì sao?
- Biến nào (hybrid / rerank / transform) đóng góp nhiều nhất?
- Có câu nào variant lại kém hơn không? Nguyên nhân?