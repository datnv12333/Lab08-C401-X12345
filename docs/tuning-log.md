# Tuning Log — RAG Pipeline (Day 08 Lab)

> Template: Ghi lại mỗi thay đổi và kết quả quan sát được.
> A/B Rule: Chỉ đổi MỘT biến mỗi lần.

---

## Baseline (Sprint 2)

**Ngày:** 2026-04-13  
**Config:**
```
retrieval_mode = "dense"
chunk_size = 400 tokens
overlap = 80 tokens
top_k_search = 10
top_k_select = 3
use_rerank = False
llm_model = gpt-4o-mini
```

**Scorecard Baseline:**
| Metric | Average Score |
|--------|--------------|
| Faithfulness | 4.80/5 |
| Answer Relevance | 5.00/5 |
| Context Recall | 4.60/5 |
| Completeness | 4.50/5 |

Nguồn số liệu: `results/scorecard_baseline.md`.

**Câu hỏi yếu nhất (điểm thấp):**
- `q09 (ERR-403-AUTH)` — context recall = 1/5 vì tài liệu không có thông tin về mã lỗi này, pipeline phải abstain (đây là câu kiểm tra khả năng không bịa).
- `q07 (Approval Matrix)` — completeness = 3/5 vì baseline trả lời còn thiếu phần alias “Approval Matrix → Access Control SOP”.
- `q10 (VIP refund)` — faithfulness = 4/5, completeness = 4/5 vì câu hỏi thiếu quy trình đặc biệt trong tài liệu; câu trả lời cần giữ đúng “không có thông tin”.

**Giả thuyết nguyên nhân (Error Tree):**
- [ ] Indexing: Chunking cắt giữa điều khoản
- [ ] Indexing: Metadata thiếu effective_date
- [x] Retrieval: Dense bỏ lỡ exact keyword / alias
- [ ] Retrieval: Top-k quá ít → thiếu evidence
- [ ] Generation: Prompt không đủ grounding
- [ ] Generation: Context quá dài → lost in the middle

---

## Variant 1 (Sprint 3)

**Ngày:** 2026-04-13  
**Biến thay đổi:** Retrieval strategy (Hybrid RRF) + Rerank (cross-encoder)  
**Lý do chọn biến này:**
Baseline có dấu hiệu yếu ở các câu cần “bắt keyword/alias” (đặc biệt `q07`), nên thử hybrid để tăng recall khi query có từ khóa đặc thù/alias; đồng thời thử rerank để giảm nhiễu khi retrieve top-k rộng.

Lưu ý A/B rule: variant này thực tế đổi 2 biến (hybrid + rerank). Đây là bản thử nghiệm nhanh để xem hướng đi có tiềm năng; nếu cần kết luận chặt theo A/B rule thì phải tách thành 2 lần chạy (Hybrid-only và Rerank-only).

**Config thay đổi:**
```
retrieval_mode = "hybrid"
top_k_search = 10
top_k_select = 3
use_rerank = True
query_transform = None
```

**Scorecard Variant 1:**
| Metric | Baseline | Variant 1 | Delta |
|--------|----------|-----------|-------|
| Faithfulness | 4.80/5 | 4.70/5 | -0.10 |
| Answer Relevance | 5.00/5 | 5.00/5 | +0.00 |
| Context Recall | 4.60/5 | 4.60/5 | +0.00 |
| Completeness | 4.50/5 | 4.40/5 | -0.10 |

Nguồn số liệu: `results/scorecard_variant.md` và `results/ab_comparison.md`.

**Nhận xét:**
- Cải thiện rõ nhất ở `q07 (Approval Matrix)` (baseline C=3/5 → variant C=4/5) do hybrid/rerank giúp chọn đúng chunk liên quan đến alias “Approval Matrix/Access Control SOP”.
- Kém hơn ở `q03 (Level 3 approval)` và `q05 (account lockout)` do faithfulness/completeness giảm nhẹ (có khả năng chọn chunk chứa thêm chi tiết phụ hoặc thiếu một phần thông tin mong đợi).

**Kết luận:**
Variant 1 không tốt hơn baseline trên trung bình (thua nhẹ ở faithfulness và completeness), nhưng có lợi ở câu alias (`q07`).

Nếu tiếp tục tuning theo A/B rule, nên tách thử nghiệm thành:
1) Hybrid-only (không rerank) để xem context_recall có tăng không.
2) Rerank-only (dense + rerank) để xem faithfulness/completeness có tăng không.

---

## Variant 2 (nếu có thời gian)

Không thực hiện Variant 2 trong phạm vi thời gian hiện tại.

Nếu có thêm thời gian, Variant 2 đề xuất (theo A/B rule) là **Dense + Query Expansion** (giữ nguyên dense, chỉ bật `query_transform="expansion"`) để cải thiện các câu alias (ví dụ `q07`) mà không làm giảm faithfulness/completeness do thay đổi retrieval/rerank.

---

## Tóm tắt học được

1) **Lỗi phổ biến nhất trong pipeline này là gì?**
   - Retriever không bắt được alias/keyword đặc thù → thiếu context → completeness giảm (ví dụ `q07`).
   - Câu không có trong tài liệu phải abstain rõ ràng, nếu không sẽ bị penalty (ví dụ `q09`).

2) **Biến nào có tác động lớn nhất tới chất lượng?**
   - Hybrid và/hoặc query expansion giúp tăng recall cho alias/keyword; rerank có thể giúp giảm nhiễu nhưng cũng có rủi ro chọn sai chunk nếu model/dep không ổn định.

3) **Nếu có thêm 1 giờ, nhóm sẽ thử gì tiếp theo?**
   - Chạy A/B đúng nghĩa: Hybrid-only vs Baseline và Dense+Expansion vs Baseline trên `grading_questions.json`, rồi chọn config tốt nhất để tạo `logs/grading_run.json`.

1. **Lỗi phổ biến nhất trong pipeline này là gì?**
   > Retriever bỏ lỡ alias/keyword hoặc câu hỏi không có trong docs nhưng không abstain đủ rõ.

2. **Biến nào có tác động lớn nhất tới chất lượng?**
   > Query expansion (alias) và hybrid retrieval tác động mạnh nhất tới context recall cho các câu alias.

3. **Nếu có thêm 1 giờ, nhóm sẽ thử gì tiếp theo?**
   > Chạy A/B theo đúng 1 biến trên `grading_questions.json` để chọn config tốt nhất, sau đó xuất `logs/grading_run.json`.
