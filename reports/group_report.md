# Group Report — Lab Day 08: RAG Pipeline

**Nhóm:** 1 người (Nguyễn Văn Đạt)  
**Ngày nộp:** 2026-04-13

---

## 1) Mục tiêu và phạm vi

Mục tiêu của lab là xây dựng một pipeline RAG chạy local để trả lời câu hỏi nội bộ dựa trên 5 tài liệu được cung cấp. Hệ thống cần:

- Index được tài liệu thành chunks có metadata chuẩn.
- Trả lời có trích dẫn snippet và có cơ chế abstain khi thiếu bằng chứng.
- Có ít nhất 1 biến thể (variant) để so sánh với baseline.
- Có vòng lặp evaluation tạo scorecard + A/B comparison.

---

## 2) Kiến trúc hệ thống (tóm tắt)

Pipeline triển khai theo luồng:

1. `index.py`: đọc `data/docs/*.txt` → preprocess → chunk theo section và theo size → embedding → lưu vào ChromaDB.
2. `rag_answer.py`: nhận query → retrieve (dense/sparse/hybrid) → (tùy chọn) rerank → build context block → grounded prompt → gọi LLM → trả về answer + sources.
3. `eval.py`: chạy batch câu hỏi → gọi `rag_answer()` → chấm điểm bằng LLM-as-judge (4 metric) + heuristic source match → xuất scorecard và A/B comparison.
4. (Bổ sung) FastAPI + UI web để tương tác trực tiếp qua trình duyệt.

Tài liệu kiến trúc chi tiết: `docs/architecture.md`.

---

## 3) Cấu hình baseline và variant

### Baseline

- Retrieval: dense
- `top_k_search=10`, `top_k_select=3`
- Rerank: off
- Prompt: grounded + citation + abstain

Kết quả scorecard baseline (test set): `results/scorecard_baseline.md`.

### Variant

- Variant hiện tại để so sánh: hybrid + rerank (cross-encoder)
- Mục tiêu: tăng recall và cải thiện các câu alias/keyword (ví dụ câu hỏi về “Approval Matrix”)

Kết quả scorecard variant và A/B: `results/scorecard_variant.md`, `results/ab_comparison.md`.

---

## 4) Kết quả evaluation (Sprint 4)

Chạy `python3 eval.py` với `data/test_questions.json` và xuất ra:

- `results/scorecard_baseline.md`
- `results/scorecard_variant.md`
- `results/ab_comparison.md`
- `results/ab_comparison.csv`

Nhận xét tổng quan:

- Variant có cải thiện ở các câu liên quan alias (đặc biệt `q07`) nhưng có thể làm giảm nhẹ faithfulness/completeness ở một số câu do chọn chunk khác.
- Do variant thay đổi nhiều hơn một biến, hướng tiếp theo là tách A/B theo đúng rule (hybrid-only và rerank-only) để xác định đóng góp của từng thành phần.

---

## 5) Rủi ro và bài học

- Dependency của reranker có thể gây crash hoặc fallback (ví dụ thiếu `einops`) → cần “pin” requirements và kiểm tra môi trường trước khi chạy grading.
- Điểm số có thể dao động do LLM-as-judge, nên ưu tiên so sánh xu hướng và xem breakdown theo từng câu.
- Câu không có trong docs phải abstain rõ ràng, tránh hallucination vì penalty nặng.

---

## 6) Hướng dẫn chạy lại (ngắn)

```bash
cd day08/lab
python3 -m pip install -r requirements.txt

# Baseline + Variant + A/B cho test_questions
python3 eval.py

# Chạy grading questions (để sinh scorecard riêng)
python3 eval.py --questions data/grading_questions.json --out-prefix grading
```

