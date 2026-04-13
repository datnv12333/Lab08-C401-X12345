# Báo Cáo Cá Nhân — Lab Day 08: RAG Pipeline

**Họ và tên:** Nguyễn Văn Đạt  
**Vai trò trong nhóm:** Tech Lead / Retrieval Owner / Eval Owner / Documentation Owner  
**Ngày nộp:** 2026-04-13  
**Độ dài yêu cầu:** 500–800 từ

---

## 1. Tôi đã làm gì trong lab này? (100-150 từ)

Trong lab này mình tự triển khai end-to-end một hệ thống RAG chạy local: từ indexing, retrieval, generation đến evaluation và giao diện tương tác. Cụ thể, mình điều chỉnh script trả lời để có thể chạy batch test từ `data/test_questions.json`, sau đó mở rộng `eval.py` để hỗ trợ chạy với nhiều bộ câu hỏi (test và grading) bằng tham số `--questions`, sinh scorecard/A-B comparison, và xuất file kết quả theo đúng naming trong rubric. Ở phần vận hành hệ thống, mình bổ sung dependency thiếu (ví dụ `einops` cho một số reranker) để pipeline không crash. Ngoài ra, mình thêm backend FastAPI và UI web (Next.js) để có thể hỏi đáp trực tiếp thay vì chỉ chạy qua terminal.

---

## 2. Điều tôi hiểu rõ hơn sau lab này (100-150 từ)

Điểm mình hiểu rõ hơn là “độ đúng” của RAG không chỉ nằm ở LLM, mà phụ thuộc mạnh vào retrieval và cách đưa context vào prompt. Một answer “nghe hợp lý” vẫn bị coi là kém nếu thiếu grounding/citation hoặc lẫn chi tiết không nằm trong chunk retrieve. Mình cũng thấy rõ giá trị của metadata: `source/section/effective_date` giúp trace câu trả lời về đúng tài liệu và hỗ trợ reasoning kiểu freshness/version. Cuối cùng, evaluation loop (LLM-as-judge + heuristic source match) giúp biến tuning thành quá trình có số liệu: mình có thể biết variant cải thiện câu nào và làm giảm câu nào, thay vì chỉ “cảm giác” tốt hơn.

---

## 3. Điều tôi ngạc nhiên hoặc gặp khó khăn (100-150 từ)

Khó khăn lớn nhất là phần dependency/model và việc “variant tốt hơn” không phải lúc nào cũng đúng. Ví dụ, khi thử các cấu hình hybrid/rerank, chỉ cần 1 dependency thiếu (như `einops`) hoặc chọn model không tương thích là pipeline sẽ fallback hoặc cho kết quả chấm điểm thấp hơn do chọn sai chunk. Mình cũng ngạc nhiên vì đôi khi context_recall không giảm nhưng completeness/faithfulness vẫn giảm: retrieval có thể lấy đúng nguồn nhưng chunk được chọn vào prompt lại thiếu một nửa thông tin cần thiết hoặc kéo thêm thông tin phụ gây lệch trọng tâm. Điều này khiến mình phải quay lại nguyên tắc A/B: chỉ đổi 1 biến để biết “thủ phạm” thật sự.

---

## 4. Phân tích một câu hỏi trong scorecard (150-200 từ)

**Câu hỏi:** q07 — “Approval Matrix để cấp quyền hệ thống là tài liệu nào?”

**Phân tích:**

Ở baseline (dense), điểm completeness thấp (3/5) vì câu trả lời có xu hướng bám vào cách gọi cũ (“Approval Matrix for System Access”) nhưng chưa nêu rõ alias/tên mới như kỳ vọng (tức mapping sang “Access Control SOP”). Lỗi này chủ yếu nằm ở retrieval/generation kết hợp: dense retrieve có thể lấy đúng file nhưng snippet đưa vào prompt chưa chứa phần alias hoặc model không tổng hợp đủ từ context. Khi chạy variant dùng hybrid + rerank, completeness tăng lên (4/5), cho thấy việc mở rộng retrieval (kết hợp sparse/dense) giúp đưa đúng đoạn chứa thông tin alias vào top-k, từ đó generation có đủ evidence để trả lời đầy đủ hơn. Tuy nhiên, điểm faithfulness ở một số câu khác lại giảm nhẹ khi rerank chọn chunk có thêm chi tiết phụ (hoặc thiếu chi tiết chính), nên variant không thắng toàn cục. Đây là lý do nếu có thời gian mình sẽ tách hybrid-only và rerank-only để xác định phần nào thực sự cải thiện q07 mà không làm xấu các câu còn lại.

---

## 5. Nếu có thêm thời gian, tôi sẽ làm gì? (50-100 từ)

Mình sẽ chạy A/B đúng nghĩa trên `grading_questions.json` với 2 thử nghiệm tách biệt: (1) baseline dense vs dense+query expansion (để tăng recall alias), (2) dense vs hybrid-only (không rerank) để xem context_recall có tăng mà không làm giảm faithfulness. Đồng thời mình sẽ thêm script xuất `logs/grading_run.json` theo format rubric và tích hợp nút “Run grading” trên UI để chạy và lưu log tự động.

