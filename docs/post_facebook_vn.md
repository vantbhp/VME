# Bài chia sẻ Facebook cá nhân — VME-1.0

Mấy hôm nay cày suốt, cuối cùng cũng chốt xong và mở mã nguồn toàn bộ quả dự án nghiên cứu cá nhân đầu tay: **VME-1.0 (Vietnamese Multimodal Education 1.0)** 🎉

Ý tưởng lần này cũng đơn giản thôi: mình lấy con **`google/gemma-4-12B`** bản gốc (Base), không độ thêm tham số kiểu MoE cho nặng máy, mà chế lại thành kiến trúc **Looped Multimodal Transformer (12-24-12)** chuyên cho giáo dục STEM tiếng Việt. Hiểu nôm na là 24 tầng lõi ở giữa được cho **chạy lặp lại 2 lượt** qua một cổng dư (`Zero-Init Residual Gate`):
- Câu hỏi dễ thì đi thẳng 1 lượt (**48 tầng**) cho nhanh.
- Gặp bài suy luận STEM khoai thì tự động quay lại suy nghĩ thêm lượt 2 (**72 tầng hiệu dụng**) mà **không tăng thêm 1 tham số nào**.

Điều mình thích nhất là toàn bộ cả 4 giai đoạn train + chạy kiểm chứng nén mô hình về **16GB VRAM** tốn đúng **8 giờ 17 phút** trên 1 con **AWS EC2 Spot (`1× RTX PRO 6000 Blackwell 96GB`)**, chốt sổ hóa đơn hết đúng **$18.13** (~460k VNĐ) 😅

Chia sẻ nhanh vài con số đo thật 100% trên GPU (toàn bộ log JSON mình để công khai hết trong repo cho anh em soi thoải mái):
- **Khởi tạo chuẩn chỉnh (Stage 0):** Chạy 2 lượt ở bước 0 khớp tuyệt đối với `gemma-4-12B` gốc (`abs_loss_diff = 0.0`, `max_logit_abs_diff = 0.0`).
- **Nhìn ảnh giải bài (`anvo25/vmmu`):** Nhảy từ **21.0% → 35.0%** sau SFT, giữ **32.0%** ở bản Final.
- **Tri thức tiếng Việt (`tridm/VMLU`):** **62.5% → 65.0%** (SFT) / **64.5%** (Final).
- **Suy luận STEM (Stage 3 Core-GRPO):** Tập held-out STEM vọt từ **20.0% → 53.3%** chỉ sau 45 bước GRPO.
- **Chủ quyền & hành chính VN (`vn-sovereignty-eval`):** Từ **60.0% → 100% (10/10)**, cập nhật đủ 34 tỉnh/thành mới 2025, biết nói "không biết" khi thiếu tài liệu RAG, và **0 lỗi rò rỉ chữ Hán** xuyên suốt mọi phiên bản.
- **Tự chọn độ sâu suy nghĩ (Stage 4):** Đóng băng 100% trọng số gốc, cổng định tuyến tự đẩy **27.5%** câu khó sang lượt 2 và giữ nguyên **100%** chất lượng lượt 2.

Phần thú vị nhất đợt này là bài toán **nén mô hình chạy lặp về card 16GB VRAM** cho anh em chạy local:
- Mấy mô hình Looped Transformer mà nén 4-bit đồng đều (`All-4bit-NF4`) thì rất dễ "toang" vì sai số nhỏ ở vòng 1 sẽ bị nhân lên ở vòng 2 — đo thật tụt **-4.0% VMLU** (`61.0%`) và rớt **-30% Chủ quyền** (`70.0%`).
- Đổi chiến thuật: giữ 24 tầng Lõi + 4 tầng Đuôi ở **8-bit**, còn lại nén **4-bit (`Mixed-16GB`)** → ăn gọn chỉ **10.11–10.23 GB VRAM** (thay vì `22.28 GB` BF16), giữ nguyên **64.5% VMLU** (PTQ) và **90.0% Chủ quyền** (Mini-QAT).
- Ghép thêm **TurboQuant-3bit** (nghiên cứu của Google Research) cho KV Cache 2 lượt tách biệt: nén bộ nhớ KV gọn đi **5.175×** (`164.39 MB → 31.76 MB`).

Toàn bộ code, weights (BF16, Mixed-16GB-QAT, 4-bit NF4), bộ dữ liệu **5,288 mẫu Socratic** (0% PDF sách giáo khoa bản quyền, 0% dữ liệu cá nhân) và bài báo kỹ thuật mình đều mở công khai hết ở đây:
- 🌐 Cổng nghiên cứu & biểu đồ tương tác: https://vantbhp.github.io
- 💻 Mã nguồn GitHub (Apache-2.0): https://github.com/vantbhp/VME-1.0
- 🤗 Hugging Face (Weights + Datasets): https://huggingface.co/collections/vantbhp/vme-10-6b15b750bc9b1f1290e1ac14
- 📄 Technical Report PDF (Zenodo DOI): https://doi.org/10.5281/zenodo.24903721
- 🆔 ORCID: https://orcid.org/0009-0005-3514-106X

Nói thật là bản v1.0 này vẫn còn vài chỗ chưa đã (để dành sang `VME-1.1` như kéo dài GRPO để lượt 2 bỏ xa lượt 1 hơn nữa trên bài tự luận dài, với viết Triton kernel cho TurboQuant chạy nhanh hơn), nhưng làm độc lập gọn nhẹ mà ra được bộ số sạch sẽ, trung thực thế này là thấy rất vui rồi.

Anh em nào quan tâm AI mở, LLM tiếng Việt hay thích vọc tối ưu VRAM 16GB ghé nghịch thử rồi góp ý giúp mình với nhé! 🙌
