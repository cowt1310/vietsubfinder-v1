# Thiết kế Tính năng: Lọc Rác & Chuẩn Hóa Phụ Đề (Offline + AI)

**Ngày:** 2026-12-17  
**Dự án:** VideoSubFinder Modern (`vsf_core` + `vsf_ui`)  
**Phạm vi:** Tính năng hậu xử lý (post-processing) chạy sau khi tách hardsub (hoặc sau khi nhập `.srt`) để làm sạch rác OCR, gộp dòng trùng bị tách đoạn và tùy chọn dùng AI sửa lỗi dấu/dính chữ tiếng Việt theo ngữ cảnh.

---

## 1. Mục tiêu & Bài toán thực tế

Dựa trên file `.srt` xuất thực tế từ video 1080p tiếng Việt (`68 dòng`), sau khi quét xong thường còn 3 nhóm nhiễu chính:
1. **Dòng rác hoàn toàn / loạn ký tự:** `_/-_`, `Tẫt cảtkọpIệ`, `VêO GỐN COG SHU đẾ`, `TrẦn Ghồ Đần yVữa Khhền Đứe`.
2. **Câu thoại bị tách thành 2–4 dòng liên tiếp (1 bản lỗi, 1 bản đúng hoặc lặp lại cách nhau 500–950ms):** ví dụ `#7–8`, `#20–21`, `#25–26`, `#37–38`, `#41–42`, `#43–46`, `#54–55`, `#60–61`.
3. **Lỗi dính từ, ký tự thừa, sai dấu câu theo ngữ cảnh & Watermark:** `Thấysao?`, `cô ấycòn`, `Phía-Hàny-có thay đổituyển thủ`, `Tôi cho ôngmộtcở hội rattầy`, `Khống hổ... Chầm Vương`, `[Vietsub bởi HHPANDA.ME]`.

### Mục tiêu (Goals)
- **Tầng 1 – Lọc Offline tức thì (< 0.5s, 0 phụ thuộc mạng):** Loại bỏ rác loạn ký tự, gộp các dòng trùng/lệch dấu giữ lại bản sạch nhất, xóa dòng watermark theo danh sách từ khóa, dọn ký tự nhiễu.
- **Tầng 2 – AI Chuẩn hóa câu thoại (Tùy chọn):** Gửi danh sách câu theo lô (batch) qua **Gemini API** hoặc **Ollama Local / OpenAI-compatible** (dùng thuần `requests`, không cài thêm SDK nặng) để sửa dính từ, sai dấu tiếng Việt và xóa dòng rác còn sót mà **giữ nguyên 100% mốc thời gian**.
- **An toàn thao tác:** Cho xem trước số dòng sẽ bị xóa/gộp/sửa (Trước ➔ Sau) và có nút **↩ Hoàn tác (Undo)** ngay trên bảng chính để khôi phục 1 chạm nếu cần.

### Không nằm trong phạm vi (Non-Goals)
- Không dịch sang ngôn ngữ khác (chỉ sửa chính tả/dọn rác đúng ngôn ngữ của phụ đề).
- Không thay đổi mốc thời gian của các dòng độc lập (chỉ mở rộng `[start_ms, end_ms]` khi gộp 2 dòng trùng).
- Không lưu API Key bên trong thư mục git của dự án.

---

## 2. Phương án đã cân nhắc & Lý do chọn

| Phương án | Ưu điểm | Hạn chế | Quyết định |
| :--- | :--- | :--- | :--- |
| **Hướng 1: Thuần Offline (Rule + âm tiết Việt)** | Chạy <0.5s, không cần mạng/API Key, xử lý tốt rác nặng và dòng trùng. | Không sửa được lỗi dính chữ/sai chính tả theo ngữ cảnh (`tổ tổng` ➔ `tổ tông`, `ôngmộtcở hội rattầy`). | Chỉ làm Tầng 1 |
| **Hướng 2: Kết hợp Offline + Tùy chọn AI (Gemini / Ollama)** | Dọn sạch 90% rác tức thì bằng Tầng 1 trước (giảm token AI & tăng tốc), sau đó AI Tầng 2 sửa nốt lỗi dính từ/sai dấu đạt chuẩn ~99%. | Tầng 2 cần mạng (Gemini) hoặc cài Ollama local. | **✅ Đã chọn** |

---

## 3. Kiến trúc chi tiết

### 3.1. Bộ lọc Offline (`vsf_core/cleaner.py`)
Chạy tuần tự 4 bước có thể bật/tắt độc lập qua `CleanOptions`:
1. **Xóa Watermark / Blacklist:** Xóa dòng (hoặc từng hàng trong câu 2 dòng) khớp danh sách từ khóa không phân biệt hoa thường (mặc định gợi ý: `hhpanda.me`, `vietsub bởi`, `vietsub duy nhất`, `subteam` — người dùng tùy chỉnh được).
2. **Chấm điểm độ sạch âm tiết tiếng Việt (`vietnamese_cleanliness_score`):**
   - Kiểm tra tỷ lệ ký tự chữ/số hợp lệ vs ký tự rác (`_`, `/`, `&`, `$`, `=`, `^`...).
   - Kiểm tra lỗi **chữ hoa kẹp giữa chữ thường** (`TrẦn`, `yVữa`, `VậM`, `tọpIệ` — đặc trưng kinh điển của OCR lỗi).
   - Kiểm tra **cấu trúc âm tiết tiếng Việt** (phụ âm đầu + vần/nguyên âm hợp lệ, phát hiện cụm phụ âm bất khả thi như `tk`, `khh`, `st`, `đứe`, `ấg`...).
   - Xóa các dòng rác có `cleanliness_score` dưới ngưỡng (mặc định `0.38`) hoặc không chứa chữ cái nào (`_/-_`).
3. **Dọn ký tự nhiễu bề mặt:** Bỏ dấu `"`, `'`, `/`, `_`, `:` thừa kẹt ở đầu/cuối câu hoặc dính giữa chữ (`Phía-Hàny-có` ➔ `Phía Hàn y có`), gom khoảng trắng thừa.
4. **Gộp dòng trùng nâng cao (Accent-Insensitive Fuzzy Merge):**
   - So sánh 2 dòng liên tiếp cách nhau `<= max_merge_gap_ms` (mặc định `1000ms` thay vì `450ms` lúc quét streaming).
   - So khớp trên chuỗi **đã bỏ dấu tiếng Việt & bỏ khoảng trắng** (`unicodedata.normalize('NFD', ...)`): giúp nhận diện cả cặp `#60–61` (`Ông ta không đằm trềm nữa đầu` vs `Ông tà không dám lên nữa đâu`) hay chuỗi 4 dòng `#43–46` (`Hôm gưất...` / `Hóm quatểi...`)!
   - Khi gộp: giữ `start_ms` của dòng đầu, `end_ms` của dòng cuối, và **tự động chọn văn bản có `vietnamese_cleanliness_score` cao hơn**.

### 3.2. Bộ chuẩn hóa AI (`vsf_core/ai_cleaner.py`)
- **Nhà cung cấp hỗ trợ (thuần `requests`, không cài thêm thư viện):**
  1. **Google Gemini API** (mặc định `gemini-2.5-flash` — nhanh, miễn phí mức cơ bản trên AI Studio, hỗ trợ `responseMimeType: "application/json"`).
  2. **Ollama Local / OpenAI-Compatible API** (mặc định `http://localhost:11434/v1/chat/completions` — chạy 100% local trên RTX 3050 Ti nếu người dùng cài Ollama, hoặc nối DeepSeek/OpenRouter/Groq).
- **Cơ chế giữ nguyên mốc thời gian tuyệt đối:**
  - Chia danh sách phụ đề thành từng lô **35 dòng / request** (chạy nền trên `QThread`, có thanh tiến trình & nút Hủy).
  - Gửi mảng JSON `[{"id": 1, "text": "..."}, ...]`.
  - Prompt hệ thống yêu cầu AI trả về đúng JSON mảng `[{"id": 1, "text": "...", "drop": false}]`:
    - Chỉ sửa lỗi OCR (sai dấu thanh, dính chữ, chữ sai ký tự) đúng theo ngữ cảnh đối thoại.
    - Đặt `"drop": true` nếu dòng đó vẫn là rác vô nghĩa không thể cứu.
    - Tuyệt đối không tự bịa lời thoại mới và không thay đổi `id`.
  - Code Python ánh xạ kết quả theo `id` gốc: mốc thời gian `start_ms`/`end_ms` được bảo toàn 100%; nếu 1 lô bị lỗi mạng/JSON, giữ nguyên văn bản gốc của lô đó và báo rõ trong nhật ký thay vì làm mất dữ liệu.
- **Lưu cấu hình an toàn:** Lưu `provider`, `model`, `base_url`, `api_key` (tùy chọn lưu) và danh sách từ khóa watermark tại **`%APPDATA%\VideoSubFinderModern\settings.json`** (nằm ngoài repo Git để không bao giờ lộ API Key khi `git push`).

### 3.3. Giao diện người dùng (`vsf_ui/cleaner_dialog.py` & `vsf_ui/main_window.py`)
- Trên thanh công cụ bảng phụ đề (bên phải `MainWindow`), thêm 2 nút gọn gàng:
  - **`✨ Lọc rác & AI`** (mở hộp thoại `SubtitleCleanerDialog`).
  - **`↩ Hoàn tác`** (khôi phục ngay danh sách phụ đề trước lần lọc gần nhất).
- Trong **`SubtitleCleanerDialog`** (Dark Mode đồng bộ với `theme.py`):
  - **Phần 1 – Tùy chọn Lọc Offline:** Các checkbox (Xóa rác loạn ký tự, Gộp câu trùng thông minh, Xóa Watermark + ô nhập từ khóa) + nút **`🔍 Chạy lọc Offline & Xem trước`** (chạy ngay <0.5s).
  - **Phần 2 – Tùy chọn AI Sửa chính tả:** Chọn nhà cung cấp (*Gemini API* / *Ollama Local / OpenAI-Compatible*), nhập API Key (ẩn dạng mật khẩu `••••`), chọn tên model + nút **`🤖 Chạy AI Chuẩn hóa`** (chạy nền có thanh tiến trình).
  - **Bảng Xem trước thay đổi (Diff Preview):** Hiển thị các dòng bị tác động với trạng thái màu rõ ràng (`🗑 Xóa`, `🔗 Gộp`, `✨ Sửa`: *Bản gốc ➔ Bản sau lọc*) kèm thống kê tổng quan (`Giữ: X | Sửa: Y | Gộp: Z | Xóa: W`).
  - Nút **`✅ Áp dụng vào bảng chính`** / **`Hủy`**.

---

## 4. Kế hoạch kiểm thử
- Unit test `vsf_core/cleaner.py` trên chính các mẫu lỗi lấy từ file `.srt` thật (`_/-_`, `Tẫt cảtkọpIệ`, `VêO GỐN COG SHU đẾ`, `TrẦn Ghồ Đần yVữa Khhền Đứe`, cặp gộp `#7–8`, `#20–21`, `#37–38`, `#43–46`, `#60–61`, watermark `HHPANDA.ME`).
- Unit test `vsf_core/ai_cleaner.py` bằng mock HTTP response cho cả **Gemini API** và **Ollama/OpenAI-compatible** (kiểm tra mapping đúng `id`, bảo toàn `start_ms/end_ms`, xử lý `"drop": true` và fallback an toàn khi JSON lỗi).
- Smoke test `SubtitleCleanerDialog` chế độ headless PySide6 (`offscreen`).

