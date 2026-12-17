# 🎬 VideoSubFinder Modern (Python + GPU DirectML)

Ứng dụng tách phụ đề cứng (**Hardsub**) từ video xuất thẳng ra file **`.SRT`** với giao diện **Dark Mode hiện đại (PySide6 / Qt6)**, thuật toán lọc khung hình nhanh trên RAM và AI nhận diện chữ **RapidOCR (PP-OCRv6 / v5)** tăng tốc phần cứng đa nền tảng qua **ONNX Runtime DirectML**.

---

## ✨ Điểm nổi bật

- **Hỗ trợ Tiếng Việt đầy đủ dấu 100% + Đa ngôn ngữ:** Tích hợp mô hình AI chuyên biệt cho tiếng Việt (**AsterNet Vietnamese OCR** chuẩn dấu `ă, â, đ, ê, ô, ơ, ư, ổ, ệ, ắ...`) kết hợp cùng **RapidOCR (PP-OCRv6 / v5)** cho tiếng Trung, Anh, Nhật, Hàn.
- **Một mạch từ Video ➔ File `.SRT`:** Không cần xuất hàng ngàn file ảnh trung gian ra ổ cứng SSD rồi đem qua phần mềm khác OCR như bản cổ điển.
- **Tăng tốc GPU tương thích mọi máy Windows (`DirectML`):** Tự động tận dụng card rời **NVIDIA (RTX/GTX)**, **AMD Radeon** lẫn card tích hợp **Intel Iris/UHD** qua DirectX 12 mà **không cần cài Visual Studio hay CUDA Toolkit**. Tự chuyển về CPU an toàn nếu máy không hỗ trợ GPU.
- **Lọc khung hình siêu tốc (>1.000 FPS trên RAM):** Kế thừa ý tưởng lọc mật độ cạnh chữ Sobel (`VEdges`) và độ ổn định khung hình theo thời gian của VideoSubFinder gốc, tự bỏ qua ~95% khung hình trống/lặp.
- **Tùy chọn lọc nền K-Means (`cv2.kmeans`):** Hỗ trợ bóc nền video phức tạp trước khi đọc chữ khi cần thiết.
- **✨ Lọc Rác & Chuẩn Hóa Phụ Đề 2 tầng (Offline + AI):**
  - **Tầng 1 (Offline tức thì):** Tự động lọc dòng rác loạn ký tự bằng âm vị học tiếng Việt, cắt dòng watermark (`hhpanda.me`, `vietsub bởi`...), dọn ký tự nhiễu bề mặt và gộp câu trùng bị tách đoạn (chọn bản sạch hơn).
  - **Tầng 2 (Hybrid AI Vision & AI Văn bản — Google Gemini hoặc Ollama Local):**
    - **👁 Hybrid AI Vision (Khuyên dùng):** Lưu ngầm ảnh màu gốc siêu nhẹ trong RAM (~12 KB/câu, không xả file ra ổ cứng), tự phát hiện các câu OCR bị mờ/dính chữ/loạn ký tự rồi ghép 16 câu thành **1 tấm ảnh ghép đánh số (`#1..#16`)** gửi AI Vision nhìn thẳng ảnh màu gốc đọc chuẩn ~99% — vừa cứu được các câu nát chữ mà vẫn tiết kiệm 60–80% lượt gọi API!
    - Hỗ trợ thêm chế độ **AI Vision Toàn bộ** và **Chỉ AI Văn bản**, dán **nhiều API Key** (tự xoay vòng khi gặp `429`, tự thử lại khi `503` quá tải, tự chuyển model dự phòng), bảng **Xem trước Diff (Trước / Sau)** và nút **`↩ Hoàn tác`**.
  - **Bảo mật API Key:** Toàn bộ API Key và cấu hình lọc được lưu riêng tại `%APPDATA%\VideoSubFinderModern\settings.json`, tuyệt đối không lưu vào thư mục code / Git.
- **🔍 Đối Chiếu Ảnh Gốc & Kiểm Tra Phụ Đề (Visual QC):**
  - **Khung đối chiếu trực tiếp dưới bảng chính:** Nhấp chuột hoặc bấm `↑ / ↓` lướt từng dòng phụ đề để xem ngay dải ảnh màu gốc tương ứng, gõ sửa trực tiếp rồi nhấn `Enter` tự nhảy sang câu tiếp theo.
  - **Cửa sổ `🔍 Đối chiếu ảnh` toàn màn hình:** Hiển thị song song nhiều dòng phụ đề kèm ảnh màu gốc đã chụp, hỗ trợ lọc nhanh câu nghi ngờ/đã sửa, đánh dấu xóa an toàn (có **`↩ Hoàn tác`**) và **xuất báo cáo `.HTML` đối chiếu ảnh** mở bằng trình duyệt.
- **Giao diện trực quan:** Kéo thả video vào khung xem, nắm kéo 4 góc hộp màu xanh để chọn vùng dò phụ đề, xem phụ đề nhảy trực tiếp lên bảng theo thời gian thực, bấm vào dòng bất kỳ để tua video kiểm tra và nhấp đúp sửa chữ ngay trên bảng.

---

## 🚀 Cách chạy nhanh

### Cách 1: Nhấp đúp chạy ngay (Khuyên dùng)
Nhấp đúp vào file **`run_app.bat`** trong thư mục dự án:
- Nếu đã có sẵn môi trường `.venv`, ứng dụng mở lên ngay lập tức.
- Nếu bạn bè mới clone repo về lần đầu (máy chỉ cần có sẵn Python), `run_app.bat` sẽ tự động tải môi trường Python 3.12 cục bộ và cài đặt đầy đủ thư viện rồi mở ứng dụng.

### Cách 2: Chạy từ Terminal
```powershell
# Mở giao diện Desktop
.\.venv\Scripts\python.exe app.py

# Hoặc chạy chế độ dòng lệnh ngầm (CLI) xuất thẳng ra .srt
.\.venv\Scripts\python.exe app.py --cli -i "duong_dan_video.mp4" -o "ket_qua.srt" --lang multi
```

---

## 📦 Đóng gói thành file `.exe` gửi cho bạn bè (không cần cài Python)

Chạy lệnh sau trong PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
```
Sau khi chạy xong, toàn bộ bản chạy độc lập sẽ nằm trong thư mục `dist\VideoSubFinderModern\`. Bạn chỉ cần nén thư mục đó thành `.zip` gửi cho bạn bè giải nén bấm `VideoSubFinderModern.exe` là dùng được luôn.

---

## 🧪 Chạy kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## 📜 Giấy phép & Ghi nhận (License & Credits)

- Dự án được phân phối theo giấy phép **GNU General Public License v2.0 (GPLv2)** — xem chi tiết trong file [LICENSE](LICENSE).
- Kế thừa ý tưởng thuật toán dò vùng phụ đề cứng từ dự án gốc **[VideoSubFinder](https://sourceforge.net/projects/videosubfinder/)** của tác giả **Simeon Kosnitsky** (`skosnits@gmail.com`).
- Sử dụng động cơ nhận diện chữ mã nguồn mở **[RapidOCR](https://github.com/RapidAI/RapidOCR)** (Apache-2.0), **[AsterNet Vietnamese OCR](https://huggingface.co/asterxlabs/asternet-vietnamese-ocr)** (MIT), **OpenCV**, **ONNX Runtime DirectML** và **PySide6 (Qt for Python)**.
