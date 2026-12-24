# Tài Liệu Tổng Quan & Kiến Trúc Dự Án: VideoSubFinder Modern

> **Mục đích tài liệu:** Cung cấp bức tranh toàn diện, chính xác về mục tiêu sản phẩm, kiến trúc mã nguồn, luồng xử lý, hợp đồng bất biến (invariants), hiệu năng thực tế và cách kiểm thử/vận hành của **VideoSubFinder Modern** để bất kỳ mô hình AI hoặc kỹ sư nào đọc xong có thể hiểu đúng và làm việc ngay với codebase.

---

## 1. Tổng Quan Sản Phẩm & Triết Lý Thiết Kế

**VideoSubFinder Modern** (`v2.0.0`) là ứng dụng Desktop (Windows-first, PySide6/Qt6) kèm chế độ CLI không giao diện để **tách phụ đề cứng (Hardsub) từ video xuất thẳng ra file `.SRT`**, tối ưu đặc biệt cho **tiếng Việt đầy đủ dấu** và hỗ trợ đa ngôn ngữ (Trung, Anh, Nhật, Hàn).

### Vấn đề gốc & Cách giải quyết
- **Hạn chế của VideoSubFinder cổ điển (C++):** Cần build phức tạp, phải xuất hàng ngàn ảnh ra ổ đĩa rồi dùng phần mềm ngoài OCR, dễ mất dấu/sai dấu tiếng Việt, dễ rớt câu ngắn hoặc lệch biên thời gian trên nền phim chuyển động.
- **Hướng tiếp cận của VideoSubFinder Modern:**
  1. **Streaming một mạch trên RAM:** Đọc video -> dò biên chữ -> OCR -> lưu JPEG thumbnail gọn (~10–15 KB/dòng) ngay trong RAM -> xuất `.SRT` (chỉ ghi ảnh ra ổ đĩa khi người dùng bật `Lưu kèm ảnh cắt phụ đề` hoặc chọn `images_only`).
  2. **Không cần CUDA / Visual Studio:** Dùng `onnxruntime-directml` (DirectX 12) chạy được trên cả GPU NVIDIA, AMD lẫn Intel onboard, tự lùi về CPU an toàn.
  3. **Ưu tiên Recall = 100% (Chống sót thoại):** Thà giữ lại dòng nghi ngờ (để người dùng hoặc AI Vision kiểm tra) còn hơn xóa nhầm câu thoại ngắn (`Ta...`, `Sư phụ`, `250–350ms`).
  4. **Chống overfit theo từng phim:** Mọi ngưỡng thời gian tính bằng **`ms`** (đọc theo PTS thực / FPS video, tương thích 23.976–60 FPS & VFR), mọi ngưỡng không gian quy đổi theo **`% ROI` / chiều rộng chuẩn hóa** (480p–4K, ROI 1–2 dòng); quy tắc đặc thù thể loại (ví dụ xưng hô cổ trang) hoặc watermark web phim tách thành cấu hình tùy chọn bên ngoài lõi.

---

## 2. Công Nghệ & Môi Trường Thực Thi

- **Ngôn ngữ & Python:** Python `>=3.11,<3.14` (môi trường phát triển tại `d:\VideoSubFinder\.venv\Scripts\python.exe`, CPython 3.12).
- **Thư viện cốt lõi** ([pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt)):
  - `PySide6>=6.7.0`: Giao diện Desktop (**Cinema Carbon Studio** dark theme) + `QThread` worker nền.
  - `opencv-python>=4.9.0` & `numpy>=1.26.0`: Giải mã video, Sobel edge, Ring Buffer, lọc K-Means (`cv2.kmeans`), xử lý ảnh ROI & dựng Contact Sheet JPEG.
  - `rapidocr>=2.0.0` + `onnxruntime-directml>=1.19.0`: Dò vùng chữ PP-OCR DBNet chạy trên DirectML GPU (hoặc CUDA/CPU) và nhận diện đa ngôn ngữ (PP-OCRv6/v5).
  - `AsterNet Vietnamese OCR` (`asternet_vi_rec.onnx` + `asternet_vi_vocab.json`): Tự tải 1 lần từ HuggingFace về thư mục `models` của `rapidocr` (hoặc `~/.cache/videosubfinder_modern/models`) để nhận diện tiếng Việt đầy đủ dấu trên `CPUExecutionProvider`.
  - `requests>=2.31.0`: Gọi REST API trực tiếp tới Google Gemini (`generativelanguage.googleapis.com/v1beta`) và Ollama / OpenAI-compatible endpoints (không cần SDK nặng).
  - `pytest>=8.0.0`, `pyinstaller>=6.10.0` (`[project.optional-dependencies] dev`).

---

## 3. Cấu Trúc Thư Mục & Trách Nhiệm Từng Module

```text
d:\VideoSubFinder\
├── app.py                              # Entry point GUI & CLI (--cli -i video -o out.srt)
├── run_app.bat                         # Launcher 1-click trên Windows (tự tạo .venv nếu thiếu)
├── pyproject.toml / requirements.txt   # Khai báo package & dependencies
├── assets/
│   ├── app_icon.svg / .png / .ico      # Biểu tượng app gốc Cinema Carbon Studio
├── vsf_core/                           # Tầng xử lý lõi (không phụ thuộc PySide6)
│   ├── models.py                       # Dataclass: ROIBox, ScanConfig, CandidateSegment, SubtitleEntry
│   ├── detector.py                     # Dò phân đoạn chữ + Ring Buffer + AnchorMask tinh chỉnh biên + K-Means
│   ├── original_detector.py            # Chế độ dò theo luật bản C++ gốc (ScanConfig.detector="original", UI bật sẵn khi chọn tiếng Việt; ScanConfig và CLI mặc định "default")
│   ├── stable_reader.py                # Đọc câu tiếng Việt cho chế độ trên: xóa nền động, đối chiếu 2 bộ đọc
│   ├── static_overlay.py / subtitle_layout.py  # Học watermark cố định và chỗ đứng của sub trong từng phim
│   ├── vi_spelling.py / vi_context.py  # Chọn dấu cho chữ còn mơ hồ theo ảnh và từ đứng cạnh (vi_syllables.py, vi_bigrams.npz)
│   ├── ocr_engine.py                   # RapidOCR DBNet (GPU DirectML) + gom dòng + zoom 1 từ + AsterNet/PP-OCR
│   ├── vi_recognizer.py                # AsterNet BiLSTM+CTC tiếng Việt trên CPU AVX2
│   ├── pipeline.py                     # Luồng kết nối detector -> OCR -> Raw<->KMeans fallback -> gom trùng live
│   ├── cleaner.py                      # Tầng 1 Offline: âm vị học tiếng Việt, watermark, dọn nhiễu (mặc định không gộp câu)
│   ├── ai_cleaner.py                   # Tầng 2 AI Text REST (Gemini/Ollama), xoay vòng đa key, lưu settings ngoài repo
│   ├── vision_cleaner.py               # Tầng 2 AI Vision: mỗi câu một ảnh nét, nhìn lại lần hai trước khi đổi
│   ├── image_import.py                 # Phương án 2: OCR thư mục ảnh sub đã lưu (sub_0001_<bắt đầu>__<kết thúc>.png) -> phụ đề
│   └── exporter.py                     # Đọc/xuất định dạng SubRip (.srt) chuẩn UTF-8
├── vsf_ui/                             # Tầng giao diện Desktop PySide6
│   ├── theme.py / icons.py             # Design tokens Cinema Carbon (#09090B) & vector SVG icon kit
│   ├── main_window.py                  # Cửa sổ chính, ExtractionWorker, Undo stack (15 bước), trim đầu/cuối
│   ├── video_canvas.py                 # Khung xem video, kéo thả file, hộp ROI 8 điểm nắm kéo/di chuyển
│   ├── subtitle_table.py               # Bảng phụ đề live, tô vàng độ tự tin thấp, sticky auto-scroll & nút ↓ +N
│   ├── crop_inspector.py               # Thanh đối chiếu ảnh gốc & sửa nhanh dưới bảng chính (Enter lưu & nhảy tiếp)
│   ├── review_dialog.py                # Cửa sổ Đối chiếu ảnh toàn tập & xuất báo cáo .HTML nhúng base64
│   └── cleaner_dialog.py               # Cửa sổ Lọc Rác 2 tầng (Offline + AI Vision/Text), Diff preview, quản lý key
├── scripts/
│   ├── build_exe.ps1                   # Đóng gói PyInstaller --onedir vào dist\VideoSubFinderModern\
│   ├── build_vi_bigrams.py             # Tạo lại vsf_core/vi_bigrams.npz từ Wikipedia tiếng Việt
│   └── diagnose_clip.py                # CLI truy vết detector -> anchor -> OCR -> cleaner cho đoạn clip bất kỳ
└── tests/                              # Bộ kiểm thử tự động pytest (hiện 58 test cases)
    ├── test_detector_generalization.py # Đa FPS (23.976/25/29.97/60), VFR PTS, sub vàng, hộp mờ, fade, cắt A->B
    ├── test_pipeline.py                # Pipeline E2E, K-Means, 2 dòng bất đối xứng, panning/credits, fallback
    ├── test_lines_together.py          # Hai người nói cùng lúc: mỗi câu một dòng, giờ riêng, ảnh riêng, lọc không mất
    ├── test_cleaner.py                 # Âm vị học TV, giữ mốc >=250ms, không gộp câu, Undo UI
    ├── test_ai_cleaner.py              # Xoay key 429, tự chuyển model 404, retry/fallback 503, settings ngoài repo
    ├── test_vision_cleaner.py          # Ảnh gửi cho AI, nhìn lại lần hai, dấu ba chấm & cắt ảnh từ video
    └── test_review_ui.py               # Xuất HTML QC, inspector sửa nhanh, sticky scroll, dropzone mở video
```

---

## 4. Kiến Trúc Luồng Xử Lý End-to-End

### A. Tách Hardsub (`vsf_core/detector.py` -> `pipeline.py` -> `ocr_engine.py`)
1. **Lấy mẫu thô & khử nền động (`iter_subtitle_segments`):**
   - Đọc **tuần tự** khung hình bằng `cv2.VideoCapture.read()` (tránh nhảy sai keyframe của `cap.set()` khi quét; nếu `start_ms > 0` sẽ `cap.set` lùi `1500ms` để warm-up rồi đếm tuần tự theo PTS tăng đơn điệu), resize vùng ROI về chiều rộng `<= 960px` chuyển xám và đẩy vào **Ring Buffer (`collections.deque`)** giữ cửa sổ ~`4.5 giây` (~8–12 MB RAM).
   - Theo chu kỳ `sample_fps` (mặc định `15.0`, cho phép `2..video_fps`), tính mặt nạ nét dọc Sobel `|dI/dx| >= 72` (`_compute_fine_stroke_mask_from_gray`) và giao theo thời gian `static_mask = prev_raw_mask & stroke_mask` để triệt tiêu nền chuyển động.
   - Kiểm tra sự xuất hiện chữ bằng mật độ nét toàn ROI lẫn **mật độ lát cắt ngang theo hàng chữ** (`_peak_horizontal_band_density`, bất biến chiều cao khi ROI để cao `25–30%` cho phụ đề 2 dòng).
   - Kiểm tra đổi câu (cắt cảnh A -> B, nháy cực tính Sobel trái/phải, biến động vùng tâm chữ `center_ok` để tách câu giữa các chữ tĩnh hai bên góc, hoặc `too_long >= 1400ms`, checkpoint vùng nhiễu `>= 280ms`).
   - Với mỗi đoạn ứng viên tạo `_PendingSegment` gồm **khung đại diện** (điểm giữa vùng đỉnh nét `>= 65%` năng lượng) và đẩy vào hàng đợi `pending_queue` đợi `lookahead_ms` (~`320ms`).
2. **Tinh chỉnh biên từng khung bằng Anchor Mask (`_extract_anchor_mask` + `_refine_segment_bounds`):**
   - Từ `anchor_gray` (+ `raw_crop_bgr`), tách lõi chữ + vành viền bao quanh (`_AnchorMask`) qua 3 nhánh tổng quát theo thứ tự ưu tiên:
     - *Path 1a:* Chữ sáng (`gray >= 195`) có viền tối / nền tối (`gray <= 115`), lọc thành phần bám biên ROI (`_strip_border_components`) và gom theo hàng chữ (`>= 2` thân chữ/hàng để giữ cả câu 1–2 chữ lẫn đủ cả 2 dòng của phụ đề 2 dòng).
     - *Path 1b:* Chữ màu bão hòa (vàng/hổ phách/lục lam...) có kênh HSV Value `>= 185`.
     - *Path 2:* Chữ không viền, chữ tối trên nền sáng hoặc tương phản thấp (`>= 18` đơn vị độ xám so với vành ngoài).
   - Chấm điểm mọi frame quanh event trong Ring Buffer tại **đúng tọa độ pixel của `anchor_mask`** (`contrast_ratio`, `NCC`, `strong_hit`, `fade_hit`). Vì chỉ chấm đúng vị trí nét chữ neo, mọi đốm sáng/áo trắng/rác lệch vị trí ngoài biên (như nhiễu đầu/đuôi câu) không thể kéo giãn `start_ms` / `end_ms`.
   - Dò ngược từ `anchor_ms` tìm `start_ms` và dò xuôi tìm `end_ms`: bắt qua lỗi nén chớp `< max_glitch_ms` (`55ms`), hỗ trợ mở rộng nhạy fade-in (tối đa `360ms`) / fade-out (tối đa `240ms`) với điều kiện **cường độ tăng/giảm đơn điệu và rớt sạch về nền** ngay sát ngoài biên. Tự động tách gọn biên cắt thẳng A -> B (0 frame trống) và khử đoạn cắt trùng chứa lọt trong đoạn liền trước nếu `anchor_mask` khớp 2 chiều.
3. **OCR & Cơ chế cứu nghịch bổ sung Raw <-> K-Means (`pipeline.py` & `ocr_engine.py`):**
   - **Ngôn ngữ `"vi"`:** `RapidOCR` chạy **DBNet** (`use_det=True, use_rec=False`) trên **DirectML GPU** (hoặc CUDA/CPU) để tìm box chữ, gom box theo từng hàng dọc và cụm từ ngang -> cắt từng dòng chuyển vào **`VietnameseLineRecognizer` (AsterNet ONNX)** chạy trên **`CPUExecutionProvider`** (với `prepare_hardsub_line_rgb` chuẩn hóa nền trắng chữ đen và giới hạn chiều rộng `<= 1024px`). Nếu banner rộng mà DBNet bỏ sót chữ 1–2 từ, `_recognize_vietnamese_crop` tự zoom 60% vùng giữa kèm padding dọc tỷ lệ và chạy lại DBNet.
   - **Fallback bổ sung (`pipeline.py`):** Nếu ảnh chính (Raw hoặc đã qua `apply_kmeans_text_filter`) cho kết quả rỗng hoặc suy giảm (`conf < 0.80`, quá ngắn `<= 2` ký tự, hoặc điểm sạch tiếng Việt `< 0.65`) — và khi dùng Raw thấy có dấu hiệu viền chữ `_has_outlined_subtitle_signature` — pipeline tự chạy thử bản ảnh còn lại (`KMeans <-> Raw`), chấm điểm `_ocr_quality_score` để giữ bản sạch hơn.
   - **Lưu cache & Gộp trùng trực tuyến:** Mã hóa ảnh màu gốc `raw_crop_bgr` thành JPEG bytes (`crop_jpeg`) giữ trong `SubtitleEntry` trên RAM; nếu đoạn kế tiếp cách `<= merge_gap_ms` (`450ms`) và `are_texts_equivalent` khớp nhau (không gộp 2 câu sạch `score >= 0.90` khác nhau cả 1 từ nguyên vẹn), pipeline gộp mốc thời gian và giữ bản OCR tốt hơn.

#### A2. Chế độ dò theo luật bản gốc (`vsf_core/original_detector.py`, chọn bằng `detector="original"`)
- Chuyển từ `IPAlgorithms.cpp`/`SSAlgorithms.cpp` của VideoSubFinder C++ (GPLv2), hằng số lấy từ `general.cfg` mặc định, căn giữa.
- Chữ chỉ được nhận khi nét và độ sáng đứng yên 8 khung liên tiếp; không bao giờ cắt câu theo độ dài. Câu ngắn hơn 8 khung bị bỏ.
- Đã đối chiếu với bản C++ biên dịch thật (22/12/2026): mặt nạ chữ từng khung và mốc giờ trùng khớp trên 46 clip tổng hợp 640x360.
- Khác bản gốc có chủ ý: khung lớn hơn 1280x720 được phân tích ở cỡ đó (`MAX_WORK_WIDTH`, `MAX_WORK_HEIGHT`), bỏ khung không có nét rõ (`MIN_EDGE_PEAK`), giữ câu còn trên màn hình khi hết đoạn quét.
- **Dòng thêm vào hoặc rời đi (`_line_change`):** luật gốc so nguyên hàng chữ và cho lệch 30%, nên một dòng ngắn ("- Nhanh") hiện thêm sát dòng dài đang đứng yên bị coi là cùng câu và mất hẳn. Bản này xét riêng cụm nét mới/mất; tách nhầm vô hại vì pipeline nối lại các đoạn của cùng một câu (xem **Gộp câu**).
- **Nhảy bước (`_skip_unchanged`, `next_possible_start`):** khi câu đang đứng yên chỉ phân tích mỗi 4 khung (nửa độ dài câu ngắn nhất); hễ khác là phân tích lại từng khung, nên mốc giờ không đổi.
- **Theo dõi chữ trước, luật C++ sau (`vsf_core/letter_tracker.py`, từ 23/12):** luật C++ so hình nét giữa các khung nên bỏ sót câu ngắn trên cảnh rối ("Mời", "Rõ"). `LetterTracker` tìm thẳng dấu hiệu của hardsub: nét sáng (`FILL`) nằm trong viền tối (`OUTLINE`), đứng yên cả ở khung tối nhất lẫn sáng nhất của một khối `BLOCK` khung. Viền phải tối hơn hẳn chữ ở mọi khung (tối đa 60% độ sáng): cảnh đỏ thuần sáng như chữ ở một kênh màu mà tối như viền về độ sáng, nên trước đây câu trên cảnh lửa, máu bị nhận sớm vài khung hoặc mất. Mỗi dòng chữ (`_Row`) được theo dõi riêng: còn sáng, viền còn tối và không tối hơn hẳn lúc đầu (`_least`, cho cảnh đỏ/xanh) thì câu còn. Luật C++ chỉ chạy ở những khung mà bộ theo dõi không thấy chữ, để vẫn nhận chữ không viền.
- **Ba chỗ dễ mất câu trong `LetterTracker`:** (1) trên nền sáng, cảnh phim và câu mới thắp sáng phần lớn chỗ của câu cũ, nên một hàng chữ chỉ còn "đang hiện" khi giữ được `KEPT` số điểm sáng lúc đầu. (2) Mảnh cảnh nhỏ (`FEW` so với câu sau) không được giữ khung hình của câu bắt đầu bên dưới nó (`_cut_off`), nếu không câu ngắn còn dưới `SHORTEST` khung và bị bỏ. (3) Đốm sáng đến rồi đi không cắt câu (`_main_rows`, `_more_text`).
- **Câu rất ngắn cạnh thứ khác trên màn hình (23/12, từ thử thách dán câu lên cảnh phim thật):** (1) mỗi hàng chữ được so riêng: một dòng dài đứng yên (watermark, chữ Trung) không được che việc câu ngắn bên dưới đã đổi. (2) Chỗ vừa tối như viền mà nay sáng, hoặc ngược lại, từ `OTHER` trở lên là chữ khác (`_Row.other_in`), dù hai câu gần trùng nét; mảnh cảnh đỏ có luma thấp không tính. (3) Hàng không nằm giữa (`_off_centre`, `_has_line`) có thể chỉ là hoa văn sáng của cảnh: câu hiện lên cùng hàng với nó vẫn là câu mới. (4) Khi câu chưa đủ `SHORTEST` khung mà một hàng rời đi, các hàng còn sáng đi tiếp (`_drop_what_left`). (5) Câu bị cắt bớt khung hình vẫn được giữ phần còn lại. (6) Câu dưới `SHORTEST` khung lấy lại các khung trước đó mà đốm sáng đến sau đã che (`_take_earlier_frames`). (7) Bộ đọc: khung gốc (`raw`) được dò và đọc riêng khi ảnh tối nhất không cho câu nào chắc chắn, vì câu biến mất trước khi đoạn kết thúc chỉ còn nguyên trong khung gốc. Không thay các luật này nếu chưa chạy lại thử thách.
- Chữ đứng quá `LONGEST_MS` là biển hiệu/watermark, được bỏ qua để câu thoại phía trên vẫn được nhận.
- **Dòng bị mép vùng quét cắt:** `_FrameSource` giữ thêm `ABOVE` (12% chiều cao khung) phía trên vùng quét; `StableCueReader._read_above` chỉ nhận dòng nằm phía trên khi nó thẳng trục và cao bằng dòng bên dưới. `_read_overlooked` đọc lại hàng chữ mà bộ theo dõi thấy nhưng DBNet bỏ sót. Mép vùng quét chỉ cắt mất 2–3 điểm ảnh đầu chữ thì vẫn phải đọc cả phần phía trên (24/12: "ưỡng ép ao ngược" thay vì "Cưỡng ép đảo ngược").
- **Tách hàng chữ (`rows_of_letters`, 24/12, từ Tiên Nghịch 150, 23:53):** không dùng kích thước nào tính theo chiều cao vùng quét. Trước đây vùng quét cao làm hàng tiếng Việt dưới dính vào hàng chữ Trung, cả ô bị coi là chữ Trung và câu bị bỏ. Giờ tách tại chỗ trũng giữa các hàng, lặp tới khi mỗi phần là một hàng, rồi trả dấu về cho hàng của nó. Phần chữ bắt đầu ngay ở mép trên vùng quét có thể là đuôi của dòng bị cắt, nên chỉ coi là dấu khi rất thấp (dưới 0,3 chiều cao hàng). Vệt sáng mảnh của cảnh nối hai hàng (Tiên Nghịch 168, 17:30) vẫn tính là khoảng trống, và ô chữ luôn chừa chỗ cho đuôi "g", "y" của hàng mình (`_reach_of_row`): chữ nào chạm mép ô sẽ bị xóa như nền, "ngươi duyên" thành "nươi du ên".
- **Dòng trên của thoại hai dòng nằm ngoài vùng quét (23/12, từ Tiên Nghịch 150, 5:04):** dòng trên hiện sau dòng dưới 0,7 giây; bộ theo dõi chỉ canh trong vùng quét nên không tách câu, và ảnh tối nhất của cả câu không còn dòng đó. Nay `LetterTracker` nhìn cả dải `ABOVE`; một dòng ở đó chỉ được tính khi nối tiếp một dòng trong vùng quét (`_signs_above`: sát trên, cao tương đương, cùng giữa hoặc cùng mép trái), để bảng tên nhân vật không cắt vụn câu. Chỗ chữ của nó đi kèm đoạn (`letters_above`) để người đọc không phụ thuộc DBNet. `SubtitleLayout` giữ câu một hai chữ ("- Ừ") khi nó đứng sát một dòng khác của cùng thoại.
- **Đốm sáng của cảnh tắt ngay trước khi đổi câu (23/12, từ Tiên Nghịch 171, 15:02,96):** khối `BLOCK` khung lúc đó vắt qua hai câu nên chỉ còn các nét trùng nhau, bộ theo dõi tưởng câu cũ đã hết, cắt sớm 1–4 khung; đoạn sau mang vài khung câu cũ và trọn câu mới, đọc ra câu cũ, và câu mới mất hẳn. Hay gặp khi vùng quét kết thúc ngay dưới dòng tiếng Việt. Nay: hàng chữ còn nổi trên khung đang xét thì giữ trọn nét, không thu lại theo khối (`_go_on_with_rest`); mọi khung của bước đều được xét, không dừng ở khung đầu tiên có thay đổi; khi một dòng rời đi mà dòng còn lại chỉ ở thêm dưới `SHORTEST` khung thì câu kết thúc cùng dòng còn lại (`_frames_of_the_rest`), để không mất các khung cuối. Hoa văn thưa nét (`SPARSE`) ngay trên câu không phải là dòng trên của thoại. Đo lại bằng cách quét các cặp câu nối liền nhau với vùng quét ngẫu nhiên, kể cả vùng không chứa dòng chữ Trung.
- **Gộp câu (quy tắc của chủ dự án: không gộp hai câu giống nhau, mỗi câu giữ giờ riêng):** chỉ nối các đoạn của cùng một câu mà bộ dò đã cắt, và chỉ bước quét làm việc này vì chỉ nó thấy màn hình. Điều kiện: chữ chưa từng rời màn hình dù chỉ một khung (`CandidateSegment.continues`), dòng chữ Trung bên dưới không đổi (`_something_else_said`, từ các `LineRead.foreign`; chữ đọc dưới `SURE_CHINESE` không được tính, và hai mẩu nằm ở hai chỗ khác nhau của cùng một dòng không nói lên điều gì, xem `_can_be_one_line`), và không có thêm hay bớt một dòng chữ thật (`_line_joined_or_left`). Hai người nói cùng lúc thì mỗi câu là một dòng SRT riêng: dòng nào ở lại trên màn hình thì giữ giờ của chính nó dù dòng bên cạnh thêm, bớt hoặc đổi (`_rows_apart`), và gạch đầu dòng tách hai người nói dù họ hiện cùng lúc (`_Shown.speakers`). Vì vậy hai dòng có thể trùng giờ bắt đầu: đừng dùng riêng `start_ms` để nhận ra một câu. Câu một người nói dài hai hàng vẫn là một dòng SRT. Bảng chỉ nhận một câu khi câu đó đã xong (`on_entry_added`). Khi gộp, chữ lấy từ đoạn hiện lâu nhất (ảnh chồng nhiều khung thì nét sạch hơn). Câu hiện dần từ trái sang phải trong `APPEARING_MS` đầu cũng được gộp vào câu đầy đủ (`_grows_into`).
- **Chữ ma (`is_ghost`):** ảnh tối nhất của nhiều khung có thể vô tình tạo ra nét giống chữ. Dòng đọc không chắc mà nét không nổi lên trong khung hình gốc (`raw`) thì bỏ; dòng đọc chắc chắn không bao giờ bị bỏ. Vài chữ rời đọc không chắc cạnh một câu rõ cũng bị bỏ (`_without_scraps`).
- Đoạn quét dài hơn 2 phút được chia khúc 60 giây chạy trên nhiều tiến trình (`_scan_parallel`); kết quả giống hệt chạy một tiến trình (có test).
- **Đọc chữ (`vsf_core/stable_reader.py`, chỉ tiếng Việt):** bộ dò đưa thêm `darkest_crop_bgr` (giá trị tối nhất của từng điểm ảnh khi câu còn hiện), nên cảnh chuyển động phía sau tối đi còn chữ sáng giữ nguyên. Vùng sáng chạm mép ảnh cũng bị tô đen.
- **Ảnh tối nhất chỉ gồm khung hình của chính câu đó (24/12, từ Tiên Nghịch 151, 8:51):** biết câu cũ hết ở đâu là vài khung sau khi câu mới đã hiện, nên `_Open.late` giữ các khung cuối lại, đóng câu xong mới gộp vào `darkest`. Nếu không, viền chữ của câu sau lọt vào ảnh câu trước và bị đọc thành dòng rác.
- **Đọc thẳng hàng chữ đã biết (`_read_rows`):** bộ theo dõi đã cho biết chữ nằm ở đâu (`CandidateSegment.letters`), nên nếu mọi hàng đọc ra chắc chắn, không có từ lạ và không còn nét sáng nào nối bên cạnh thì bỏ qua DBNet. Trước đây mỗi câu chạy DBNet 4-5 lần, đó là phần tốn CPU nhất của khâu đọc.
- **Bỏ sớm ô không có chữ:** đo trên máy thật, khoảng 60% công đọc tốn cho ô không có chữ. `_read_row` dừng sau 2 lần đọc khi cả hai bộ đọc đều không chắc (`CLUELESS`) và đọc ra khác nhau.
- Mỗi dòng được đọc bằng AsterNet và bộ đọc đa ngôn ngữ PP-OCRv6. Hai bên khớp thì chắc chắn; dòng Trung/Nhật/Hàn và watermark mờ (`FAINT`) bị bỏ; chỉ một bên đọc được thì giữ với độ tự tin 0.5 để soát tay.
- Watermark đứng yên suốt phim: `static_overlay.py` học màu và độ trong của nó từ 60 thời điểm rồi trừ hẳn khỏi từng khung (`StaticOverlay.erase`) trước khi dò; phần còn sót được `is_overlay` bỏ. `keep_bright` làm tối phần mờ hơn sub để watermark nằm cùng hàng không lẫn vào.
- AsterNet đọc mỗi dòng 5 lần ở vị trí/độ rộng hơi khác (`_variations`) rồi bỏ phiếu. Đừng dừng sớm khi 2 lần đầu giống nhau: đã thử, mất khoảng 10 câu đúng dấu mỗi 300 câu.
- **Ảnh đưa vào bộ đọc quyết định dấu đúng hay sai.** `prepare_hardsub_line_rgb` coi mọi điểm tối hơn 70% độ sáng của chữ là giấy trắng: quầng xám quanh nét chữ từng làm khe hở của dấu bị lấp (đo một lần đọc trên 3 phim: từ 788 lên 816 câu đúng trong 884). `clean_line` trả lại dấu nặng hoặc dấu phụ bị mép khung chạm vào ("bị" từng thành "bi"). Nới khung cắt hoặc căn khung theo nét chữ đều đã thử và làm kết quả kém đi.
- `reconcile` bỏ dấu `, . : ;` ở giữa câu nếu bộ đọc thứ hai không thấy.
- `vi_spelling.py` cân lại chữ còn mơ hồ: xác suất CTC của cả từ cộng khả năng âm tiết đó đứng sau âm tiết trước (`vi_context.py`), chọn cả chuỗi hợp lý nhất của dòng (Viterbi). Tên riêng (viết hoa giữa câu) chỉ dùng độ phổ biến với trọng số thấp. Trọng số ngôn ngữ (`WEIGHT` 0.45, `NAME_WEIGHT` 0.1) được chọn trên các phim thử; từ nào đếm được dấu trên hình thì chỉ dùng `WEIGHT_OF_COUNTED` 0.25 vì hình đã đủ rõ; để 0.7 thì từ phổ biến đè lên chữ đã đọc đúng ("rồi kìa" thành "rồi kia"). Chữ nhìn rõ (`CERTAIN`) chỉ bị đổi khi số dấu trong hình không khớp (xem `vi_marks.py`). Chữ dính nhau ("vịnày") được tách khi từ đó không tồn tại, bộ đọc có thấy khe hở (`GAP`) và mọi phần đều là âm tiết có thật.
- Số liệu ngôn ngữ: `vi_syllables.py` (tần suất âm tiết từ `wordfreq`, CC BY-SA 4.0) và `vi_bigrams.npz` (568 nghìn cặp âm tiết đếm từ Wikipedia tiếng Việt/Wiki40B, CC BY-SA 3.0, thêm danh sách từ ghép của `pyvi`, giấy phép MIT, vì Wikipedia hiếm có lời thoại như "chó má", "tính sổ"; tạo lại bằng `scripts/build_vi_bigrams.py`).
- **Đếm dấu (`vi_marks.py`):** AsterNet quen miệng nên đọc "Ngươi" thành "Người" cả khi hình rất rõ. `count_marks` đếm các mảnh nằm trên thân chữ của từng từ (chấm chữ i, mũ, thanh) và `respell` trừ `WRONG_MARKS` cho cách viết có số dấu khác. Chỉ tin khi phần lớn các từ khác trong dòng có đúng số dấu.
- **Nhân chứng thứ hai (`vi_witness.py`):** bộ đọc đa ngôn ngữ không biết hết chữ Việt nhưng đọc từng chữ một, không theo thói quen. Bảng `_COUNTED` cho biết nó hay đọc mỗi chữ thành gì (đếm trên 1778 dòng của 6 tập, kiểm chéo bằng cách bỏ từng tập ra). `respell` cộng `WITNESS` lần xác suất đó, và lấy trung vị thay cho trung bình của các lần đọc.
- `cleaner._VI_SYLLABLE_RE` phải có đủ vần: từng thiếu "ưu" và "uyu" nên "Cứu", "Lưu", "Hữu" bị coi là rác.
- `subtitle_layout.py` học dần chỗ đứng của sub (chiều cao, hàng, trục giữa) từ các dòng chắc chắn; dòng chỉ có 1-2 chữ cái mà nằm chỗ khác thì bỏ. Dòng từ 3 chữ cái trở lên không bao giờ bị bỏ vì vị trí.
- `pipeline._read_in_parallel` đọc nhiều câu cùng lúc (tối đa 8 luồng) trong khi bộ dò vẫn chạy; mỗi phiên ONNX dùng 1 nhân, DBNet trên GPU có khóa.
- DBNet ở đây dùng ảnh cạnh dài tối đa 1280 (`DETECT_MAX_SIDE`), nhanh hơn mặc định của RapidOCR (phóng cạnh ngắn lên 736).
- Vị trí chữ: chỉ nhận chữ nằm giữa vùng quét, như bản gốc với căn giữa.
- Chữ tối trên nền sáng: đọc thêm ảnh âm bản khi ảnh thường không cho dòng nào chắc chắn.
- Khi sửa `original_detector.py`, giữ nguyên thứ tự luật và hằng số; đừng "tối ưu" mà không đối chiếu lại.

### B. Làm Sạch & AI Vision / Text (`cleaner.py`, `ai_cleaner.py`, `vision_cleaner.py`)
1. **Tầng 1 — Offline (`clean_subtitles_offline`):**
   - Cắt dòng chứa từ khóa watermark (`DEFAULT_WATERMARK_KEYWORDS`: chỉ gồm cụm phổ thông, domain riêng do người dùng nhập).
   - Chấm điểm âm vị học tiếng Việt (`vietnamese_cleanliness_score`: ghép vần `_VI_SYLLABLE_RE`, lỗi nguyên âm bất khả thi `_BAD_VI_VOWEL_RE`, lẫn hoa/thường nội bộ `_has_internal_mixed_case`, vẫn bảo toàn từ tiếng Việt bị dính khoảng trắng `_is_glued_vietnamese_word` và từ mượn ASCII `len >= 2` để gửi sang AI tách từ).
   - **Quy tắc chống xóa nhầm (`min_preserve_gibberish_ms = 250`):** Chỉ xóa cứng watermark và nhiễu siêu ngắn **`< 250ms`**; mọi đoạn `>= 250ms` đọc ra nhiễu đều được **giữ nguyên mốc thời gian** và gắn ghi chú `"Nghi ngờ lỗi OCR..."` (hiển thị nhãn hổ phách `Nghi ngờ (giữ)` trong [cleaner_dialog.py](vsf_ui/cleaner_dialog.py)) để soát tay hoặc cứu bằng AI Vision.
   - Không gộp câu (`merge_duplicates = False`). Ô "Gộp các dòng gần giống nhau" trong hộp lọc chỉ dành cho file SRT cũ bị cắt vụn, mỗi lần mở đều để trống. AI đòi bỏ hoặc gộp một trong hai câu giống nhau thì bị từ chối; `rescue_lost_lines` coi câu bắt đầu đúng lúc câu trước hết là câu khác.
   - Câu đọc chắc chắn (độ tự tin từ 0.85) không bao giờ bị xóa; mỗi thay đổi có lý do trong hộp xem trước và khôi phục được.
2. **Tầng 2 — AI (`ai_cleaner.py` & `vision_cleaner.py`):**
   - **2 chế độ:** `vision_all` (mặc định, gửi ảnh của mọi câu) và `text_only`. Chế độ `hybrid` đã bỏ (24/12): nó chỉ gửi câu trông lỗi, mà câu sai một dấu thì trông sạch và độ tự tin gần 1 (6 phim: 28 dòng khác file làm tay, chỉ 1 dòng được gửi).
   - **Ảnh gửi đi:** Gemini nhận mỗi câu một ảnh nét cỡ gốc (tối đa 1920 px, 16 câu mỗi lượt gọi, số `#k` ghi ngay trước ảnh). Gemini dùng số token như nhau cho mỗi ảnh dù to hay nhỏ, nên ghép 16 câu vào một ảnh thu nhỏ làm mờ dấu ("Tổ" thành "Tỏ"). Từ Gemini 3 dùng `mediaResolution = MEDIUM` (560 token mỗi ảnh): đo trên 324 câu thì đọc đúng ngang HIGH mà tốn nửa số token; Gemini 2.x dùng HIGH vì MEDIUM của nó chỉ có 256. Câu có dòng trên lấn ra ngoài vùng quét thì ảnh được nối thêm phần phía trên (`pipeline._whole_picture`, `vision_cleaner.crop_of_cue`), vì ảnh cụt dấu khiến AI sửa câu đúng thành sai. Máy chủ kiểu OpenAI/Ollama có thể chỉ nhận một ảnh nên vẫn dùng ảnh ghép (`build_contact_sheet_jpeg`). Nhập `.SRT` ngoài thì `extract_missing_crops_from_video` tự cắt ảnh từ video ở giữa mỗi câu.
   - **Ai thắng khi AI đọc khác bản quét:** câu quét chắc chắn (`is_certain`) giữ nguyên chữ; câu đọc rõ chỉ đổi khi AI nhìn ảnh lần hai và vẫn chọn cách đọc đó giữa hai cách (`_confirm`), không thì giữ chữ quét và ghi "Nghi ngờ"; câu đọc rõ mà AI đọc khác hẳn vài chữ (không ít chữ cái hơn, `Verdict.wanted`) cũng phải qua lần nhìn thứ hai mới được đổi; câu đọc lỗi thì lấy chữ của AI. Dấu "..." AI thấy trên ảnh được nhận khi bản quét có một hoặc hai chấm ở đó (`take_dots`). Câu từ file `.SRT` có độ tự tin 0.99 vì không ai đo, nên AI vẫn được sửa. Mốc giờ không bao giờ đổi.
   - **Prompt theo hồ sơ phim (`AI_STYLE_PROFILES`):** Mặc định `"general"` (trung tính cho mọi thể loại); hồ sơ `"historical"` bổ sung quy tắc phân biệt ngôi `"ngươi/người"`. Cộng thêm `custom_instructions` tùy biến theo phim.
   - **Không để AI làm mất câu:** trả lời thiếu id, lệch id, trùng id, hoặc đòi xóa/viết lại hẳn câu đọc rõ đều bị từ chối và giữ câu gốc (`tests/test_no_line_lost.py`). Lượt trả lời hỏng hoặc thiếu câu được hỏi lại một lần, chỉ gồm những câu còn thiếu. Ở chế độ văn bản, câu gần như chắc chắn không gửi đi.
   - **Độ bền API:** Tự xoay vòng đa API key khi HTTP `429`/`403`/`503`, tự nhận diện lỗi quota limit=0, tự chuyển model khi Google trả `404` kèm gợi ý model mới (`_extract_gemini_recommended_model`), backoff có thể hủy khi `503` quá tải.

---

## 5. Phân Chia CPU vs GPU (Lý Do Kỹ Thuật Cần Biết)

| Thành phần | Thiết bị thực thi | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| Decode Video, Sobel, Ring Buffer, `anchor_mask`, K-Means | **CPU** (OpenCV + NumPy) | Xử lý tuần tự + rẽ nhánh logic cao -> chạy CPU ổn định và chính xác PTS. |
| **PP-OCR DBNet** (`text_det` khoanh vùng chữ) | **GPU DirectML** (`DmlExecutionProvider`, fallback CUDA/CPU) | Nhanh gấp **~3.9 lần CPU** trên máy test (`179.6 ms/crop` vs `694.5 ms/crop`). GPU chỉ sáng tải theo từng nhịp khi có segment gửi vào OCR. |
| **AsterNet Tiếng Việt** (`vi_recognizer.py`) | **CPU** (`CPUExecutionProvider` AVX2) | BiLSTM chiều rộng thay đổi `T` biên dịch shader trên DirectML rất chậm; CPU AVX2 chỉ mất ~23 ms/dòng. |

- **Vì sao vẫn tốn CPU khi đã bật tăng tốc:** ô tăng tốc chỉ chuyển DBNet sang card. Giải mã video, dò chữ và AsterNet chạy CPU. AsterNet là mạng tuần tự, chạy trên DirectML chậm hơn CPU.
- `gpu_detector.py`: mỗi cỡ ảnh một phiên DirectML với kích thước cố định, vì đổi cỡ làm DirectML dựng lại từ đầu.
- `workload.py`: tiến trình quét chạy ở mức ưu tiên thấp.

---

## 6. Hợp Đồng Bất Biến (Invariants) Khi Sửa Code

1. **Recall = 100% là ưu tiên số 1:** Không nâng ngưỡng mật độ `detector` chia theo toàn bộ chiều cao ROI (sẽ làm rớt chữ ngắn 1–2 chữ khi ROI cao cho phụ đề 2 dòng); không xóa cứng ở `cleaner` các đoạn `>= 250ms` chỉ vì chuỗi OCR xấu.
2. **Bảo toàn timestamp tuyệt đối ở tầng AI:** Cả `proofread_subtitles_with_ai` lẫn `proofread_subtitles_with_vision` tuyệt đối không được phép sửa hoặc phát sinh mới `start_ms` / `end_ms` (chỉ sửa `text` hoặc đặt `drop` theo đúng `id`).
3. **Tổng quát đa phim:** Không đưa tên phim, tên nhân vật, domain fansub cụ thể hay hằng số cứng theo độ phân giải/FPS vào lõi (`detector.py`, `cleaner.py`, `ai_cleaner.py`, `vision_cleaner.py`).
4. **Bảo mật API Key:** Key và cấu hình riêng tư **chỉ lưu tại `%APPDATA%\VideoSubFinderModern\settings.json`** (`get_user_settings_path()`), không bao giờ ghi hay log vào repo Git.
5. **Tương thích đường dẫn Windows Unicode & Qt Offscreen:** Ghi ảnh dùng `cv2.imencode(".png", ...) + Path.write_bytes()` (tránh lỗi `cv2.imwrite` với dấu tiếng Việt trên Windows); test UI luôn hỗ trợ `QT_QPA_PLATFORM=offscreen`.

---

## 7. Hiệu Năng Đo Thực Tế & Điểm Nghẽn Hiện Tại (Cơ Hội Tối Ưu)

Số liệu đo thực tế trên video test 25 FPS (19 phút 40 giây, `29.525 frames`, `168` câu chuẩn, GPU DirectML bật, `KMeans=False`):
- **Độ chính xác định vị biên (`detector`):**
  - Detector Recall: **`168 / 168` (`100.0%`)** ở cả `8 FPS` và `15 FPS` (`0` câu rớt ở detector, giữ `7/7` câu 2 dòng nguyên vẹn).
  - Sai số biên so với chuẩn trên toàn tập (`15 FPS`, `n=164` khớp): **`|dS|` median = `0 ms`, P95 = `0 ms`, `99.4% <= 40 ms`, `max = 160 ms`**; **`|dE|` median = `1 ms`, P95 = `1 ms`, `98.2% <= 40 ms`, `99.4% <= 120 ms`**.
  - Recall sau OCR: **`166/168` (`98.81%`)** ở 8 FPS và **`164/168` (`97.62%`)** ở 15 FPS (toàn bộ `2–4` câu rớt xảy ra ở DBNet/OCR thô trả rỗng `""` dù `detector` đã cắt đúng mốc `0 ms`).
- **Tốc độ & Nút thắt hiệu năng (đo trên đoạn thoại dày 60 giây = `1.500` frame @ `15 FPS`):**
  - Tổng chạy toàn tập 19p40s: **`~914–940 giây` (~15.5 phút, ~`31–32 video-FPS`)**. (Với phim 30 phút 800 dòng thoại dày, ước tính thực tế khoảng ~20–25 phút tắt KMeans / ~28–38 phút bật KMeans).
  - Trên đoạn 60 giây (`31.08s` với `KMeans=False`, `43.42s` với `KMeans=True`):
    - **Decode + Ring Buffer + `anchor_mask` (`detector`):** chỉ tốn **`8.41s`** (`~27%` tổng thời gian, ~`178 video-FPS`).
    - **OCR + Fallback Raw<->KMeans (`pipeline` / `ocr_engine`):** tốn **`22.67s`** (`~73%` tổng thời gian khi tắt KMeans) và **`35.01s`** khi bật KMeans.
  - **Nguyên nhân nút thắt:** Để giữ Recall 100%, `unstable_checkpoint_ms=280ms` cắt nhiều segment ứng viên ở nền chuyển động/nhiễu (ví dụ `94 segments` cho `37` câu thật trong 1 phút, `2.130 segments` cho `168` câu cả tập), khiến DBNet phải chạy thừa hàng nghìn lượt và kích hoạt fallback OCR lần 2 quá nhiều.
  - **Hướng tối ưu gợi ý nếu phát triển tiếp:**
    1. Chống gọi OCR lặp giữa các segment liền kề có `anchor_mask` tương đồng cao ngay trước khi vào `recognize_crop` (giữ nguyên toàn bộ timestamp để gộp biên mà không phải chạy DBNet lặp).
    2. Lọc nhanh segment thuần nhiễu nền không có bất kỳ cụm nét chữ rõ (`_extract_anchor_mask is None` ở vùng phi văn bản) hoặc cứu trước 1 bước khi `OCR == ""` mà `anchor_mask` có độ tương phản cao (`#62/#67`).

---

## 8. Các Lệnh Vận Hành, Kiểm Thử & Chẩn Đoán

*(Môi trường Windows PowerShell 5.1 — dùng `;` thay cho `&&`)*

```powershell
# 1. Mở giao diện Desktop
d:\VideoSubFinder\.venv\Scripts\python.exe d:\VideoSubFinder\app.py
# Hoặc nhấp đúp: run_app.bat

# 2. Chạy chế độ dòng lệnh không giao diện
d:\VideoSubFinder\.venv\Scripts\python.exe d:\VideoSubFinder\app.py --cli -i "video.mp4" -o "out.srt" --lang vi --fps 15

# 3. Chạy toàn bộ test tự động (hiện tại: 58/58 passed)
d:\VideoSubFinder\.venv\Scripts\python.exe -m pytest d:\VideoSubFinder\tests -v

# 4. Chẩn đoán từng frame cho 1 đoạn video bị sót sub hoặc lệch timing bất kỳ
d:\VideoSubFinder\.venv\Scripts\python.exe d:\VideoSubFinder\scripts\diagnose_clip.py --video "video.mp4" --start 06:26 --end 06:32 --srt "ref.srt"
# Tùy chọn thêm: --roi 0.05,0.70,0.95,0.95 --sample-fps 15 --kmeans --no-ocr --skip-trace

# 5. Đóng gói bản chạy độc lập .exe (PyInstaller)
powershell -ExecutionPolicy Bypass -File d:\VideoSubFinder\scripts\build_exe.ps1
```

