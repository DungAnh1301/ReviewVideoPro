# REVIEWVIDEO PRO — TÀI LIỆU KIẾN TRÚC BỘ NÃO AI (SHOT-FIRST V3) & KẾ HOẠCH THIẾT KẾ GUI + EDIT FORM

> **Phiên bản lõi:** `v0.3.0` (Shot-First Zero-Flash + Unique-Per-Run Variant Engine)  
> **Trạng thái Giai đoạn 1 (Bộ não Content + Ghép hình 1:1):** Đã hoàn thiện & kiểm chứng thực tế trên **6 thể loại video khác nhau** (*Phim truyện sinh tồn Zombie 21p, Anime trinh thám Conan 1096, Nghệ thuật xăm hình không thoại, Chế tạo DIY xe đạp đĩa cưa, Highlight thể thao bóng đá, Thử thách giải trí tiếng Anh MrBeast*).  
> **Mục tiêu tài liệu:** Lưu chuẩn toàn bộ kiến trúc Bộ não hiện tại làm nền tảng cố định, đồng thời chốt thiết kế chi tiết cho **Giai đoạn 2: Xây dựng GUI Desktop + Tích hợp Edit theo Video Form / CapCut**.

---

## PHẦN I — KIẾN TRÚC TOÀN DIỆN BỘ NÃO AI & GHÉP HÌNH 1:1 (SHOT-FIRST V3)

### 1. Sơ đồ Luồng Xử Lý Hoàn Chỉnh

```mermaid
flowchart TD
    IN["INPUT: Link YouTube / File Local\n(1 video hoặc Hàng đợi nhiều video)"] --> ING["BƯỚC 0: Ingestion (Local - 0 token)\n• Tải 1080p strict (Deno + IPv4 + 16 luồng)\n• Tạo Proxy 360p siêu nhẹ\n• Lấy Sub YouTube / Sidecar / Whisper CUDA"]
    ING --> IDX["BƯỚC 1: Atomic ShotIndexer (Local - 0 token)\nreview_engine/shot_indexer.py\n• PySceneDetect AdaptiveDetector tách 100% cảnh thô S001..Sxxx\n• OpenCV lọc cảnh đen/tĩnh/vụn (<1.2s)\n• Gắn SRT vào từng Shot + Tự nhận diện chronological / non_linear\n• Xuất lưới ảnh 5×5 Full HD gắn nhãn [S014 | 01:48 | 4.6s]"]
    IDX --> P1["BƯỚC 2: Pass 1 — Visual Shot Tagger (CLI agy - flash-low)\nreview_engine/story_comprehension_engine.py\n• Đọc 5×5 Shot Sheets + shot_timeline.txt\n• Nhận diện thể loại, source_audio_type, Character Bible\n• Lọc unusable_shot_ids (logo, sponsor, credit)\n• Lưu cache dùng chung cho source gốc (comprehension_v3.json)"]
    P1 --> VAR["UNIQUE-PER-RUN VARIANT ENGINE\nreview_engine/pipeline.py\n• Tạo run_dir mới (runs/run_01, run_02...)\n• Đọc variant_history.json để CẤM lặp góc nhìn, tiêu đề, mở bài & shot cũ"]
    VAR --> P2["BƯỚC 3: Pass 2 — Editorial Strategist (CLI agy - flash-high)\nreview_engine/youtube_storyteller_ai.py\n• Tự sáng tạo góc nhìn (angle), cấu trúc dẫn dắt, persona riêng\n• Không dùng template rập khuôn giữa các video/chủ đề"]
    P2 --> P3["BƯỚC 4: Pass 3A & 3B — Micro-Beat Writer + Self-Critic (CLI agy - flash-low)\n• Viết văn nói đời thường theo Micro-Beats (16–28 từ ≈ 4–7s)\n• CHỌN TRỰC TIẾP shot_ids có thật (tuyến tính hoặc phi tuyến tính)\n• Snap thoại gốc tròn đầu–cuối câu theo source.srt\n• Pass 3B tự phản biện văn nói & đối chứng sự thật (bỏ qua nếu --fast-brain)"]
    P3 --> TTS["BƯỚC 5: Beat Voice Engine (CapCut TTS 4 luồng / Edge-TTS - 0 token)\ncore/voice_engine.py\n• Render từng Beat -> đo chính xác độ dài giây thực\n• Tự retry khi gặp ExceededQPSQuota / lỗi mạng"]
    TTS --> EDIT["BƯỚC 6: Zero-Flash Atomic Shot Assembler (Local FFmpeg GPU - 0 token)\nreview_engine/beat_locked_editor.py\n• Chỉ cắt trong biên Atomic Shot [start+0.04s .. end-0.04s] -> 0% nháy kép\n• Pause-Aligned Cut: chuyển cảnh đúng khe nghỉ giữa 2 câu nói (silencedetect)\n• Xoay vị trí cắt theo Variant (đầu / cuối / giữa shot dài)\n• Render GPU NVENC/QSV/AMF + Master -14 LUFS"]
    EDIT --> OUT["OUTPUT: output/<Title>_<Form>_v{N}.mp4 + .srt"]
```

---

### 2. Bản đồ Module Lõi Đã Xây Dựng

| Module | Vai trò chính | Token CLI | Trạng thái |
| :--- | :--- | :---: | :---: |
| [core/config_manager.py](file:///e:/reviewVideo/core/config_manager.py) | Quản lý `config.json` (atomic write) & thư mục chuẩn `data/`, `temp/`, `output/`, `forms/`. | 0 | Hoàn thiện |
| [core/voice_engine.py](file:///e:/reviewVideo/core/voice_engine.py) | Danh mục & chọn giọng **CapCut TTS + Edge-TTS**, render song song 4 luồng theo Beat, tự retry, Whisper CUDA DLL loader, xuất `.srt` chính xác. | 0 | Hoàn thiện |
| [review_engine/shot_indexer.py](file:///e:/reviewVideo/review_engine/shot_indexer.py) | Tách 100% Atomic Shots (`S001..Sxxx`), lọc đen/tĩnh bằng OpenCV, tự phát hiện video không tiếng (`non_linear`), xuất lưới 5×5 Full HD. | 0 | Hoàn thiện |
| [review_engine/llm_client.py](file:///e:/reviewVideo/review_engine/llm_client.py) | Giao tiếp `agy` CLI (hỗ trợ gửi trực tiếp `shot_sheets/`), phân tầng model `high`/`low`, fallback Gemini/OpenAI REST. | — | Hoàn thiện |
| [review_engine/story_comprehension_engine.py](file:///e:/reviewVideo/review_engine/story_comprehension_engine.py) | **Pass 1:** Gắn nhãn kho nhóm cảnh bằng `shot_ids`, nhận diện thể loại, `source_audio_type`, Character Bible, `unusable_shot_ids`. | `flash-low` (1 lần, cache theo source) | Hoàn thiện |
| [review_engine/youtube_storyteller_ai.py](file:///e:/reviewVideo/review_engine/youtube_storyteller_ai.py) | **Pass 2 + 3A + 3B:** Sáng tạo góc nhìn riêng, viết Micro-Beats gắn `shot_ids`, hỗ trợ cả tuyến tính & phi tuyến tính, snap thoại gốc tròn câu, tích hợp `variant_history`. | `flash-high` (Pass 2) + `flash-low` (3A, 3B) | Hoàn thiện |
| [review_engine/beat_locked_editor.py](file:///e:/reviewVideo/review_engine/beat_locked_editor.py) | Ghép Atomic Shots 1:1, **Pause-Aligned Cut** (chuyển cảnh đúng khe nghỉ giọng đọc), Zero-Flash Cut, xoay lát cắt theo Variant, render GPU NVENC/QSV/AMF. | 0 | Hoàn thiện |
| [review_engine/form_manager.py](file:///e:/reviewVideo/review_engine/form_manager.py) | Quản lý Form đa cấu hình JSON + Import mẫu trực tiếp từ CapCut PC (`draft_content.json`). | 0 | Nền tảng sẵn sàng cho GĐ 2 |
| [review_engine/pipeline.py](file:///e:/reviewVideo/review_engine/pipeline.py) & [cli.py](file:///e:/reviewVideo/cli.py) | Điều phối toàn trình, Unique-Per-Run Variant Engine, Hàng đợi tự động (`queue add/list/run/clear`). | — | Hoàn thiện |

---

### 3. Định mức Gọi CLI (`agy`), Model & Token Thực Tế

- **Lần chạy đầu tiên của 1 video (chưa có cache):** **4 lần gọi CLI** *(Pass 1 `low` + Pass 2 `high` + Pass 3A `low` + Pass 3B `low`)* → ~50k–100k tokens, tổng thời gian thực tế **3.5 – 6 phút** (tùy độ dài video).
- **Lần chạy thứ 2, 3, N của cùng video đó (Variant mới hoàn toàn):** Chỉ **3 lần gọi CLI** *(Pass 2 + 3A + 3B; bỏ qua tải video, Whisper, ShotIndexer và Pass 1)* → tiết kiệm ~50% token & thời gian (~2–3 phút/bản mới).
- **Chế độ nhanh `--fast-brain`:** Gộp Pass 3B, giảm thêm 1 lần gọi CLI (~30% token).

### 4. Điểm cần mài thêm cho nhánh Thể thao / Highlight (sẽ gán thành Preset trên GUI)
Qua kết quả test 6 video, nhánh **Thể thao / Highlight** (`0latDcNKMqA`) có nhịp nhanh đặc thù nên cần bổ sung 1 chế độ riêng trên GUI:
- **Preset nhịp Thể thao / Hành động nhanh (`Fast-Paced Highlight`):**
  - Mặc định bật `--mode non_linear` (hoặc sắp xếp theo độ mãn nhãn tăng dần).
  - Rút ngắn độ dài Micro-Beat (12–20 từ ≈ 3–4.5s) để nhịp bình luận dồn dập theo cú sút.
  - Giữ lại **âm thanh sân vận động / tiếng hò reo gốc** ở mức nền (`-14dB`) hoặc chèn 2–3s tiếng bình luận viên/khán đài bùng nổ ngay khoảnh khắc bóng vào lưới.

---

## PHẦN II — KẾ HOẠCH THIẾT KẾ GUI & TÍCH HỢP EDIT THEO FORM (GIAI ĐOẠN 2)

### 1. Kiến trúc Giao diện Desktop (PySide6 — 100% Thống Nhất)
Sử dụng **PySide6** làm giao diện chính (`app_gui.py` / `main.py`) để đồng bộ giao diện Dark Modern với **3 Studio PySide6 đã có sẵn trong `studios/`** (`capcut_color_studio.py`, `crop_blur_studio.py`, `title_sub_studio.py`), không trộn lẫn Tkinter cũ.

#### Bố cục 3 cột trực quan (gọn, không rối mắt):
- **Cột Trái (28%) — Nguồn & Hàng Đợi Tự Động:**
  - Ô dán 1 hoặc nhiều link YouTube / nút chọn file phim local (`.mp4`, `.mkv`...).
  - Danh sách Hàng đợi (Queue) hiển thị trạng thái từng video (`Chờ / Đang chạy / Xong / Lỗi`), Form đang gán, Giọng đọc đang gán, nút **Thêm vào hàng đợi**, **Chạy 1 lèo**, **Dừng**, **Mở thư mục Output**.
- **Cột Giữa (38%) — Cấu Hình Bộ Não AI, Hook & Âm Thanh Gốc:**
  - Nơi tinh chỉnh toàn bộ "chất nội dung & âm thanh" (chi tiết từng tùy chọn ở mục 2 bên dưới).
- **Cột Phải (34%) — Video Form (Edit), 3 Studio Trực Quan & Log Trực Tiếp:**
  - Chọn Form cấu hình + nút **Import mẫu CapCut (`draft_content.json`)** + nút **Lưu thành Form mới**.
  - 3 nút mở trực tiếp: **Studio Màu CapCut**, **Studio Crop & Blur Mask**, **Studio Title & Phụ đề**.
  - Khung **Log tiến trình trực tiếp** + thanh tiến độ từng bước (`Tải → Tách Shot → Bộ não AI → Giọng đọc → Render GPU`).

---

### 2. Danh sách Đầy Đủ Các Tùy Chọn Đưa Lên GUI

#### A. Nhóm 1 — Hook Mở Đầu & Âm Thanh Gốc (Trọng tâm điều khiển nhịp video)
> *Đây là nhóm tùy chọn quan trọng giúp video giữ chân người xem tốt như các video đầu (Cold Open Hook + chèn tiếng gốc linh hoạt), không bị cứng nhắc.*

| Tùy chọn trên GUI | Các giá trị lựa chọn | Cách hoạt động trong Engine |
| :--- | :--- | :--- |
| **Chế độ Hook đầu video** | 1. **Tắt** *(vào thẳng Beat 1)*<br>2. **Hook Tiếng Gốc (Cold Open 3–8s)** *(mặc định khuyến nghị cho phim/thử thách)*<br>3. **Hook Giọng Review + Cảnh Cao Trào** | Nếu chọn **Hook Tiếng Gốc**: tự trích đoạn cao trào đắt nhất (`hook_shot_ids` + snap tròn câu) giữ **100% hình & âm thanh gốc** phát 3–8s mở màn (kèm tùy chọn SFX Whoosh chuyển cảnh) rồi mới vào giọng review chính! |
| **Chế độ Âm thanh gốc trong thân video** | 1. **Tắt (100% giọng đọc AI)**<br>2. **Chèn câu đắt giá (Smart Inserts: 1–4 đoạn)**<br>3. **Giữ nửa tiếng gốc (Hybrid 50/50)**<br>4. **Giữ tiếng nền gốc nhẹ xuyên suốt (Ambient Bed)** | • **Smart Inserts:** Giữ nguyên tiếng gốc 2–6s tại các câu thoại/khoảnh khắc đắt (luôn snap tròn câu theo SRT).<br>• **Hybrid 50/50:** Xen kẽ 1 nhịp giọng review ↔ 1 nhịp cảnh + tiếng gốc trọn câu (phù hợp review phim chiếu rạp, hài, drama).<br>• **Ambient Bed:** Giữ tiếng gốc nền (tiếng sân vận động, tiếng động cơ, tiếng hành động) hạ nhỏ `-16dB` đến `-22dB` dưới giọng đọc. |
| **Thanh trượt Số đoạn chèn / Độ dài Hook** | Hook: `3s – 10s` \| Số đoạn chèn: `0 – 8 đoạn` | Truyền trực tiếp vào `max_original_inserts` và `hook_duration_sec`. |
| **Thanh trượt Âm lượng gốc & Nhạc nền BGM** | Tiếng gốc nền: `-30dB .. 0dB` \| BGM: `-28dB .. -12dB` + Công tắc **Auto-Ducking** | Tự động hạ nhạc nền/tiếng gốc khi giọng review cất lên và đẩy lên nhẹ ở khoảng nghỉ. |

#### B. Nhóm 2 — Bộ Não AI & Nội Dung
| Tùy chọn trên GUI | Các giá trị lựa chọn | Ghi chú |
| :--- | :--- | :--- |
| **Chế độ dẫn chuyện** | `Tự động (Auto)` / `Tuyến tính (Phim & Câu chuyện)` / `Phi tuyến tính (Highlight & Video không tiếng)` | Tương ứng `--mode auto / chronological / non_linear`. |
| **Phong cách nhịp cắt (Pacing Preset)** | `Điện ảnh (Chậm rãi 4–7s)` / `YouTube Review Chuẩn (3–5.5s)` / `Thể thao & Highlight (Nhanh 2–3.5s)` | Giải quyết luôn độ mượt cho video thể thao/hành động nhanh. |
| **Thời lượng video mục tiêu** | Nhập giây hoặc chọn nhanh: `60s (Short)` / `180s (3p)` / `300s (5p)` / `600s (10p)` | Tự động tính số từ mục tiêu & số Micro-Beats. |
| **Góc nhìn riêng (Tùy chọn)** | Ô nhập text *(bỏ trống = AI tự sáng tạo)* | Truyền vào `--angle`. |
| **Chế độ sinh bản mới (Variant)** | `[x] Mỗi lần chạy tự tạo 1 clip khác hẳn (Khác kịch bản + Khác góc cắt)`<br>`[ ] Giữ nguyên kịch bản gần nhất (chỉ đổi giọng / đổi Form)` | Hỗ trợ cả làm nhiều kênh lẫn tinh chỉnh lại Form cho cùng 1 kịch bản. |
| **Chế độ tiết kiệm Quota** | `[ ] Fast Brain (3 lần gọi CLI — bỏ qua bước Self-Critic)` | Tiện khi chạy hàng đợi số lượng lớn. |
| **Nút "Chỉ chạy Bộ não (Xem/Sửa kịch bản)"** | Mở bảng xem/chỉnh trực tiếp từng Beat trước khi bấm Render *(tùy chọn cho ai muốn duyệt tay)* | Cho phép vừa chạy tự động 1 lèo, vừa có nút can thiệp sâu khi cần. |

#### C. Nhóm 3 — Giọng Đọc (Voice)
| Tùy chọn trên GUI | Chi tiết |
| :--- | :--- |
| **Nhà cung cấp giọng** | `CapCut TTS` / `Edge-TTS` |
| **Ô tìm kiếm & Chọn giọng** | Dropdown có lọc nhanh theo ngôn ngữ/tên (VD: `Review Phim`, `Nam Minh`, `Nhỏ Ngọt Ngào`...). |
| **Nút Nghe thử giọng (`▶ Nghe thử`)** | Đọc 1 câu mẫu ngắn trực tiếp trên GUI để chọn giọng ưng ý trước khi render. |
| **Tốc độ đọc (`Rate`)** | Thanh trượt `0.85x – 1.40x` (mặc định `1.05x`). |

#### D. Nhóm 4 — Video Form & 3 Studio Edit Trực Quan (Giai đoạn 2B)
| Tùy chọn trên GUI | Chi tiết |
| :--- | :--- |
| **Bộ quản lý Form** | Chọn Form (`youtube_16x9_review`, `short_9x16_capcut`, `basic_preview_16x9`...) + **Import mẫu CapCut (`draft_content.json`)** + **Lưu Form mới / Nhân bản / Xóa**. |
| **Tỉ lệ & Bố cục khung hình** | `16:9 (1920×1080)` / `9:16 (1080×1920)` / `4:5 (1080×1350)` / `1:1 (1080×1080)` + Fit mode (`cover` / `blur_bg` / `contain`). |
| **Mở 3 Studio PySide6 trực quan** | 1. **Color Studio** ([studios/capcut_color_studio.py](file:///e:/reviewVideo/studios/capcut_color_studio.py)): chỉnh 15 thông số màu CapCut + 3D LUT + xem thử 6s.<br>2. **Crop & Blur Studio** ([studios/crop_blur_studio.py](file:///e:/reviewVideo/studios/crop_blur_studio.py)): kéo thả khung cắt & vùng làm mờ che logo/sub cũ.<br>3. **Title & Sub Studio** ([studios/title_sub_studio.py](file:///e:/reviewVideo/studios/title_sub_studio.py)): nâng cấp hỗ trợ preview cả **16:9 & 9:16**, chỉnh font, màu ASS BGR, vị trí Safe Zone, bật/tắt Burn Sub & xuất `.srt` rời. |
| **Chống Content ID YouTube** | Công tắc bật/tắt: Zoom vi mô (`1.03–1.06x`), Tốc độ vi mô (`1.02–1.06x`), Lật khung hình chọn lọc (`0–35%`), Chuẩn hóa âm thanh `-14 LUFS`. |

---

### 3. Lộ Trình Triển Khai Giai Đoạn 2 (Theo Thứ Tự Ưu Tiên)

1. **Bước 2.1 — Nâng cấp Engine hỗ trợ Hook Tiếng Gốc & Chế độ Âm thanh gốc đa mức (`Cold Open Hook`, `Hybrid 50/50`, `Ambient Bed`, `Fast-Paced Sports`):**
   - Cập nhật `review_engine/youtube_storyteller_ai.py`, `review_engine/beat_locked_editor.py` và `review_engine/form_manager.py` để lưu đủ các thông số Hook & Audio Mode vào Form JSON.
2. **Bước 2.2 — Xây dựng GUI Chính PySide6 (`app_gui.py` + `Chay_App.bat`):**
   - Dựng giao diện 3 cột đầy đủ các nhóm tùy chọn trên (Nguồn & Hàng đợi + Bộ não AI/Hook/Âm thanh gốc + Giọng đọc có Nghe thử + Form Manager + Log trực tiếp đa luồng không đơ UI).
3. **Bước 2.3 — Nối & Nâng cấp 3 Studio PySide6 (`studios/`) vào Form:**
   - Chỉnh [studios/title_sub_studio.py](file:///e:/reviewVideo/studios/title_sub_studio.py) hỗ trợ chuyển đổi khung preview `16:9 ↔ 9:16 ↔ 4:5`.
   - Kết nối cả 3 Studio để khi bấm **Lưu** trong Studio là tự động ghi thẳng thông số vào Form JSON đang chọn và áp dụng ngay khi render!
4. **Bước 2.4 — Hoàn thiện Import Mẫu CapCut & Đóng gói chạy 1-click:**
   - Kiểm thử import thực tế từ 1 dự án CapCut PC thật (`draft_content.json`), kiểm thử chạy hàng đợi nhiều video trên GUI.
