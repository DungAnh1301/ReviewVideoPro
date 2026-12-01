# THIẾT KẾ CHI TIẾT GIAO DIỆN DESKTOP (GUI — PYSIDE6) & 2 CHẾ ĐỘ XUẤT EDIT

> **Định hướng thiết kế:** Gọn — Thực chiến — Không rườm rà.  
> - **Nguồn vào linh hoạt:** Hỗ trợ kéo thả file video có sẵn (tải từ tool ngoài) HOẶC dán link YouTube (có tùy chọn nạp Cookie Firefox / file `cookies.txt` dùng chung engine `DownloaderProcessor`).  
> - **Hai chế độ đầu ra rõ ràng:**  
>   1. **Chế độ 1 — Render Thành Phẩm Theo Form/Config** (tự động xuất MP4 hoàn chỉnh kèm màu, khung hình, sub, BGM, chống Content ID).  
>   2. **Chế độ 2 — Xuất Dự Án Sang CapCut PC (`Export to CapCut Draft`)** (tự tạo project CapCut đặt thẳng vào thư mục `CapCut Drafts`, mở CapCut lên là có sẵn Track Video + Track Audio/Voice + Track Text phụ đề để bạn tự tinh chỉnh thêm theo ý!).

---

## 1. Bố Cục Tổng Thể Cửa Sổ Chính (`app_gui.py` — PySide6 Dark Theme)

Kích thước chuẩn: `1380 × 820` (tối ưu màn hình Full HD, tự co giãn), chia làm **Thanh trên cùng + 3 Cột chính + Thanh trạng thái đáy**:

```text
+---------------------------------------------------------------------------------------------------+
|  [ReviewVideo Pro]   (Tab: Sản Xuất & Hàng Đợi)  (Tab: Quản Lý Form)  (Tab: Cài Đặt & Cookie)     |
|                                                         [GPU: NVENC Sẵn sàng]  [agy CLI: OK]      |
+-----------------------------+-----------------------------------+---------------------------------+
| CỘT 1: NGUỒN & HÀNG ĐỢI     | CỘT 2: BỘ NÃO AI & ÂM THANH       | CỘT 3: ĐẦU RA & EDIT            |
| (28% chiều rộng)            | (38% chiều rộng)                  | (34% chiều rộng)                |
|                             |                                   |                                 |
| [Nhập Nguồn Video]          | [1. Bộ Não Viết Nội Dung]         | [Chế Độ Xuất Video]             |
|  - Ô dán 1 hoặc nhiều link  |  - Chế độ: Auto / Tuyến tính /    |  (o) Render theo Form/Config    |
|  - [+ Chọn File Video Local]|    Phi tuyến tính (Không tiếng)   |  ( ) Bắn sang CapCut PC Draft   |
|  - [x] Dùng Cookie Firefox  |  - Nhịp cắt: Điện ảnh / Review /  |                                 |
|                             |    Thể thao nhanh                 |  --- Nếu chọn Render Form ---   |
| [+ Thêm vào Hàng Đợi]       |  - Thời lượng: [180] giây         |  Form: [youtube_16x9_review v]  |
| [▶ Chạy Ngay 1 Video]       |  - Góc nhìn riêng: [tùy chọn...]  |  [Import CapCut] [Lưu Form mới] |
|                             |  - [x] Mỗi lần chạy = 1 bản khác  |  [🎨 Studio Màu CapCut]         |
| [Danh Sách Hàng Đợi]        |  - [ ] Fast-Brain (3 lần CLI)     |  [✂️ Studio Crop & Blur Mask]   |
|  1. [Xong] Conan_1096.mp4   |                                   |  [🔤 Studio Title & Phụ Đề]     |
|  2. [Đang chạy] Lambo...    | [2. Hook & Âm Thanh Gốc]          |                                 |
|  3. [Chờ] DIY_Xe_Dap...     |  - Hook đầu: Tắt / Tiếng gốc 5s / |  --- Nếu chọn Bắn CapCut ---    |
|                             |    Hook giọng AI                  |  Thư mục Draft: [C:\...\draft]  |
|  [▶ Chạy Hàng Đợi] [■ Dừng] |  - Tiếng gốc thân video:          |  Kiểu bắn:                      |
|  [Xóa] [Mở Thư Mục Output]  |    ( ) Tắt (100% giọng AI)        |  (o) Tách Video + Voice + Sub   |
|                             |    (o) Chèn câu đắt (1-4 đoạn)    |  ( ) 1 Video ghép sẵn + Sub     |
|                             |    ( ) Giữ 50/50 xen kẽ tiếng gốc |  [Mở CapCut PC sau khi xong]    |
|                             |    ( ) Giữ tiếng nền gốc (-18dB)  |                                 |
|                             |                                   | [Log Tiến Trình Trực Tiếp]      |
|                             | [3. Giọng Đọc (TTS)]              |  [12:40] Đã tách 237 Atomic Shot|
|                             |  - Provider: [CapCut] / [Edge]    |  [12:41] Pass 2: Góc nhìn mới...|
|                             |  - Giọng: [Tìm kiếm...        v]  |  [12:43] Render GPU NVENC...    |
|                             |  - Tốc độ: [===o===] 1.05x        |  [===========>        ] 68%     |
|                             |  - [▶ Nghe thử giọng]             |                                 |
+-----------------------------+-----------------------------------+---------------------------------+
```

---

## 2. Chi Tiết Chức Năng Từng Khu Vực Trên GUI

### Khu vực 1 — Nhập Nguồn & Hàng Đợi (Cột Trái)
1. **Nguồn đa dạng (nhẹ nhàng, không phụ thuộc 1 cách tải):**
   - **Kéo thả / Chọn File Local (`.mp4`, `.mkv`, `.mov`, `.webm`):** Phù hợp khi bạn đã tải phim bằng tool tải riêng ở ngoài. Tự động tìm phụ đề `.srt` đi kèm cùng tên nếu có.
   - **Dán 1 hoặc nhiều Link YouTube (mỗi dòng 1 link):** Tái sử dụng `DownloaderProcessor` (16 luồng 1080p + Deno JS + IPv4).
   - **Tích hợp Cookie Firefox / File Cookie:**
     - Checkbox `[x] Tự lấy Cookie từ Firefox` (hoặc chọn file `cookies.txt` ở Tab Cài Đặt) để vượt các video giới hạn tuổi/bot mà không cần thao tác tay.
2. **Hàng đợi tự động (`JobQueue`):**
   - Mỗi dòng trong hàng đợi lưu riêng snapshot cấu hình tại thời điểm bấm **Thêm** (video 1 có thể Render Form 16:9, video 2 có thể Bắn sang CapCut PC, video 3 dùng Form 9:16 Shorts).
   - Cho phép bấm chuột phải: *Sửa cấu hình dòng này / Lên / Xuống / Xóa / Mở thư mục job / Mở file MP4*.

---

### Khu vực 2 — Bộ Não AI, Hook & Âm Thanh Gốc (Cột Giữa)
1. **Cấu hình Bộ Não AI:**
   - **Chế độ dẫn chuyện:** `Tự động (Auto)` | `Tuyến tính (Phim/Câu chuyện)` | `Phi tuyến tính (Video không tiếng / Highlight)`.
   - **Nhịp cắt (Pacing Preset):**
     - `Điện ảnh (4–7s/shot)`: mượt, chậm rãi cho phim cảm xúc/tài liệu.
     - `YouTube Review Chuẩn (3–5.5s/shot)`: cân bằng cho đa số video.
     - `Thể thao & Highlight (2–3.5s/shot)`: dồn dập cho bóng đá, hành động, thử thách.
   - **Thời lượng mục tiêu:** Nút chọn nhanh `60s` / `150s` / `210s` / `300s` / `600s` hoặc nhập số tùy ý.
   - **Góc nhìn riêng (`Angle Hint`):** Bỏ trống để AI tự sáng tạo, hoặc nhập 1 câu chỉ đạo (VD: *"Review theo hướng hài hước châm biếm"*).
   - **2 Công tắc quan trọng:**
     - `[x] Tự tạo bản khác biệt mỗi lần chạy (Unique Variant)`: gửi cùng 1 clip 2 lần ra 2 clip khác hẳn nhau cả nội dung lẫn lát cắt.
     - `[ ] Chế độ nhanh Fast-Brain (3 lần gọi CLI)`: bỏ bước Self-Critic khi cần chạy nhanh số lượng lớn.
   - **Nút phụ `[👁 Xem / Sửa Kịch Bản Trước Khi Render]`:** Tùy chọn cho phép dừng sau bước Bộ não AI để đọc/chỉnh nhanh kịch bản từng Beat nếu muốn; mặc định để chạy tự động 1 lèo.

2. **Hook Mở Đầu & Âm Thanh Gốc:**
   - **Hook đầu video:**
     - `Tắt` (vào thẳng Beat 1).
     - `Hook Tiếng Gốc (Cold Open)` + chọn độ dài `3–8 giây`: tự trích cảnh cao trào nhất giữ **100% tiếng gốc tròn câu** mở đầu rồi mới vào giọng review.
     - `Hook Giọng Review + Cảnh Cao Trào`: nhá hàng 1 câu dẫn kịch tính ở giây đầu.
   - **Âm thanh gốc trong thân video:**
     - `Tắt (100% giọng đọc AI)`
     - `Chèn câu đắt giá (Smart Inserts)` + chọn tối đa `1–6 đoạn` (luôn snap tròn câu theo SRT).
     - `Giữ nửa tiếng gốc (Hybrid 50/50)`: xen kẽ 1 nhịp review ↔ 1 nhịp cảnh + tiếng gốc trọn câu (rất hợp phim điện ảnh, hài, drama).
     - `Giữ tiếng nền gốc nhẹ (Ambient Bed)` + thanh trượt âm lượng `-26dB .. -12dB` (rất hợp thể thao giữ tiếng sân vận động, xe cộ, hành động).

3. **Giọng Đọc (TTS):**
   - Chọn `CapCut TTS` hoặc `Edge-TTS`, ô tìm kiếm lọc nhanh theo tên (VD: `Review Phim`, `Nhỏ Ngọt Ngào`, `Nam Minh`), thanh trượt tốc độ `0.85x – 1.40x`, và nút **`▶ Nghe thử`** phát trực tiếp 1 câu mẫu.

---

### Khu vực 3 — Hai Chế Độ Xuất Đầu Ra (Cột Phải)

#### Chế độ 1: Render Thành Phẩm Theo Form / Config (Tự động 100%)
- Chọn Form JSON có sẵn (`youtube_16x9_review`, `short_9x16_capcut`, `basic_preview_16x9`...).
- Nút **`Import mẫu từ CapCut PC`**: đọc thẳng `draft_content.json` mẫu của bạn thành Form mới.
- **3 nút mở trực tiếp 3 Studio PySide6 đã có trong `studios/`:**
  1. **🎨 CapCut Color Studio** ([capcut_color_studio.py](file:///e:/reviewVideo/studios/capcut_color_studio.py)) — chỉnh 15 thông số màu + LUT + xem thử 6s → Lưu thẳng vào Form.
  2. **✂️ Crop & Blur Mask Studio** ([crop_blur_studio.py](file:///e:/reviewVideo/studios/crop_blur_studio.py)) — kéo thả khung cắt & vùng mờ che logo/sub gốc → Lưu thẳng vào Form.
  3. **🔤 Title & Sub Studio** ([title_sub_studio.py](file:///e:/reviewVideo/studios/title_sub_studio.py)) — nâng cấp hỗ trợ preview cả **16:9 & 9:16**, chỉnh font/màu/Safe Zone, bật/tắt Burn Sub & xuất `.srt` rời.
- Công tắc nhanh **Chống Content ID** (Zoom vi mô, Lật chọn lọc, BGM Auto-Ducking, `-14 LUFS`).

#### Chế độ 2: Bắn Dự Án Sang CapCut PC (`Export to CapCut Draft`)
> *Giải quyết đúng nhu cầu: để Bộ não AI lo phần khó nhất (viết nội dung hay + lắp giọng + cắt ghép khớp hình 1:1), còn phần trang trí/màu/hiệu ứng/chữ bạn mở thẳng CapCut PC chỉnh theo gu riêng trong 2 phút!*

- **Module mới sẽ xây:** `review_engine/capcut_draft_exporter.py`
- **Cách hoạt động:**
  1. Tự dò thư mục dự án CapCut PC mặc định (`%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft\`, cho phép đổi đường dẫn trên GUI).
  2. Tạo 1 thư mục dự án mới tên `<Tiêu_Đề_Video>_v1/` bên trong `com.lveditor.draft/`, tự sinh đủ bộ file chuẩn CapCut PC (`draft_content.json`, `draft_meta_info.json`, `draft_agency_config.json`, `draft_virtual_store.json`) và copy tài nguyên sạch vào thư mục `Resources/` của dự án đó (để xóa `temp/` cũng không bị mất media trên CapCut!).
  3. **2 kiểu bắn sang CapCut cho bạn chọn:**
     - **Kiểu A — Đa Track Tách Rời (Khuyên dùng):**
       - **Track Video:** Các đoạn clip từng Beat đã cắt sạch Atomic Shot (ghép liền trên timeline CapCut để bạn dễ thêm transition/zoom/hiệu ứng ngay giữa các Beat!).
       - **Track Audio 1 (Giọng đọc):** File âm thanh giọng đọc CapCut khớp 1:1 từng Beat (nằm tách riêng để bạn dễ đổi âm lượng/thêm nhạc nền CapCut).
       - **Track Audio 2 (Tiếng gốc — nếu bật Hook/Insert):** Các đoạn thoại gốc/Hook tách riêng rõ ràng.
       - **Track Text (Phụ đề):** Toàn bộ câu phụ đề đã bắn sẵn thành từng thanh Text CapCut khớp thời gian → trên CapCut chỉ cần `Ctrl+A` chọn toàn bộ Text rồi 1-click áp Template chữ/Animation của CapCut!
     - **Kiểu B — Gọn Nhẹ (1 Video ghép sẵn + Track Text):**
       - Bắn 1 file MP4 cơ bản (đã ghép hình + giọng 1:1 như bản test hiện tại) lên Track Video + Track Text phụ đề rời để bạn chỉ việc áp Filter màu, khung hình, nhạc nền, chữ rồi Export.

---

### Khu vực 4 — Tab Cài Đặt & Quản Lý Form (2 Tab phụ gọn gàng)
- **Tab 2 — Quản Lý Form:** Xem bảng tất cả Form đang có, nhân bản, đổi tên, xóa, import/export file JSON để chia sẻ Form giữa nhiều máy.
- **Tab 3 — Cài Đặt Hệ Thống:**
  - Chọn AI Backend (`Antigravity CLI agy` mặc định / Gemini API / OpenAI API), nút kiểm tra trạng thái đăng nhập `agy`.
  - Chọn nguồn Cookie YouTube (`Firefox tự động` / `File cookies.txt` / `Tắt`).
  - Đường dẫn thư mục `Output`, thư mục `CapCut Drafts`, model Whisper (`small` / `medium`), dọn `temp/` tự động.

---

## 3. Lộ Trình Thực Hiện Giai Đoạn 2 (4 Bước Rõ Ràng)

| Bước | Hạng mục triển khai | Sản phẩm bàn giao |
| :---: | :--- | :--- |
| **2.1** | Nâng cấp Engine: **Cold Open Hook tiếng gốc**, **Hybrid 50/50**, **Ambient Bed**, **Pacing Preset (Thể thao/Điện ảnh)** | Cập nhật `youtube_storyteller_ai.py`, `beat_locked_editor.py`, `form_manager.py`, `pipeline.py` |
| **2.2** | Xây dựng **`review_engine/capcut_draft_exporter.py`** | Bắn trực tiếp dự án đa track (Video + Voice + Tiếng gốc + Text phụ đề) vào thư mục `CapCut Drafts` và mở kiểm chứng trên CapCut PC |
| **2.3** | Xây dựng **GUI Chính PySide6 (`app_gui.py` + `Chay_App.bat`)** | Giao diện 3 cột đầy đủ: Nguồn (Local + YouTube + Cookie Firefox), Hàng đợi, Bộ não AI, Hook/Tiếng gốc, Giọng đọc (có Nghe thử), 2 Chế độ Xuất (Render Form & Bắn CapCut), Log trực tiếp |
| **2.4** | Kết nối & Nâng cấp **3 Studio PySide6 (`studios/`)** | Nối Color Studio, Crop/Blur Studio, Title/Sub Studio (hỗ trợ cả 16:9 & 9:16) lưu trực tiếp vào Form JSON |
