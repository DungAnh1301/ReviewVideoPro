# ReviewVideo Pro (`E:\reviewVideo`)

Tool chuyên biệt cho **Review Phim / Review Video / Review Câu Chuyện chuẩn YouTube**, kế thừa toàn bộ nền tảng kỹ thuật thực chiến từ `Video Summarizer Pro` (`v1.3.144`).

## Cấu trúc thư mục

- `VIDEO_SUMMARIZER_PRO_HANDBOOK.md` — Sổ tay kỹ thuật đầy đủ kiến trúc & bản vá từ dự án gốc (để AI tra cứu nhanh).
- `core/` — Các module lõi đã kiểm chứng thực tế:
  - `hardware_manager.py` (GPU NVENC/QSV/AMF auto-fallback)
  - `downloader_processor.py` (YouTube 1080p strict + Deno JS + IPv4 + Cookie + 360p/240p AI proxy)
  - `local_source_processor.py` (đọc phim local `.mp4`/`.mkv` + sub nhúng/sidecar/Whisper CUDA)
  - `antigravity_processor.py` (Antigravity CLI local)
  - `scene_mapper.py`, `broll_semantic.py`, `youtube_heatmap.py`
  - `font_manager.py`, `capcut_filters.py`, `audio_master_engine.py`, `visual_editor_engine.py`, `packaging_typographer_engine.py`
  - `batch_queue.py`, `market_profiles.py`, `update_manager.py`, `updater.py`
- `review_engine/` — Lõi mới chuyên cho Review Phim / Câu Chuyện chuẩn YouTube:
  - `story_comprehension_engine.py` *(sắp xây dựng)*: Xem & hiểu phim dài theo hồi/chương + Character Bible.
  - `youtube_storyteller_ai.py` *(sắp xây dựng)*: Biên kịch Review giữ chân người xem (Cold Open Hook, 3-Act Structure, Original Dialogue Inserts, Beat-to-Timestamp).
  - `beat_locked_editor.py` *(sắp xây dựng)*: Dựng hình 16:9 (1920x1080) khớp lời kể 1:1 theo từng Beat + chống Content ID YouTube + BGM auto-ducking.
- `studios/` — 3 Studio tương tác PySide6 (`capcut_color_studio.py`, `crop_blur_studio.py`, `title_sub_studio.py`).
- `vendor/capcut_tts/` — Thư viện giọng đọc CapCut TTS.
- `system_data/js_engine/` & `bin/` — Binary phụ trợ (`deno.exe`, `ffmpeg`).
- `luts/` — 3D LUT màu (`red_to_gray.cube`).
- `data/`, `temp/`, `output/` — Thư mục dữ liệu chạy thực tế (được ignore trong `.gitignore`).
