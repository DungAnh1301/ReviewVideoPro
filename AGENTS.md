# QUY TẮC PHÁT TRIỂN DỰ ÁN REVIEWVIDEO PRO (`E:\reviewVideo`)

1. **Tài liệu tham chiếu gốc:**
   - Luôn đọc `VIDEO_SUMMARIZER_PRO_HANDBOOK.md` trước khi code module mới để tái sử dụng đúng các engine trong `core/` và tuân thủ toàn bộ các bản vá thực chiến (Deno JS + IPv4 + khóa cứng 1080p cho source gốc, Whisper CUDA DLL, Hardware Encoder auto-fallback, ASS BGR hex, atomic JSON write).
2. **Kiến trúc tách bạch:**
   - `core/`: Giữ sạch các engine nền tảng (tải video, đọc file local, GPU hardware, TTS, audio master, font, queue).
   - `review_engine/`: Chứa toàn bộ logic mới chuyên biệt cho **Review Phim / Review Video / Review Câu Chuyện chuẩn YouTube** (Chunked Story Comprehension + Character Bible, YouTube Retention Storyteller, Beat-Locked Visual Sync 16:9 & Content ID Safe Mode).
   - `studios/`: Các hộp thoại trực quan PySide6.
3. **Bảo mật & Git:**
   - Tuyệt đối không commit `config.json`, API key, cookie, `data/`, `temp/`, `output/`, `runtime/`, `hardware_profile.json`, `*.mp4`.
