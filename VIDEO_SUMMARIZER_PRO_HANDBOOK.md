# VIDEO SUMMARIZER PRO — TECHNICAL ARCHITECTURE & REUSE HANDBOOK (v1.3.144)

> **Mục đích tài liệu:** Đây là "Sổ tay Kỹ thuật Toàn tập" (AI-Readable Blueprint) mô tả chi tiết cấu trúc thư mục, từng file mã nguồn, class/hàm trọng yếu, luồng xử lý và toàn bộ các bản vá thực chiến của dự án **Video Summarizer Pro** (`E:\Video_summarizer_Pro`).
> Tài liệu được thiết kế để mang sang dự án mới (**Tool chuyên Review Phim / Review Video / Review Câu Chuyện chuẩn YouTube**), giúp AI lập trình định vị chính xác file cần copy, module cần kế thừa và tránh lặp lại các lỗi xương máu đã từng xử lý.

---

## 1. TỔNG QUAN HỆ THỐNG & KIẾN TRÚC

### 1.1. Thông số nền tảng
- **Thư mục gốc dự án cũ:** `E:\Video_summarizer_Pro`
- **Phiên bản hiện tại:** `1.3.144` ([version.json](file:///E:/Video_summarizer_Pro/version.json))
- **Hệ điều hành mục tiêu:** Windows 10/11 64-bit (chạy Portable Python 3.12+ qua `Chay_App.bat`)
- **GUI Framework:** Kết hợp **Tkinter** (cửa sổ chính + hàng đợi + tab) và **PySide6** (3 Studio tương tác trực quan: Color Grading, Crop/Blur Mask, Title/Subtitle Preview 9:16).
- **AI / LLM Backends:** Antigravity CLI local (`agy`), Google Gemini REST/Native Video API, DeepSeek API, OpenAI API.
- **Speech & Vision:** `faster-whisper` (CUDA 12), `youtube-transcript-api`, `edge-tts`, `vendor/capcut_tts`, `opencv-python`, `scenedetect` (PySceneDetect), `pillow`, `yt-dlp` (+ `deno.exe` JS runtime).
- **Video Rendering:** `ffmpeg` / `ffprobe` tăng tốc phần cứng tự động (NVIDIA NVENC → Intel QSV → AMD AMF → CPU `libx264`).

### 1.2. 4 Chế độ xử lý đang có trong Tool cũ
1. **Mode 1 — Tóm tắt Video (`main.py` + `ai_processor.py` + `editor_processor.py` + `scene_mapper.py`):** Tải YouTube/Local → bóc sub/xem video → viết kịch bản + title → sinh giọng TTS → map B-roll theo ngữ nghĩa/heatmap → dựng video 9:16 + Hook + Sub + Màu.
2. **Mode 2 — Chia Part & Dựng Tinh Hoa (`part_splitter_gui.py` + `part_pruner_ai.py` + `part_splitter_engine.py` + `core_directors/` + `core_crew/`):** Chia video dài thành nhiều Part, cắt đoạn thừa bằng 3-Pass AI Director hoặc kiến trúc Hollywood AI Film Crew (`MacroDirectorAI` → `SceneRhythmDirectorAI` → `AudioTransitionDirectorAI` → `VisualEditorEngine` → `AudioMasterEngine` → `PackagingTypographerEngine`).
3. **Mode 3 — TikTok Short Remixer (`tiktok_remixer_gui.py` + `tiktok_remixer_engine.py`):** Tải TikTok không watermark → xóa vết đối thủ (crop/blur sub cũ) → Gemini xem toàn bộ video remix kịch bản → ghép B-roll chống quét bản quyền.
4. **Chế độ Tuyển tập Top-N / Countdown (`compilation_processor.py`):** Quét Playlist YouTube/thư mục local → xếp hạng theo view/like → trích teaser 2–3s → ghép đếm ngược No. N → No. 1 kèm Dual Banner.

### 1.3. Sơ đồ Luồng Pipeline Cốt lõi

```mermaid
flowchart LR
    A["Input: YouTube URL / Local Video"] --> B["Ingestion Layer\ndownloader_processor.py\nlocal_source_processor.py"]
    B -->|"source_video.mp4 (1080p)\nsource_video_low.mp4 (360p/240p)\naudio.wav + .srt"| C["AI Brain & Directors\nantigravity_processor.py\nai_processor.py\ncore_directors/*"]
    C -->|"Kịch bản + Story Beats\nHook + Unusable Ranges"| D["TTS & Exact Subtitles\nCapCut TTS / Edge-TTS\nWhisper CUDA / FontManager"]
    B --> E["Scene & Semantic Map\nscene_mapper.py\nbroll_semantic.py\nyoutube_heatmap.py"]
    D --> F["FFmpeg GPU Render\neditor_processor.py / editor_ai.py\nhardware_manager.py / capcut_filters.py"]
    E --> F
    F --> G["Export output/*.mp4\n& Safe Temp Cleanup"]
```

---

## 2. BẢN ĐỒ THƯ MỤC DỰ ÁN (DIRECTORY MAP)

| Thư mục | Vai trò | Có nên copy sang Tool mới? |
| :--- | :--- | :--- |
| `/` (Root `E:\Video_summarizer_Pro`) | Chứa toàn bộ module Python chính, file cấu hình mẫu, script build & chạy app | Chọn lọc theo mục 3 & 5 |
| `core_directors/` | 3 AI Director (Vĩ mô, Nhịp phân cảnh, Âm thanh & Chuyển cảnh) | **Nên tham khảo / nâng cấp** cho Movie Review |
| `core_crew/` | 3 Engine thực thi (Visual Editor + YuNet Face ONNX, Audio Master -14 LUFS, Typography ASS) | **Rất nên tái sử dụng** |
| `luts/` | Chứa 3D LUT `red_to_gray.cube` (33x33x33 Cosine Falloff) | Copy nếu cần bộ lọc màu |
| `bin/` | Chứa các binary phụ trợ portable (`deno.exe`, `ffmpeg.exe`, `ffprobe.exe`) | **Bắt buộc có** trên máy chạy |
| `system_data/js_engine/` | Đường dẫn lưu portable `deno.exe` cho `yt-dlp` giải BotGuard YouTube | **Bắt buộc có** để chống bot YouTube |
| `vendor/capcut_tts/` | Thư viện nội bộ `capcut_tts_api` gọi giọng đọc CapCut miễn phí | **Copy nguyên bản** nếu dùng giọng CapCut |
| `runtime/` | Môi trường Python Portable (`runtime/python/python.exe`) và cache cài đặt | Tái tạo qua `ensure_runtime.py` |
| `data/` | Dữ liệu runtime cục bộ (`queue.json`, `part_queue.json`...) — **không commit Git** | Tự sinh khi chạy |
| `temp/` | Thư mục tạm theo từng Job (tự động xóa sạch sau khi xuất thành công) | Tự sinh khi chạy |
| `output/` | Video thành phẩm đã xuất | Tự sinh khi chạy |
| `release/` | Gói zip cập nhật `VideoSummarizerPro_Update_*.zip` & `latest.json` | Tự sinh bởi `build_and_publish.py` |
| `graphify-out/` | Đồ thị tri thức (`graph.json`, `graph.html`, `GRAPH_REPORT.md`) để AI tra cứu nhanh | Chỉ dùng để tham khảo |
| `backup/`, `backup_before_tiktok_remixer_*`, `review_*`, `0926/`, `bounty1/` | Bản sao lưu cũ và file test mẫu — **TUYỆT ĐỐI BỎ QUA, KHÔNG ĐỌC/KHÔNG COPY** | **BỎ QUA** |

---

## 3. DANH MỤC CHI TIẾT TỪNG FILE (AI QUICK LOOKUP INDEX)

### NHÓM 1: Tải Video & Đọc Nguồn (Source Ingestion & Media Probing)

#### 1. `downloader_processor.py` (1,570 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\downloader_processor.py`
- **Class / Hàm chính:** `class DownloaderProcessor`, `def upgrade_ytdlp_runtime()`
- **Method trọng yếu:**
  - `get_deno_path()`: Tự tìm `deno.exe` trong `system_data/js_engine/`, `bin/`, hoặc `PATH` để `yt-dlp` chạy được YouTube JS Challenge (BotGuard).
  - `get_cookie_file_path()`, `apply_cookies_to_opts()`, `test_cookie_file()`: Nạp cookie YouTube + tự ép IPv4 (`source_address = '0.0.0.0'`) + cấu hình `js_runtimes`.
  - `download_high_res_video()`, `download_video_and_lowres()`, `download_low_res_video()`:
    - **Source chính (`source_video.mp4`):** Khóa cứng `bestvideo[height>=1080]+bestaudio` (hoặc 720p nếu nguồn chỉ có 720p), **từ chối tuyệt đối 360p/480p** (có probe kích thước thực sau khi tải). Tải đa luồng thông minh 16 → 8 → 1 luồng.
    - **Source phụ cho AI (`source_video_low.mp4` / `gemini_preview.mp4`):** Tải 360p hoặc transcode 240p/2fps (`create_gemini_preview()`) chỉ để AI đọc hình/phân tích cảnh.
  - `probe_duration_sec()`, `probe_video_size()`, `video_decodes_at_checkpoints()`: Kiểm tra file MP4 có giải mã thật được ở đầu/giữa/cuối hay không (tránh tái sử dụng file hỏng/stub).
  - `extract_pcm_wav()`: Trích audio PCM WAV chuẩn 16kHz cho Whisper.
  - `get_spike_score()`, `find_best_hook_timestamp()`, `get_hook_segment()`: Chấm điểm Motion Spike + Audio Spike tìm điểm Hook.
  - `cleanup_ytdlp_resume_junk()`, `remux_faststart()`: Dọn file `.part/.ytdl` tránh lỗi HTTP 416; đưa `moov` atom lên đầu file để OpenCV seek mượt.

#### 2. `local_source_processor.py` (412 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\local_source_processor.py`
- **Class chính:** `class LocalSourceProcessor`
- **Chức năng:** Nạp file video/phim có sẵn trên ổ cứng (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`), tự tìm phụ đề đi kèm cùng tên (`_find_sidecar_sub()`), bóc phụ đề nhúng trong `.mkv` (`_extract_embedded_sub()`), hoặc chạy Whisper local (`_whisper_on_local_audio()`), đồng thời tạo `source_video_low.mp4` và `audio.wav` thống nhất chuẩn đầu vào với YouTube.

#### 3. `auto_youtube_pipeline.py` (128 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\auto_youtube_pipeline.py`
- **Class chính:** `class AutoYouTubePipeline` (`download_video_and_sub()`, `transcribe_with_whisper()`)
- **Chức năng:** Wrapper 1-click tải video 1080p + phụ đề `.srt` cho nhánh Hollywood Film Crew / Mode 2.

#### 4. `youtube_heatmap.py` (265 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\youtube_heatmap.py`
- **Hàm chính:** `get_youtube_heatmap()`, `blend_heatmap_scores()`
- **Chức năng:** Lấy dữ liệu "Most Replayed" (Heatmap) của video YouTube qua `yt-dlp` hoặc Edge headless SVG fallback, có cache cục bộ, dùng để cộng trọng số ưu tiên cho các phân đoạn người xem tua lại nhiều nhất.

---

### NHÓM 2: Lõi AI, LLM, Vision & Giọng đọc TTS (AI Brain & Voice)

#### 5. `antigravity_processor.py` (852 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\antigravity_processor.py`
- **Class chính:** `class AntigravityProcessor`
- **Method trọng yếu:**
  - `executable()`, `searched_locations()`, `ensure_installed()`: Định vị và tự động cài đặt Antigravity CLI (`agy`) trên máy Windows mới.
  - `get_candidate_profiles()`, `get_qc_candidate_profiles()`: Danh sách các model ưu tiên & fallback.
  - `analyze_prompt()`, `generate_text()`: Gọi `agy` local sinh kịch bản/JSON.
  - `analyze_local_video()`: Gửi video proxy / storyboard cho AI phân tích trực tiếp hình ảnh.
  - `select_best_hook()`, `parse_hook_selection()`: Chọn đoạn cao trào làm Hook.
  - `inspect_grid_image()`, `inspect_safety_sheets()`: Quét lưới ảnh QC tìm logo/watermark/chữ dính trên khung hình.

#### 6. `ai_processor.py` (3,366 dòng) — *Trung tâm AI & TTS lớn nhất*
- **Đường dẫn:** `E:\Video_summarizer_Pro\ai_processor.py`
- **Class chính:** `class AIProcessor` (47 methods)
- **Các nhóm tính năng cốt lõi:**
  - **Viết kịch bản & Prompt động:** `build_dynamic_prompts()`, `summarize_and_save()`, `summarize_content()`, `narration_word_window()` (tính chính xác số từ theo thời lượng mục tiêu), `resume_script_and_voice()` (cache theo fingerprint hash, không gọi lại AI nếu đầu vào không đổi), `_expand_script_once()`, `_shorten_script_once()`.
  - **Multi-LLM Caller:** `_call_deepseek()`, `_call_gemini()`, `_call_openai()`, `call_raw_llm()`, `call_gemini_native_video()` (upload full native video lên Gemini Files API).
  - **Parse & Validate JSON:** `parse_script_payload_detailed()`, `parse_script_payload()`, `extract_hook_selection()`, `is_hook_clean()`, `extract_unusable_visual_ranges()` (lọc bỏ đoạn quảng cáo/sponsor/màn che), `_repair_highlight_refs()`.
  - **Transcription (Bóc Sub):** `get_youtube_transcript()`, `transcribe_audio()`, `transcribe_audio_whisper()`, `_ensure_cuda_dlls()` (nạp `cublas64_12.dll` & `cudnn64_9.dll` cho CTranslate2 trên Windows), `clean_subtitle_cue_text()` (xóa `[Music]`, `[Applause]`).
  - **TTS & Sync Sub chính xác:** `get_all_capcut_voices()`, `get_all_edge_voices()`, `generate_voice()`, `preview_voice_audio()`, `sanitize_text_for_tts()`, `split_text_for_tts()` (tách câu thông minh đa ngôn ngữ), `_voice_is_usable()`, `write_exact_script_srt()` (giữ nguyên chữ kịch bản chuẩn 100% nhưng đo nhịp nói thực tế từ file voice audio).
  - **Vision Compliance QC:** `inspect_90s_grid_for_copyright()`, `inspect_shot_keyframes_for_compliance()`, `inspect_grid_with_gemini_api()`, `inspect_safety_with_gemini_api()`.

#### 7. `market_profiles.py` (55 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\market_profiles.py`
- **Hàm chính:** `get_market_profile()`, `market_code_from_label()`, `normalize_capcut_locale()`, `language_code_from_locale()`
- **Chức năng:** Bản đồ chuẩn hóa thị trường/ngôn ngữ đầu ra (Việt Nam, Mỹ, Đức, Nhật, Hàn, Pháp...) đồng bộ tự động với giọng đọc CapCut TTS / Edge-TTS và tốc độ đọc (words-per-minute).

#### 8. `prompt_test_lab.py` (587 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\prompt_test_lab.py`
- **Chức năng:** Công cụ GUI độc lập (`Chay_Prompt_Test.bat`) để test A/B hai phiên bản prompt viết kịch bản trực tiếp trên link YouTube và chấm điểm đối đầu (head-to-head). *Rất hữu ích khi tinh chỉnh prompt Review Phim cho tool mới.*

---

### NHÓM 3: Dàn Đạo Diễn AI & Đội Dựng Phim Hollywood (Multi-Pass Directors & Crew)

> **Rất quan trọng cho Tool Review Phim mới:** Kiến trúc tách vai "Đạo diễn → Đội dựng" nằm ở đây!

#### 9. `pipeline_orchestrator.py` (293 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\pipeline_orchestrator.py`
- **Class chính:** `class PipelineOrchestrator` (`run_full_pipeline()`)
- **Chức năng:** Tổng chỉ huy 1-click nối `AutoYouTubePipeline` → `PartDirectorAI` → `core_crew/*`.

#### 10. `part_director_ai.py` (295 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\part_director_ai.py`
- **Class chính:** `class PartDirectorAI` (`direct_full_series()`, `render_hollywood_part()`)
- **Chức năng:** Điều phối 3 đạo diễn trong `core_directors/` để lập kịch bản cả series rồi giao cho `core_crew/` render.

#### 11. `core_directors/macro_director_ai.py` (281 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_directors\macro_director_ai.py`
- **Class chính:** `class MacroDirectorAI` (`decide_macro_part_count()`, `plan_macro_series()`)
- **Chức năng:** Đạo diễn 1 — Đọc toàn bộ cốt truyện vĩ mô, tự quyết định cấu trúc chia hồi/phần tuyến tính mà không đứt mạch truyện.

#### 12. `core_directors/scene_rhythm_director_ai.py` (799 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_directors\scene_rhythm_director_ai.py`
- **Class chính:** `class SceneRhythmDirectorAI`
- **Method trọng yếu:** `direct_part_scenes()`, `_apply_footage_swapping_matrix()` (ma trận cân bằng 50:50 & B-roll cùng ngữ cảnh), `_subdivide_long_shots()` (cắt nhỏ shot quá dài > 12s xuống nhịp 5–8s), `_sanitize_continuous_scenes()`, `group_complete_sentences()`, `is_complete_sentence_end()`.

#### 13. `core_directors/audio_transition_director_ai.py` (114 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_directors\audio_transition_director_ai.py`
- **Class chính:** `class AudioTransitionDirectorAI` (`audit_and_prepare_audio_spec()`)
- **Chức năng:** Khóa câu thoại trọn vẹn và lập đặc tả âm thanh (SFX chuyển cảnh, nhạc nền, độ lớn).

#### 14. `core_crew/visual_editor_engine.py` (418 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_crew\visual_editor_engine.py`
- **Class chính:** `class VisualEditorEngine` (`plan_scene_camera_shots()`, `render_scenes_with_transitions()`)
- **Tài nguyên kèm:** `core_crew/face_detection_yunet_2023mar.onnx` (mô hình nhận diện khuôn mặt YuNet giúp tự động pan/zoom theo mặt nhân vật).

#### 15. `core_crew/audio_master_engine.py` (113 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_crew\audio_master_engine.py`
- **Class chính:** `class AudioMasterEngine` (`master_and_mix_audio()`)
- **Chức năng:** Mix Whoosh SFX, BGM Tension Bed và chuẩn hóa âm lượng **-14 LUFS** chuẩn YouTube/TikTok.

#### 16. `core_crew/packaging_typographer_engine.py` (408 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\core_crew\packaging_typographer_engine.py`
- **Class chính:** `class PackagingTypographerEngine` (`wrap_subtitle_text()`, `transcribe_video_with_whisper()`, `generate_safe_zone_ass()`, `burn_subtitles_and_package()`)
- **Chức năng:** Tạo phụ đề ASS chuẩn Safe Zone (khóa cứng tối đa 2 dòng, hỗ trợ highlight từng từ kiểu CapCut) và đóng gói Top Card / Bottom Badge.

#### 17. `part_pruner_ai.py` (1,071 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\part_pruner_ai.py`
- **Class chính:** `class PartPrunerAI` (`run_3pass_director()`, `_pass1_adaptive_showrunner()`, `_pass2_pacing_editor()`, `_pass3_dialogue_qc_auditor()`, `_fallback_pacing_editor()`)
- **Chức năng:** Hệ thống 3-Pass AI Director cắt gọn video gốc (Pass 1 chia hồi → Pass 2 cắt đoạn thừa/tăng nhịp → Pass 3 kiểm tra không cắt cụt câu thoại).

#### 18. `ai_transition_sound_director.py` (139 dòng) & `audio_boundary_guard.py` (119 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\ai_transition_sound_director.py`, `E:\Video_summarizer_Pro\audio_boundary_guard.py`
- **Chức năng:** Tự tổng hợp âm thanh Cinematic Whoosh / Tension BGM Bed bằng toán học (`numpy`/`wave`, không lo bản quyền nhạc) và mở rộng biên cắt (breathing padding) để không bao giờ cắt cụt chữ khi ghép shot.

---

### NHÓM 4: Phân tích Cảnh, Storyboard & Ghép B-Roll (Scene & Semantic Mapping)

#### 19. `scene_mapper.py` (1,934 dòng) — *Lõi phân tích cảnh & ánh xạ timeline*
- **Đường dẫn:** `E:\Video_summarizer_Pro\scene_mapper.py`
- **Hàm trọng yếu:**
  - `build_scene_map()`: Chạy PySceneDetect (có cache theo fingerprint file) để phát hiện toàn bộ ranh giới chuyển cảnh (shot boundaries).
  - `cluster_contiguous_scenes()`: Gom các cảnh con liền kề thành Cụm Cảnh Vĩ Mô (Macro-Scenes).
  - `exclude_unusable_visual_ranges()`: Loại bỏ các đoạn bị AI đánh dấu là quảng cáo/sponsor/màn hình mờ khỏi kho cảnh.
  - `prepare_highlight_candidates()`, `rank_action_windows()`, `rank_semantic_story_windows()`, `map_timesub_story()`, `map_plan_to_highlights()`: Khớp từng Story Beat với đúng cảnh phim có điểm hành động + độ tương đồng ngữ nghĩa + heatmap cao nhất.
  - `generate_visual_storyboards()`, `ensure_visual_storyboards()`: Trích xuất tối đa 600 frame thành các tấm ảnh lưới storyboard để AI Vision nhìn toàn bộ phim mà không cần upload file nặng.
  - `validate_broll_timeline()`, `expand_window_safely()`, `expand_timeline_shortage()`: Đảm bảo timeline không trùng cảnh, không nhảy thời gian ngược, không vượt ranh giới cắt cảnh.

#### 20. `broll_semantic.py` (677 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\broll_semantic.py`
- **Hàm chính:** `parse_srt()`, `chunk_script()`, `semantic_scores()` (TF-IDF Cosine Similarity + Jaccard fallback), `probe_visual_stability()` (chấm độ ổn định & chuyển động bằng OpenCV), `score_and_map_clips_semantic()`.

#### 21. `part_processor.py` (182 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\part_processor.py`
- **Class chính:** `class PartProcessor` (`validate_ranges()`, `split_sources()`, `split_srt()`)
- **Chức năng:** Cắt chính xác video gốc, video proxy và dịch mốc thời gian file `.srt` về gốc `00:00:00` cho từng Part độc lập.

---

### NHÓM 5: Động cơ Render FFmpeg, Hậu kỳ, Màu sắc & Phụ đề

#### 22. `editor_processor.py` (3,342 dòng) — *Động cơ Render FFmpeg chính*
- **Đường dẫn:** `E:\Video_summarizer_Pro\editor_processor.py`
- **Class chính:** `class EditorProcessor` (53 methods)
- **Method trọng yếu:**
  - `build_final_video()`, `_build_direct_av_timeline_graph()`, `_build_direct_timeline_graph()`: Dựng `filter_complex` FFmpeg 1-pass chất lượng cao (ghép nhiều shot, crop/blur nền, LUT, màu sắc, title banner, burn subtitle, mix audio).
  - `_build_vf_filter()`, `_build_pure_color_filter()`, `ensure_red_to_gray_lut()`: Chuỗi filter hình ảnh + 3D LUT.
  - `apply_random_broll_mirror()`, `scramble_original_audio_filter()`, `build_atempo_filter()`: Kỹ thuật biến đổi hình ảnh/tốc độ chống trùng lặp.
  - `extract_timeline_shot_keyframes()`, `generate_90s_grid_image()`, `build_clustered_qc_filters()`: Xuất ảnh lưới QC và gom cụm không gian (IoU Spatial Clustering) để tự động làm mờ (blur) logo/text vi phạm bản quyền.
  - `finalize_exported_video()`, `_is_safe_job_temp_dir()`, `sanitize_windows_filename()`: Xuất file chuẩn tên Windows vào `output/` và chỉ xóa đúng 1 thư mục con của job trong `temp/`.

#### 23. `editor_ai.py` (834 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\editor_ai.py`
- **Class chính:** `class EditorAI`
- **Chức năng:** Xử lý ghép nối Hook AI / Hook tự chọn vào đầu video, dịch mốc thời gian SRT (`align_srt_to_hook_timeline()`, `shift_srt_timestamps()`, `scale_srt_timestamps()`), và build filter riêng cho Hook/B-roll.

#### 24. `part_splitter_engine.py` (1,668 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\part_splitter_engine.py`
- **Class chính:** `class PartSplitterEngine`
- **Chức năng:** Snapping điểm cắt theo OpenCV + khoảng lặng âm thanh (`refine_cuts_with_opencv_and_audio()`), dựng video rút gọn (`build_condensed_part_video()`), và đóng gói visual 1:1 (`apply_competitor_visual_packaging()`).

#### 25. `tiktok_remixer_engine.py` (2,144 dòng) & `compilation_processor.py` (2,876 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\tiktok_remixer_engine.py`, `E:\Video_summarizer_Pro\compilation_processor.py`
- **Chức năng:** Engine chuyên biệt cho Mode 3 (tải TikTok không watermark, tự đo vùng sub cũ bằng CV `auto_measure_burned_in_text_bounds()`, remix toàn phần) và Chế độ Tuyển tập Top-N (quét playlist, cắt intro/outro đen `detect_intro_outro_bounds()`, ghép đếm ngược).

#### 26. `capcut_filters.py` (263 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\capcut_filters.py`
- **Hàm chính:** `look_names()`, `normalize_stack()`, `apply_look()`, `build_adjust_filters()`, `extra_ffmpeg_tail()`
- **Chức năng:** 17 preset màu kiểu CapCut + công thức FFmpeg chuẩn cho 15 thông số chỉnh màu (Brightness, Contrast, Saturation, Exposure, Sharpen, Highlights, Shadows, Temp, Hue, Fade, Vignette, Grain...).

#### 27. `font_manager.py` (568 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\font_manager.py`
- **Class / Hàm chính:** `class FontManager`, `detect_script()`, `hex_to_ass_color()`, `clean_subtitle_cue_text()`, `deoverlap_subtitle_cues()`, `create_dynamic_title_banner()`
- **Chức năng:** Tự động nhận diện bảng chữ cái Unicode (Latin/Việt, Nhật, Hàn, Trung, Ả Rập, Thái, Nga) để chọn đúng font Windows/PIL không bao giờ bị lỗi ô vuông `[]` (tofu); xử lý chống chồng lấn thời gian phụ đề và vẽ Pill Title Banner 2 dòng cân bằng.

---

### NHÓM 6: Giao diện Chính & 3 Studio Tương tác PySide6 (GUI & Studios)

#### 28. `main.py` (9,466 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\main.py`
- **Class chính:** `class ProfessionalVideoApp`, `class PrintLogger`, `class WaitingForAIHook`
- **Chức năng:** Điểm khởi chạy ứng dụng chính (`Chay_App.bat` gọi `main.py`). Quản lý thanh chuyển chế độ (Mode 1 / Mode 2 / Mode 3), hàng đợi render đa luồng (`_queue_worker`), lưu/nạp Named Config, hộp thoại YouTube Cookie, đăng nhập Antigravity (`check_google_login`, `open_google_login`), kiểm tra cập nhật tự động, và gọi 3 Studio PySide6.

#### 29. `part_splitter_gui.py` (1,961 dòng) & `tiktok_remixer_gui.py` (1,148 dòng)
- **Đường dẫn:** `E:\Video_summarizer_Pro\part_splitter_gui.py`, `E:\Video_summarizer_Pro\tiktok_remixer_gui.py`
- **Chức năng:** Giao diện 3 Tab độc lập kèm hàng đợi riêng cho Mode 2 và Mode 3.

#### 30. Bộ 3 Studio PySide6 Trực quan (Có thể copy nguyên sang Tool mới!)
- **`capcut_color_studio.py` (1,368 dòng):** Studio chỉnh màu 15 thông số + xếp chồng nhiều lớp Look + Live Preview debounce 180ms + render thử video 6 giây (`Async6sSampleWorker`).
- **`crop_blur_studio.py` (1,995 dòng):** Studio kéo thả khung Crop & vùng Blur Mask (hình chữ nhật/tròn) trực quan 2 chiều trên canvas tương tác (`CropInteractiveCanvas`).
- **`title_sub_studio.py` (1,644 dòng):** Studio chỉnh Title, Part Badge & Phụ đề với Live Preview thời gian thực (`PreviewCanvas9x16`), chuyển đổi 2 chiều Web RGB Hex `#RRGGBB` ↔ ASS BGR Hex `&HBBGGRR&` (`hex_to_ass`, `ass_to_hex`).
- **`studio_helpers.py` (207 dòng):** Tiện ích chung lấy frame mẫu từ file video / thumbnail YouTube cho cả 3 Studio.

---

### NHÓM 7: Cấu hình, Hàng đợi & Quản lý Phần cứng

#### 31. `hardware_manager.py` (385 dòng) — *Cực kỳ đáng copy nguyên bản*
- **Đường dẫn:** `E:\Video_summarizer_Pro\hardware_manager.py`
- **Hàm chính:** `detect_hardware()`, `get_hardware_profile()`, `test_encoder_with_options()`, `run_ffmpeg_auto()`, `get_part_render_strategy()`
- **Chức năng:** Tự động test encoder thực tế bằng FFmpeg 1 lần duy nhất rồi lưu vào `hardware_profile.json` (có fingerprint chống lỗi khi đổi GPU/driver). Tự ưu tiên `h264_nvenc` → `h264_qsv` → `h264_amf` → `libx264` và tự fallback sang encoder kế tiếp nếu GPU gặp lỗi giữa chừng.

#### 32. `batch_queue.py` (106 dòng) — *Copy nguyên bản*
- **Đường dẫn:** `E:\Video_summarizer_Pro\batch_queue.py`
- **Class chính:** `class JobQueue` (`load`, `save`, `add`, `get`, `update`, `remove`, `move`, `next_pending`, `snapshot`)
- **Chức năng:** Hàng đợi FIFO thread-safe, lưu đĩa an toàn (atomic write), giữ nguyên snapshot config tại thời điểm Add job để người dùng chỉnh UI cho video sau không ảnh hưởng video đang chạy.

#### 33. Các file quản lý cấu hình
- `config_manager.py` (342 dòng) + `config.example.json`: Nạp/lưu/chuẩn hóa schema `config.json`.
- `part_splitter_config.py` (529 dòng) + `config_part_splitter.example.json`: Cấu hình độc lập Mode 2, có cơ chế tự khôi phục từ `update_backup`.
- `tiktok_remixer_config.py` (173 dòng) + `config_tiktok_remixer.example.json`: Cấu hình độc lập Mode 3.

---

### NHÓM 8: Cài đặt Portable, Đóng gói & Tự cập nhật (Runtime & Release)

- **`Chay_App.bat` (12 dòng):** Thiết lập `PATH` trỏ vào `bin/` và `runtime/python/`, chạy `runtime/python/python.exe main.py`.
- **`ensure_runtime.py` (1,303 dòng):** Tự tải & cài đặt môi trường hoàn chỉnh trên máy trắng (Portable Python, pip, FFmpeg, CapCut TTS, Whisper model, dependencies).
- **`setup.py` (96 dòng) & `installer_entry.py` (47 dòng):** Điểm vào trình cài đặt lần đầu.
- **`update_manager.py` (130 dòng) & `updater.py` (624 dòng):** Cơ chế In-App Auto-Updater đọc `latest.json` trên GitHub Releases, kiểm tra SHA-256, tải zip, đợi app chính tắt (`wait_for_process`), giải nén an toàn không ghi đè `config.json`/`data/`/`output/`.
- **`build_and_publish.py` (266 dòng):** Script tự động đóng gói zip + tính SHA-256 + tạo `release/latest.json` + gọi `gh release create` đẩy lên GitHub.
- **`build_setup.ps1` (250 dòng) & `sfx_config.txt` (8 dòng):** Đóng gói bộ cài 1 file duy nhất `VideoSummarizerPro_Setup.exe`.
- **`requirements.txt` (19 dòng):** Danh sách 19 thư viện Python chuẩn (`edge-tts`, `pygame`, `faster-whisper`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `yt-dlp`, `curl_cffi`, `pycryptodomex`, `opencv-python`, `scenedetect`, `numpy`, `gtts`, `requests`, `certifi`, `selenium`, `pillow`, `youtube-transcript-api`, `pyinstaller`, `PySide6`).

---

### NHÓM 9: Tài liệu Thiết kế (Blueprints) & Kiểm thử

- **Tài liệu kiến trúc chi tiết:**
  - `PLAN_CHE_DO_2.md` & `PLAN_CHIA_PART.md` & `PLAN_TEST_CHE_DO_2.md`: Thiết kế 3-Pass AI Director & đóng gói Mode 2.
  - `PLAN_BANG_MAU_CAPCUT.md`: Công thức toán học 15 thông số màu CapCut.
  - `PLAN_CROP_VA_BLUR_MASK.md`: Hệ tọa độ 2 chiều Crop & Blur Mask Studio.
  - `PLAN_TITLE_SUB_STUDIO_VA_PREVIEW.md` & `PLAN_PHU_DE_KIEU_CAPCUT_FFMPEG.md`: Thiết kế phụ đề Karaoke ASS & Studio Preview.
  - `PLAN_BIEN_TAP_VIDEO_TIKTOK_REMIX.md`: Thiết kế Mode 3 TikTok Remixer.
  - `AGENTS.md`, `README_CAI_DAT.md`, `CHANGELOG_QUEUE.md`: Quy trình phát hành & hướng dẫn cài đặt.
- **Unit Tests:** `test_broll_modes.py`, `test_hook_modes.py`, `test_part_processor.py`, `test_youtube_heatmap.py`.

---

## 4. KHO KINH NGHIỆM XƯƠNG MÁU & CÁC FIX SỐNG CÒN (PHẢI GIỮ Ở TOOL MỚI)

1. **YouTube Anti-Bot & Khóa cứng 1080p (`downloader_processor.py`):**
   - YouTube chặn máy mới bằng BotGuard nếu `yt-dlp` không có JS runtime → **Bắt buộc** có `deno.exe` (`--js-runtimes deno:...`) và ép **IPv4** (`source_address: '0.0.0.0'`) để tránh rate-limit IPv6.
   - **Tuyệt đối KHÔNG ép `player_client=['android']` mặc định** vì Android client của YouTube sẽ ép rơi về format 18 (360p) làm video mờ nhòe.
   - Luôn tách 2 luồng: `source_video.mp4` khóa cứng `>= 1080p` (có `probe_video_size` kiểm chứng sau khi tải, báo lỗi ngay nếu bị tụt xuống 360p), còn `source_video_low.mp4` (360p/240p) chỉ dùng riêng cho AI/OpenCV đọc.
2. **Antigravity CLI (`antigravity_processor.py`):**
   - Một số model cũ/đặc thù không hỗ trợ cờ `--effort` → luôn kiểm tra danh sách model tương thích trước khi truyền `--effort`.
   - Khi tài khoản Google hết quota Pro (báo `Individual quota reached`), người dùng chỉ cần chạy `/logout` trong `agy` rồi đăng nhập tài khoản Google khác.
3. **Whisper CUDA trên Windows (`ai_processor.py`):**
   - `faster-whisper` (CTranslate2) hay lỗi thiếu DLL dù đã cài `nvidia-cublas-cu12` và `nvidia-cudnn-cu12` → phải gọi hàm nạp thư mục DLL (`_ensure_cuda_dlls()` / `os.add_dll_directory`) trước khi khởi tạo `WhisperModel`.
4. **An toàn File & Dọn rác (`downloader_processor.py` & `editor_processor.py`):**
   - Luôn kiểm tra giải mã thực ở đầu/giữa/cuối (`video_decodes_at_checkpoints`) trước khi tái sử dụng video cache.
   - Lưu file JSON quan trọng (`config.json`, `queue.json`) luôn ghi qua file `.tmp` rồi `os.replace()` để không bao giờ mất dữ liệu khi mất điện/tắt ngang.
   - Xóa thư mục tạm chỉ được xóa đúng thư mục job con nằm dưới `temp/` (`_is_safe_job_temp_dir`).
5. **Màu sắc ASS & Font đa ngôn ngữ (`font_manager.py` & `title_sub_studio.py`):**
   - Chuẩn ASS dùng thứ tự màu ngược **BGR** (`&HBBGGRR&`) thay vì Web **RGB** (`#RRGGBB`) → luôn dùng `hex_to_ass()` / `ass_to_hex()`.
   - Luôn dùng `FontManager` nhận diện Unicode để không bị lỗi ô vuông khi làm video cho thị trường Nhật/Hàn/Trung/Thái/Việt.
6. **Không đẩy dữ liệu nhạy cảm lên Git:**
   - Luôn đưa `config.json`, `data/`, `temp/`, `output/`, `runtime/`, `hardware_profile.json`, `*.mp4`, `system_data/js_engine/` vào `.gitignore`.

---

## 5. BẢN ĐỒ CHUYỂN GIAO SANG TOOL MỚI: YOUTUBE MOVIE / VIDEO / STORY REVIEW

Khi mở dự án mới, bạn đưa file này cho AI và áp dụng lộ trình tái sử dụng 3 tầng sau:

### Tầng A — Copy Nguyên Bản (Plug & Play — tiết kiệm 70% thời gian code)
| File nguồn cần copy | Vai trò trong Tool Review Phim mới |
| :--- | :--- |
| `hardware_manager.py` | Tự nhận diện & tăng tốc GPU (NVENC/QSV/AMF) khi render phim dài 1080p |
| `downloader_processor.py` | Tải nguồn YouTube 1080p chuẩn + Deno + IPv4 + Cookie + tạo proxy 240p/360p |
| `local_source_processor.py` | Nạp file phim `.mp4`/`.mkv` từ ổ cứng + bóc sub nhúng/sidecar/Whisper CUDA |
| `batch_queue.py` | Hàng đợi render nhiều phim nối tiếp an toàn |
| `font_manager.py` | Quản lý font đa ngôn ngữ & làm sạch phụ đề SRT/ASS |
| `capcut_filters.py` + `capcut_color_studio.py` | Chỉnh màu phim nhẹ lách bản quyền & tăng độ nét |
| `core_crew/audio_master_engine.py` + `ai_transition_sound_director.py` | Mix nhạc nền BGM, SFX Whoosh và chuẩn hóa âm lượng `-14 LUFS` chuẩn YouTube |
| `update_manager.py` + `updater.py` + `ensure_runtime.py` + `build_and_publish.py` | Hệ thống đóng gói Portable & In-App Auto-Updater |

### Tầng B — Kế thừa & Tinh chỉnh (Adapt cho định dạng YouTube 16:9 Long-Form)
| File nguồn tham khảo | Điểm cần nâng cấp cho Tool Review mới |
| :--- | :--- |
| `antigravity_processor.py` & `ai_processor.py` | Giữ nguyên kết nối `agy`/Gemini/DeepSeek & TTS (CapCut/Edge) + `write_exact_script_srt()`; **thêm TTS render theo từng Story Beat** để đo chính xác số giây của từng đoạn kể |
| `scene_mapper.py` & `broll_semantic.py` | Giữ PySceneDetect + lọc `unusable_visual_ranges` + storyboard; **nâng cấp khóa chặt cắt hình trong đúng khoảng `[beat_start, beat_end]`** để miệng kể cảnh nào màn hình chiếu đúng cảnh đó |
| `editor_processor.py` & `core_crew/visual_editor_engine.py` | Đổi canvas mặc định từ `1080x1920` (9:16) sang **`1920x1080` (16:9 Full HD YouTube)** (có tùy chọn phụ xuất Shorts 9:16); giữ `filter_complex` 1-pass + thêm auto micro-cut 2.5–4.5s/shot chống Content ID |
| `title_sub_studio.py` & `crop_blur_studio.py` | Đổi khung preview từ 9:16 sang 16:9 gọn gàng, hỗ trợ xuất file `.srt` rời cho YouTube CC |

### Tầng C — Viết Mới Chuyên Biệt (Linh hồn của Tool Review Phim / Câu Chuyện YouTube)
1. **`story_comprehension_engine.py` (Xem & Hiểu Phim Dài 30p – 2 Tiếng):**
   - Chia phim dài thành các hồi/chương (10–15 phút/chương), kết hợp phụ đề SRT + proxy video/storyboard để AI xuất ra `master_timeline_log.json` (mốc thời gian, nhân vật, hành động không lời thoại, cao trào).
   - Sinh **Character Bible (`character_bible.json`)** khóa cứng tên/biệt danh nhân vật xuyên suốt cả bộ phim.
2. **`youtube_storyteller_ai.py` (Biên kịch Review Phim Chuẩn Retention YouTube):**
   - Viết kịch bản theo cấu trúc 3 hồi + **Cold Open / Hook (15–30s đầu)** + bình luận/cảm xúc tự nhiên thay vì tóm tắt khô khan.
   - Đánh dấu các điểm **Original Dialogue Insert** (chèn 2–4s thoại gốc có tiếng tại câu nói/cảnh đắt giá).
   - Mỗi câu/đoạn kể (Story Beat) gắn chặt `source_range: [t_start, t_end]` và `mood` (hồi hộp, hài hước, cảm động, hành động).
3. **`beat_locked_editor.py` (Dựng Hình Khớp Lời 1:1 & Chống Content ID YouTube):**
   - Render TTS từng Beat → lấy độ dài thật (giây) → cắt ghép chuỗi shot ngắn 2.5–4.5s nằm trong đúng `source_range` của Beat đó, lọc cảnh đen/tĩnh/credit, áp dụng zoom nhẹ (1.03–1.06x) / tốc độ vi mô (1.03–1.07x) / đảo chiều chọn lọc + BGM auto-ducking theo `mood`.
