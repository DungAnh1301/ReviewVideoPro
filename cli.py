#!/usr/bin/env python3
"""ReviewVideo Pro — Smart Adaptive Review CLI & Automated Batch Queue.

Usage examples:
  python cli.py form list
  python cli.py form import-capcut "C:/path/to/CapCut/draft_content.json" --name my_capcut_form
  python cli.py voices --search vi
  python cli.py brain "https://youtu.be/..." --form youtube_16x9_review
  python cli.py run "D:/movies/clip.mp4" --form youtube_16x9_review --voice vi-VN-NamMinhNeural
  python cli.py queue add "https://youtu.be/..." --form short_9x16_capcut --voice vi-VN-HoaiMyNeural
  python cli.py queue run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import core  # sets sys.path for core/ & vendor/capcut_tts/
from core.batch_queue import JobQueue
from core.config_manager import DATA_DIR, load_config
from core.voice_engine import list_all_voices
from review_engine.form_manager import import_capcut_draft_as_form, list_forms, load_form
from review_engine.pipeline import ReviewPipeline


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _get_queue() -> JobQueue:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return JobQueue(str(DATA_DIR / "review_queue.json"))


def cmd_form(args: argparse.Namespace) -> int:
    if args.form_cmd == "list":
        forms = list_forms()
        if not forms:
            print("Chưa có Form nào trong thư mục forms/.")
            return 0
        print(f"Danh sách Video Form ({len(forms)}):")
        for f in forms:
            print(f"  - {f['name']:24s} | {f['resolution']:10s} | fit={f['fit_mode']:8s} | voice={f['voice_id']} | {f['description']}")
        return 0

    if args.form_cmd == "show":
        data = load_form(args.name)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    if args.form_cmd == "import-capcut":
        out = import_capcut_draft_as_form(args.draft_path, args.name)
        print(f"✅ Đã import mẫu CapCut thành Form: {out}")
        return 0

    return 1


def cmd_voices(args: argparse.Namespace) -> int:
    voices = list_all_voices(provider=args.provider, search=args.search or "", online_edge=args.online)
    if not voices:
        print("Không tìm thấy giọng đọc phù hợp.")
        return 0
    print(f"Danh sách giọng đọc ({len(voices)} kết quả):")
    for v in voices[: args.limit]:
        print(f"  [{v['provider']:6s}] {v['id']:36s} | {v.get('locale', ''):8s} | {v.get('gender', ''):6s} | {v.get('name', '')}")
    if len(voices) > args.limit:
        print(f"  ... còn {len(voices) - args.limit} giọng khác (dùng --search hoặc --limit để lọc).")
    return 0


def cmd_brain(args: argparse.Namespace) -> int:
    pipe = ReviewPipeline(ai_backend=args.backend or "")
    res = pipe.run_brain_only(
        source=args.source,
        form_name=args.form,
        target_duration_sec=args.duration,
        angle_hint=args.angle or "",
        mode=args.mode,
        fast_brain=args.fast_brain,
        force=args.force,
    )
    prof = res["comprehension"].get("content_profile") or {}
    plan = res["editorial_plan"] or {}
    script = res["script"] or {}
    beats = script.get("beats") or []

    print("\n================ BỘ ÓC AI SHOT-FIRST — KẾT QUẢ PHÂN TÍCH & KỊCH BẢN ================")
    print(f"Thể loại nhận diện : {prof.get('detected_genre')} ({prof.get('sub_genre')})")
    print(f"Chế độ dựng        : {script.get('narrative_mode')} | Atomic Shots: {res['shot_catalog'].get('usable_shots')}")
    print(f"Góc nhìn riêng     : {plan.get('chosen_angle')}")
    print(f"Cấu trúc dẫn dắt   : {plan.get('narrative_structure')}")
    print(f"Tiêu đề đề xuất    : {script.get('title')}")
    print(f"Tổng số Beat       : {len(beats)} | Thư mục job: {res['job_dir']}")
    if script.get("critic_notes"):
        print(f"Self-Critic Notes  : {script.get('critic_notes')}")
    print("-------------------------------------------------------------------------------------")
    for b in beats:
        sids = ",".join(b.get("shot_ids") or [])
        ins = b.get("original_insert") or {}
        ins_tag = f" + [THOẠI GỐC {ins.get('start')}s-{ins.get('end')}s]" if ins.get("enabled") else ""
        print(f"[Beat {b['beat_id']:02d} | shots={sids} | {b.get('mood')}]{ins_tag}")
        print(f"  {b.get('narration')}\n")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pipe = ReviewPipeline(ai_backend=args.backend or "")
    res = pipe.run_full(
        source=args.source,
        form_name=args.form,
        voice_id=args.voice or "",
        voice_provider=args.provider or "",
        voice_rate=args.rate,
        target_duration_sec=args.duration,
        angle_hint=args.angle or "",
        mode=args.mode,
        fast_brain=args.fast_brain,
        force=args.force,
    )
    print("\n✅ HOÀN TẤT XUẤT VIDEO REVIEW (SHOT-FIRST ZERO-FLASH)!")
    print(f"  Tiêu đề   : {res['title']}")
    print(f"  Chế độ    : {res.get('narrative_mode')} | Form: {res['form']} | Giọng: {res['voice_id']} | Encoder: {res['encoder']}")
    print(f"  Thời lượng: {res['duration_sec']}s ({res['beat_count']} Beats khớp 1:1)")
    print(f"  Video MP4 : {res['output_mp4']}")
    print(f"  Phụ đề SRT: {res['srt_path']}")
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    q = _get_queue()

    if args.queue_cmd == "add":
        job = q.add({
            "source": args.source,
            "config_snapshot": {
                "form": args.form,
                "voice_id": args.voice or "",
                "voice_provider": args.provider or "",
                "voice_rate": args.rate,
                "duration": args.duration,
                "angle": args.angle or "",
                "backend": args.backend or "",
            },
        })
        print(f"✅ Đã thêm vào hàng đợi: id={job['id']} | form={args.form} | source={args.source}")
        return 0

    if args.queue_cmd == "list":
        jobs = q.snapshot()
        if not jobs:
            print("Hàng đợi đang trống.")
            return 0
        print(f"Hàng đợi ({len(jobs)} jobs):")
        for j in jobs:
            snap = j.get("config_snapshot") or {}
            print(f"  - [{j.get('status', 'pending'):9s}] id={j['id']} | form={snap.get('form')} | voice={snap.get('voice_id') or '(form default)'} | {j.get('source')}")
        return 0

    if args.queue_cmd == "clear":
        for j in list(q.snapshot()):
            q.remove(j["id"])
        print("🧹 Đã xóa toàn bộ hàng đợi.")
        return 0

    if args.queue_cmd == "run":
        done_count = 0
        fail_count = 0
        while True:
            job = q.next_pending()
            if not job:
                break
            jid = job["id"]
            snap = job.get("config_snapshot") or {}
            q.update(jid, status="running")
            print(f"\n▶️ Đang chạy job {jid}: {job['source']} (form={snap.get('form')})")
            try:
                pipe = ReviewPipeline(ai_backend=snap.get("backend") or "")
                res = pipe.run_full(
                    source=job["source"],
                    form_name=snap.get("form") or "youtube_16x9_review",
                    voice_id=snap.get("voice_id") or "",
                    voice_provider=snap.get("voice_provider") or "",
                    voice_rate=snap.get("voice_rate"),
                    target_duration_sec=snap.get("duration"),
                    angle_hint=snap.get("angle") or "",
                )
                q.update(jid, status="done", output_path=res["output_mp4"])
                print(f"✅ Xong job {jid} -> {res['output_mp4']}")
                done_count += 1
            except Exception as exc:
                q.update(jid, status="failed", error=str(exc))
                print(f"❌ Job {jid} lỗi: {exc}")
                fail_count += 1
        print(f"\n🏁 Kết thúc hàng đợi: {done_count} thành công, {fail_count} lỗi.")
        return 0 if fail_count == 0 else 1

    return 1


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    default_form = str(cfg.get("default_form") or "youtube_16x9_review")

    p = argparse.ArgumentParser(prog="reviewvideo", description="ReviewVideo Pro — Adaptive AI Review CLI")
    p.add_argument("-v", "--verbose", action="store_true", help="Hiện log chi tiết")
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    p_run = sub.add_parser("run", help="Chạy tự động 1 lèo từ video nguồn -> kịch bản -> giọng đọc -> dựng hình 1:1")
    p_run.add_argument("source", help="Link YouTube hoặc đường dẫn file video local (.mp4/.mkv...)")
    p_run.add_argument("--form", default=default_form, help=f"Tên Form cấu hình (mặc định: {default_form})")
    p_run.add_argument("--voice", default="", help="Mã giọng đọc (VD: vi-VN-NamMinhNeural hoặc BV421_vivn_streaming)")
    p_run.add_argument("--provider", default="", choices=["", "edge", "capcut"], help="Nhà cung cấp giọng đọc")
    p_run.add_argument("--rate", type=float, default=None, help="Tốc độ đọc (VD: 1.05)")
    p_run.add_argument("--duration", type=float, default=None, help="Thời lượng mục tiêu (giây)")
    p_run.add_argument("--angle", default="", help="Gợi ý góc nhìn riêng (bỏ trống để AI tự sáng tạo)")
    p_run.add_argument("--mode", default="auto", choices=["auto", "chronological", "non_linear"], help="Chế độ dựng: auto / chronological (tuyến tính) / non_linear (phi tuyến tính cho video không tiếng)")
    p_run.add_argument("--fast-brain", action="store_true", help="Tiết kiệm quota: gộp bước kiểm duyệt (3 lần gọi CLI)")
    p_run.add_argument("--backend", default="", choices=["", "agy", "gemini", "openai"], help="AI backend")
    p_run.add_argument("--force", action="store_true", help="Ép AI viết lại từ đầu (không dùng cache)")
    p_run.set_defaults(func=cmd_run)

    # brain
    p_brain = sub.add_parser("brain", help="Chạy riêng Bộ óc AI 3-Pass để xem góc nhìn & kịch bản trước khi dựng")
    p_brain.add_argument("source", help="Link YouTube hoặc đường dẫn file video local")
    p_brain.add_argument("--form", default=default_form, help="Form để lấy cấu hình ngôn ngữ/thời lượng")
    p_brain.add_argument("--duration", type=float, default=None, help="Thời lượng mục tiêu (giây)")
    p_brain.add_argument("--angle", default="", help="Gợi ý góc nhìn riêng")
    p_brain.add_argument("--mode", default="auto", choices=["auto", "chronological", "non_linear"])
    p_brain.add_argument("--fast-brain", action="store_true")
    p_brain.add_argument("--backend", default="", choices=["", "agy", "gemini", "openai"])
    p_brain.add_argument("--force", action="store_true")
    p_brain.set_defaults(func=cmd_brain)

    # voices
    p_v = sub.add_parser("voices", help="Xem & tìm kiếm danh sách giọng đọc (Edge-TTS & CapCut TTS)")
    p_v.add_argument("--provider", default="all", choices=["all", "edge", "capcut"])
    p_v.add_argument("--search", default="", help="Từ khóa lọc (vd: vi, en, male, female, Nam)")
    p_v.add_argument("--online", action="store_true", help="Tải toàn bộ danh sách Edge-TTS online")
    p_v.add_argument("--limit", type=int, default=40)
    p_v.set_defaults(func=cmd_voices)

    # form
    p_f = sub.add_parser("form", help="Quản lý các Form video đa cấu hình & import mẫu từ CapCut")
    fsub = p_f.add_subparsers(dest="form_cmd", required=True)
    fsub.add_parser("list", help="Liệt kê các Form hiện có")
    f_show = fsub.add_parser("show", help="Xem chi tiết JSON của 1 Form")
    f_show.add_argument("name")
    f_imp = fsub.add_parser("import-capcut", help="Import mẫu từ CapCut PC (draft_content.json) thành Form")
    f_imp.add_argument("draft_path", help="Đường dẫn file draft_content.json hoặc thư mục project CapCut")
    f_imp.add_argument("--name", required=True, help="Tên Form mới cần lưu")
    p_f.set_defaults(func=cmd_form)

    # queue
    p_q = sub.add_parser("queue", help="Quản lý và chạy hàng đợi tự động nhiều video")
    qsub = p_q.add_subparsers(dest="queue_cmd", required=True)
    q_add = qsub.add_parser("add", help="Thêm video vào hàng đợi")
    q_add.add_argument("source", help="Link YouTube hoặc file local")
    q_add.add_argument("--form", default=default_form)
    q_add.add_argument("--voice", default="")
    q_add.add_argument("--provider", default="", choices=["", "edge", "capcut"])
    q_add.add_argument("--rate", type=float, default=None)
    q_add.add_argument("--duration", type=float, default=None)
    q_add.add_argument("--angle", default="")
    q_add.add_argument("--backend", default="", choices=["", "agy", "gemini", "openai"])
    qsub.add_parser("list", help="Xem danh sách hàng đợi")
    qsub.add_parser("run", help="Chạy tự động toàn bộ hàng đợi")
    qsub.add_parser("clear", help="Xóa toàn bộ hàng đợi")
    p_q.set_defaults(func=cmd_queue)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
