"""Auto-adaptive Content Router & Scene-Locked Situational Comedy Engine for ReviewVideo Pro.

Routes each video automatically after Vision + Transcript comprehension into 3 distinct tracks:
1. `scene_locked_comedy` (Silent / ASMR / haircut / spa / craft / low-dialogue videos):
   - **Scene-Locked Situational Fiction ("Bịa Tại Hiện Trường")**: Invents a hilarious, escalating
     in-room situation (ego upgrade regret, wallet panic, unspoken awkwardness, point-of-no-return
     treatments, soul-leaving-body moments) happening **100% RIGHT INSIDE THE VISIBLE ROOM** between
     the exact people on screen.
   - **Strict On-Screen Stage Lock**: ZERO off-screen side plots (never rambles about moving couches,
     sibling brunch bets, or events at another location). Every single beat's comedy escalation is
     triggered directly by what appears or changes on screen in that beat's `shot_ids`.
2. `story_witty_comedy` (Subtitled / movie / drama / dialogue videos where humor fits):
   - Stays 100% faithful to real plot events and dialogue while layering sharp deadpan inner
     monologue, relatable comparisons anchored to visible reactions, and comedic callbacks.
3. `serious_narrative` (Genuinely serious / tragic / investigative / educational videos with `humor_allowed=False`):
   - High-retention human storytelling or analytical commentary matching `story_archetype` and
     `recommended_tone` without forced jokes or fictional comedy premises.

All directives are written in clean, WAF-safe native English (compatible with XingchiAPI & AgentRouter)
and instruct the model to think and write 100% natively in target `language`.
"""

from __future__ import annotations

import json
import re
from typing import Any

_SERIOUS_TOPIC_KEYWORDS: tuple[str, ...] = (
    "tragedy", "tragic", "funeral", "bereavement", "death", "fatal", "murder", "homicide",
    "crime", "true crime", "disaster", "catastrophe", "war", "memorial", "mourning",
    "cancer", "terminal", "autopsy", "missing person", "kidnap", "horror", "terror",
    "bi kịch", "tang lễ", "tử vong", "án mạng", "thảm họa", "chiến tranh", "đau thương",
    "bệnh hiểm nghèo", "tai nạn nghiêm trọng", "kinh dị nặng", "tội phạm", "mất tích",
)

_LIFESTYLE_ASMR_EXEMPT_KEYWORDS: tuple[str, ...] = (
    "asmr", "barber", "haircut", "salon", "spa", "wellness", "relax", "personal care",
    "craft", "restoration", "cooking", "food", "diy", "tattoo", "chiropractic", "stretch",
    "cắt tóc", "gội đầu", "thư giãn", "chăm sóc", "làm đẹp", "nấu ăn", "ẩm thực", "thủ công",
    "phục chế", "kéo giãn", "bẻ khớp",
)


def is_truly_serious_content(comprehension: dict[str, Any] | None) -> bool:
    """Return True ONLY when humor must be turned off for genuinely serious, tragic, or purely educational content.

    Prevents quiet/relaxing ASMR, haircut, spa, or craft videos from accidentally losing their
    Scene-Locked Comedy punch just because Vision tagged their raw mood as calm (`humor_allowed=False`).
    """
    comp = comprehension if isinstance(comprehension, dict) else {}
    profile = (
        comp.get("content_profile")
        if isinstance(comp.get("content_profile"), dict)
        else (comp.get("video_profile") if isinstance(comp.get("video_profile"), dict) else {})
    )
    story_bible = comp.get("story_bible") if isinstance(comp.get("story_bible"), dict) else {}

    humor_flag = profile.get("humor_allowed")
    genre_blob = " ".join(
        str(x or "")
        for x in (
            profile.get("detected_genre"),
            profile.get("sub_genre"),
            profile.get("core_premise"),
            profile.get("recommended_tone"),
            story_bible.get("core_premise"),
        )
    ).lower()
    archetype = str(
        story_bible.get("story_archetype") or profile.get("story_archetype") or ""
    ).strip().lower()

    has_serious_kw = any(kw in genre_blob for kw in _SERIOUS_TOPIC_KEYWORDS)
    is_lifestyle_asmr = any(kw in genre_blob for kw in _LIFESTYLE_ASMR_EXEMPT_KEYWORDS)

    if has_serious_kw and not is_lifestyle_asmr:
        return True

    if humor_flag is False:
        if is_lifestyle_asmr:
            return False
        if archetype in ("explainer_guide", "storytelling_doc"):
            return True
        audio_type = str(profile.get("source_audio_type") or "").strip().lower()
        n_mode = str(comp.get("narrative_mode") or profile.get("narrative_mode") or "").strip().lower()
        if audio_type != "silent_or_music" or n_mode == "chronological":
            return True

    return False


def is_scene_locked_comedy_mode(creative_mode: str) -> bool:
    """Check if `creative_mode` is `scene_locked_comedy` (or legacy alias `asmr_full_comedy`)."""
    return str(creative_mode or "").strip().lower() in ("scene_locked_comedy", "asmr_full_comedy")


def resolve_creative_mode(
    comprehension: dict[str, Any] | None,
    narrative_mode: str = "",
) -> str:
    """Route video to `serious_narrative`, `scene_locked_comedy`, or `story_witty_comedy`."""
    comp = comprehension if isinstance(comprehension, dict) else {}
    if is_truly_serious_content(comp):
        return "serious_narrative"

    profile = (
        comp.get("content_profile")
        if isinstance(comp.get("content_profile"), dict)
        else (comp.get("video_profile") if isinstance(comp.get("video_profile"), dict) else {})
    )
    n_mode = str(narrative_mode or comp.get("narrative_mode") or profile.get("narrative_mode") or "").strip().lower()
    audio_type = str(profile.get("source_audio_type") or "").strip().lower()

    groups = comp.get("shot_groups") if isinstance(comp.get("shot_groups"), list) else []
    dlg_chars = 0
    for g in groups:
        if isinstance(g, dict):
            dlg = str(g.get("dialogue_snippets") or "").strip()
            if dlg:
                dlg_chars += len(dlg)

    speech_ratio = float(comp.get("speech_ratio") or profile.get("speech_ratio") or 0.0)
    if audio_type == "silent_or_music":
        return "scene_locked_comedy"
    if n_mode == "non_linear" and dlg_chars < 180:
        return "scene_locked_comedy"
    if speech_ratio > 0.0 and speech_ratio < 0.16 and dlg_chars < 180:
        return "scene_locked_comedy"
    if dlg_chars < 100 and n_mode != "chronological":
        return "scene_locked_comedy"
    return "story_witty_comedy"


def compute_story_driven_word_budget(
    comprehension: dict[str, Any] | None,
    creative_mode: str,
    gui_target_words: int,
    wps: float,
    final_speed: float = 1.2,
) -> tuple[int, int]:
    """Honor the user's GUI `% thời lượng` target (`gui_target_words`) 100% while protecting a >= 68s floor."""
    eff_speed = max(0.8, min(1.8, float(final_speed or 1.2)))
    min_words_floor = max(145, int(round(68.0 * eff_speed * max(2.2, wps))))
    eff_words = max(min_words_floor, int(gui_target_words))
    soft_max_beats = max(12, min(42, int(round(eff_words / 22.0))))
    return eff_words, soft_max_beats


def build_pass2_creative_directive(
    creative_mode: str,
    language: str,
    variant_history: list[dict[str, Any]] | None = None,
    comprehension: dict[str, Any] | None = None,
) -> str:
    """Build WAF-safe Pass 2 Editorial Strategist directive matched to the resolved creative track."""
    prev_premises = [
        str(h.get("premise_tag") or h.get("angle") or "").strip()
        for h in (variant_history or [])[-5:]
        if isinstance(h, dict) and (h.get("premise_tag") or h.get("angle"))
    ]
    avoid_line = (
        f"- NEVER reuse or resemble these previous premises/angles: {json.dumps(prev_premises, ensure_ascii=False)}.\n"
        if prev_premises
        else ""
    )

    if creative_mode == "serious_narrative":
        comp = comprehension if isinstance(comprehension, dict) else {}
        prof = comp.get("content_profile") if isinstance(comp.get("content_profile"), dict) else {}
        sb = comp.get("story_bible") if isinstance(comp.get("story_bible"), dict) else {}
        rec_tone = str(prof.get("recommended_tone") or "engaging, insightful, human").strip()
        arch = str(sb.get("story_archetype") or prof.get("story_archetype") or "storytelling_doc").strip()
        return (
            "\n=== AUTO CREATIVE MODE: HIGH-RETENTION SERIOUS / ANALYTICAL STORYTELLING ===\n"
            f"- TARGET OUTPUT LANGUAGE: `{language}`. Think and write 100% natively in `{language}`.\n"
            f"- DETECTED ARCHETYPE: `{arch}` | RECOMMENDED TONE: `{rec_tone}`.\n"
            "- STRICT TONE RESPECT: Humor is DISABLED for this topic. Do NOT force jokes, sarcasm, silly nicknames, "
            "or invented comedy premises (`running_gag` and `character_nicknames` MUST be empty strings `\"\"`).\n"
            "- STAY 100% FAITHFUL to verified facts, transcript quotes, and real visual evidence. Build retention through "
            "a sharp curiosity question, clear cause-and-effect stakes, vivid human insight, and an impactful ending payoff.\n"
            f"{avoid_line}"
            "- Honor 80%-115% of the user's target duration.\n"
        )

    if is_scene_locked_comedy_mode(creative_mode):
        return (
            "\n=== AUTO CREATIVE MODE: SCENE-LOCKED SITUATIONAL COMEDY (100% ON-SCREEN STAGE LOCK) ===\n"
            f"- TARGET OUTPUT LANGUAGE: `{language}`. Think and write 100% natively in `{language}` using sharp everyday "
            f"spoken humor, cultural idioms, and viral storytelling rhythm of `{language}` (NEVER literal translation!).\n"
            "\n"
            "CORE PHILOSOPHY — INVENT THE IN-ROOM COMEDY, LOCK 100% TO THE VISUALS:\n"
            "- Because this video has little or no dialogue, pure physical play-by-play ('now she places her hands', 'now she lifts a towel') "
            "is BORING. You MUST invent a hilarious human situation, inner monologue, unspoken tension, and escalating regret!\n"
            "- **HARD RULE #1 — ON-SCREEN STAGE LOCK (ZERO OFF-SCREEN RAMBLING!):**\n"
            "  * 100% of your invented story MUST happen **RIGHT HERE, INSIDE THIS EXACT ROOM/SETTING, BETWEEN THE EXACT PEOPLE ON SCREEN**!\n"
            "  * Do NOT invent off-screen storylines, distant locations, or off-camera characters doing things elsewhere "
            "(NO 'moving a 9-foot couch on the third floor', NO 'brothers renting a van', NO 'Sunday brunch hair challenge with her sister', "
            "NO long off-screen subplot that ignores what our eyes are looking at!).\n"
            "  * If the viewer looks at the screen at ANY second, your joke MUST be about what is happening to THAT person in THAT chair/room right now!\n"
            "\n"
            "- **HARD RULE #2 — VISUAL-TRIGGERED ESCALATION (SCENE CHANGE = COMEDY ESCALATION):**\n"
            "  * Study the exact sequence of `shot_groups` from start to finish first (the chair/setup, the person's motionless or tense face, "
            "the tools/towels/Techniques, the sudden intense moves, and the final room/reveal).\n"
            "  * Brainstorm 3 distinct **In-Room Situational Premises** in `candidate_premises` born directly from those exact visuals "
            "(for example: impulsively nodding 'yes' to the 'Deluxe VIP package' out of ego without asking the price and silently calculating his bank balance "
            "as each new step locks him in deeper; walking in for a quick 15-minute trim only to get trapped in an endless multi-stage deluxe routine he is too polite "
            "to cancel; talking tough before an intense session and pretending to be relaxed while his soul leaves his body).\n"
            "  * Every act/chapter of the story MUST escalate **because of the next visual stage on screen** (e.g., giant white sheet covers him = official point of no return, "
            "cannot even sit up to cancel now; intense grip/pull = soul and paycheck leaving his body; lighting/room change at the end = dragged straight into VIP round two!).\n"
            f"{avoid_line}"
            "\n"
            "- **STEP 2 — STRICT DURATION HONOR (>= 80% OF USER TARGET) VIA VISUAL CHAPTERS:**\n"
            "  * Hit 80%-115% of the requested target word/duration budget.\n"
            "  * Structure `sections` across the real progression of `shot_groups`: Opening Tease Hook (pre-climax visual) -> "
            "The Impulsive Decision / Ego Setup (early setup shots) -> Silent Regret & Mental Math (first hands-on shots) -> "
            "Point of No Return (mid-video transition/covering/tool upgrade) -> Soul-Leaving-Body Peak (Tier S intense action shots) -> "
            "The Hilarious Final Outcome (ending shots/reveal).\n"
        )

    return (
        "\n=== AUTO CREATIVE MODE: PLOT-FAITHFUL WITTY COMMENTARY (SUBTITLED / STORY VIDEO) ===\n"
        f"- TARGET OUTPUT LANGUAGE: `{language}`. Write 100% natively in `{language}` using sharp, natural everyday wit "
        f"and comedic timing of `{language}` culture (NEVER literal translation!).\n"
        "- STAY 100% FAITHFUL to every real plot event, motive, and fact from the subtitles and visuals (NEVER invent fake off-screen subplots "
        "or contradict the real story!), WHILE narrating like a razor-sharp, entertaining friend watching right beside the viewer:\n"
        "  * Layer hilarious deadpan inner monologue ('what that face is obviously thinking right now').\n"
        "  * Drop quick, relatable everyday comparisons anchored directly to the exact action/reaction on screen.\n"
        "  * Build a recurring `running_gag` callback born from a real detail in the video that pays off on the final Beat.\n"
        f"{avoid_line}"
        "- Honor 80%-115% of the user's target duration; use a tense pre-climax tease for Beat 1 Hook so you NEVER steal the main climax payoff from the body.\n"
    )


def build_pass3a_creative_directive(
    creative_mode: str,
    language: str,
    editorial_plan: dict[str, Any] | None = None,
) -> str:
    """Build WAF-safe Pass 3A Beat-Writing directive strictly locking narration to each beat's `shot_ids`."""
    plan = editorial_plan if isinstance(editorial_plan, dict) else {}
    premise = str(plan.get("chosen_premise") or plan.get("chosen_angle") or "").strip()
    running_gag = str(plan.get("running_gag") or "").strip()
    nicknames = plan.get("character_nicknames") or ""

    if creative_mode == "serious_narrative":
        return (
            "\n=== HIGH-RETENTION SERIOUS / ANALYTICAL STORYTELLER (100% FACT & TONE FAITHFUL) ===\n"
            f"- Core Editorial Angle: {premise}\n"
            f"- LANGUAGE: Write 100% natively in `{language}` with natural spoken flow, vivid clarity, and authentic human presence.\n"
            "- STRICT RULES:\n"
            "  1. Keep 100% fidelity to `dialogue_snippets`, `story_bible`, and `visual_summary` — zero invented facts, zero forced jokes or sarcasm.\n"
            "  2. Build momentum through curiosity, sharp insight, cause-and-effect transitions, and emotional precision.\n"
            "  3. Never narrate robotic CCTV descriptions ('a man sits in front of a microphone', 'he raises his hand').\n"
        )

    plan_anchor = ""
    if premise or running_gag or nicknames:
        plan_anchor = (
            "LOCKED IN-ROOM COMEDY BIBLE:\n"
            f"- In-Room Premise: {premise}\n"
            f"- Running Callback: {running_gag}\n"
            f"- On-Screen Nicknames: {json.dumps(nicknames, ensure_ascii=False) if isinstance(nicknames, (dict, list)) else nicknames}\n"
        )

    if is_scene_locked_comedy_mode(creative_mode):
        return (
            "\n=== SCENE-LOCKED SITUATIONAL COMEDY WRITER (INVENT IN-ROOM HUMOR — 100% ANCHORED TO EVERY SHOT!) ===\n"
            f"{plan_anchor}"
            f"- LANGUAGE: Write 100% natively in `{language}` using casual spoken rhythm, punchy timing, and real human humor.\n"
            "\n"
            "THE 6 GOLDEN RULES OF SCENE-LOCKED COMEDY (FOLLOW EVERY SINGLE ONE):\n"
            "1. **100% ON-SCREEN STAGE LOCK (NO OFF-SCREEN RAMBLING!):**\n"
            "   Every single sentence MUST be about the exact people, room, chair, tools, posture, and actions visible on screen! "
            "Never ramble about off-screen locations, moving couches, rented vans, brunch wagers, or invisible relatives doing things elsewhere.\n"
            "2. **EVERY BEAT MUST HOOK INTO ITS OWN `shot_ids` (`VISUAL -> COMEDY INTERPRETATION`):**\n"
            "   Never treat the video as ignored background wallpaper, and never read dry spa-brochure CCTV descriptions! "
            "Instead, take the **exact visual detail in THIS beat's `shot_ids`** and twist it into hilarious in-room psychology, ego regret, or silent panic:\n"
            "   * *Visual: oversized leather reclining chair & attendant stepping in* -> 'The second his back hit a leather chair the size of a studio apartment, he knew this was not a ten-dollar trim. Then she asked if he wanted the Deluxe VIP Special, his ego answered before his wallet could object.'\n"
            "   * *Visual: customer lying completely motionless while hands work on his arm* -> 'Look how still he is. That is not deep meditation—that is a man staring at the ceiling silently calculating whether his debit card will clear or if he has to call his wife to bail him out.'\n"
            "   * *Visual: giant white sheet lifted and draped completely over him* -> 'And there goes the giant white sheet from neck to toe. That right there is the official point of no return—even if he wanted to cancel the upgrade now, he is tucked in like a burrito with zero escape route.'\n"
            "   * *Visual: intense grip/pull on his foot or darkened green VIP room at the end* -> 'Before he can even recover, they do not even let him go home—they wheel him straight into the green-lit VIP room in the back for round two. Came in for a fifteen-minute neck trim, now he is basically an overnight inpatient.'\n"
            "   *(Absorb this exact SCENE-LOCKED craft & comedic voice — NEVER copy sample lines verbatim; build 100% from THIS video's actual `visual_summary`!)*\n"
            "3. **CONTINUOUS ESCALATING STORY ARC (ROTATE COMEDIC ANGLES — NO ONE-JOKE FATIGUE!):**\n"
            "   Each beat flows naturally from the previous beat as ONE continuous in-room saga, AND shifts to a FRESH comedic angle as the visuals progress "
            "(impulsive ego start -> silent wallet math -> trapped too deep to cancel -> sudden physical shock -> hilarious final state). "
            "NEVER hammer the exact same single metaphor (e.g., repeating 'job/shift/supervisor/promoted' in every single beat) across the whole script!\n"
            "4. **SPECIFIC HUMAN DETAILS & IMAGINED IN-ROOM THOUGHTS:**\n"
            "   Use crisp specific numbers, relatable pride/politeness traps ('too awkward to speak up mid-treatment', 'nodding like he totally knew this step was included'), and brief in-room exchanges.\n"
            "5. **ZERO CCTV BROCHURE BOREDOM:**\n"
            "   NEVER write flat, humorless descriptions ('next she spreads a white cloth to keep him warm', 'now we see a foot treatment sequence'). Every visual observation MUST carry a comedic punch or human motive!\n"
            "6. **NATURAL BREATHING RHYTHM:**\n"
            "   Match beat word count naturally to the real `clean_duration_sec` of the chosen `shot_ids` (let rich multi-shot sequences breathe across 25-45 words, punctuated by sharp 10-16 word reaction beats).\n"
        )

    return (
        "\n=== PLOT-FAITHFUL WITTY STORYTELLER (100% REAL PLOT + SHARP ON-SCREEN WIT) ===\n"
        f"{plan_anchor}"
        f"- LANGUAGE: Write 100% natively in `{language}` (casual spoken rhythm, contractions, sharp punchlines, zero robotic summary).\n"
        "\n"
        "COMEDY COMMENTARY RULES:\n"
        "1. **100% FAITHFUL PLOT + HILARIOUS PERSONALITY:** Keep every real story event, name, motive, and outcome true to `dialogue_snippets` and `visual_summary` "
        "(ZERO invented off-screen subplots!), while narrating like a sharp, funny friend roasting the situation on the couch.\n"
        "2. **DEADPAN INNER MONOLOGUE & VISUAL-ANCHORED COMPARISONS:** Decode what characters are obviously thinking behind their expressions on screen, "
        "compare dramatic moments to relatable everyday life, and weave in your `running_gag` naturally.\n"
        "3. **CLEAR LINE BETWEEN FACT & WIT:** Phrase comedic reads clearly as commentary so the viewer follows 100% of the true plot without confusion.\n"
        "4. **ZERO CCTV DESCRIPTION:** Never narrate mundane gestures ('he raises his hand', 'he looks left') unless directly setting up a punchline.\n"
    )


def build_pass3b_trim_directive(creative_mode: str, language: str) -> str:
    """Build Pass 3B Self-Critic directive enforcing visual grounding, tone fidelity, and >=80% target duration."""
    if creative_mode == "serious_narrative":
        mode_note = (
            "This is a SERIOUS / ANALYTICAL script (`humor_allowed=False`) — strip out any inappropriate jokes, "
            "sarcasm, or invented fiction while keeping the narration vivid, human, and high-retention."
        )
    elif is_scene_locked_comedy_mode(creative_mode):
        mode_note = (
            "This is a SCENE-LOCKED SITUATIONAL COMEDY script — AUDIT EVERY BEAT FOR TWO FLAWS AND FIX BOTH:\n"
            "  (a) **OFF-SCREEN RAMBLING FIX:** If ANY beat rambles about off-screen locations/events/characters not visible in `vis` "
            "(e.g., moving couches elsewhere, brunch wagers, unrelated side stories), REWRITE its `narration` in `patches` so the comedy "
            "happens 100% INSIDE the visible room and hooks directly into that beat's `vis` visual action!\n"
            "  (b) **BLAND CCTV FIX:** If ANY beat sounds like a dry spa/barber brochure merely describing hand motions without humor, "
            "REWRITE it into funny in-room inner monologue, ego regret, or situational escalation anchored to `vis`!"
        )
    else:
        mode_note = (
            "This is a PLOT-FAITHFUL WITTY COMEDY script — keep 100% of real plot facts from `dlg`/`vis` accurate "
            "(remove any invented off-screen fiction) while sharpening deadpan inner monologue and witty commentary."
        )

    return (
        f"\n- CREATIVE & GROUNDING AUDIT: {mode_note}\n"
        "- REWRITE FLAWED BEATS INSTEAD OF SHRINKING RUNTIME: NEVER drop beats if doing so would shrink the script below 80% of the user's target duration! "
        "Rewrite weak, bland, or off-screen rambling beats in `patches` so every beat stays funny AND visually locked.\n"
        "- OPTIONAL TRIM (`drop_beat_ids`): ONLY drop a truly redundant beat (max 20% of beats; NEVER Beat 1 Hook or the final Beat) when the script is ALREADY "
        "above target words — and patch Beat `k+1` if needed so transitions stay seamless.\n"
        f"- Keep all patched lines 100% native in `{language}`, natural, and clean of AI clichés.\n"
    )
