"""Auto-adaptive Viral Comedy Storytime & Witty Review Engine for ReviewVideo Pro.

Zero GUI clutter: automatically inspects subtitles, speech density, and visual profile to choose:
- `asmr_full_comedy`: For silent / ASMR / craft / haircut / low-dialogue videos -> unlocks the
  **80/20 Viral Comedy Storytime Engine**: 80% pure, continuous, laugh-out-loud everyday story
  (family drama, spouse budget hustle, petty chaos, imaginary dialogue, escalating lies & twists)
  playing over satisfying visual footage, with 20% razor-sharp "Visual Winks" at the 3-5 biggest
  on-screen moments so the story collides hilariously with the video!
- `story_witty_comedy`: For subtitled / movie / drama / story videos -> stays 100% faithful to real
  plot events from subtitles & visuals while layering deadpan inner monologue, witty exaggeration,
  relatable everyday comparisons, and sharp comedic callbacks.

All directives are written in clean native English (WAF-safe across XingchiAPI & AgentRouter)
and dynamically output 100% natively in any target `language` (en-US, es, fr, de, ja, ko, vi, ...).
"""

from __future__ import annotations

import json
from typing import Any


def resolve_creative_mode(
    comprehension: dict[str, Any] | None,
    narrative_mode: str = "",
) -> str:
    """Automatically classify whether the video should use 80/20 Comedy Storytime (`asmr_full_comedy`)
    or plot-faithful witty comedy (`story_witty_comedy`).
    """
    comp = comprehension if isinstance(comprehension, dict) else {}
    profile = (
        comp.get("content_profile")
        if isinstance(comp.get("content_profile"), dict)
        else (comp.get("video_profile") if isinstance(comp.get("video_profile"), dict) else {})
    )
    n_mode = str(narrative_mode or comp.get("narrative_mode") or "").strip().lower()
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
        return "asmr_full_comedy"
    if n_mode == "non_linear" and dlg_chars < 180:
        return "asmr_full_comedy"
    if speech_ratio > 0.0 and speech_ratio < 0.16 and dlg_chars < 180:
        return "asmr_full_comedy"
    if dlg_chars < 100 and n_mode != "chronological":
        return "asmr_full_comedy"
    return "story_witty_comedy"


def compute_story_driven_word_budget(
    comprehension: dict[str, Any] | None,
    creative_mode: str,
    gui_target_words: int,
    wps: float,
    final_speed: float = 1.2,
) -> tuple[int, int]:
    """Honor the user's GUI `% thời lượng` target (`gui_target_words`) 100% while protecting a >= 68s floor.

    Never shrinks or overrides the user's chosen duration; instead lets AI expand the invented comedy
    story (multi-act twists, imaginary dialogue, petty family drama, callbacks) to naturally fill
    the chosen runtime without robotic padding.
    Returns `(effective_target_words, soft_max_beats)`.
    """
    eff_speed = max(0.8, min(1.8, float(final_speed or 1.2)))
    min_words_floor = max(145, int(round(68.0 * eff_speed * max(2.2, wps))))
    eff_words = max(min_words_floor, int(gui_target_words))
    soft_max_beats = max(12, min(42, int(round(eff_words / 22.0))))
    return eff_words, soft_max_beats


def build_pass2_creative_directive(
    creative_mode: str,
    language: str,
    variant_history: list[dict[str, Any]] | None = None,
) -> str:
    """Build deep, native-English Pass 2 Storyroom directive (WAF-safe) for `{language}`."""
    prev_premises = [
        str(h.get("premise_tag") or h.get("angle") or "").strip()
        for h in (variant_history or [])[-5:]
        if isinstance(h, dict) and (h.get("premise_tag") or h.get("angle"))
    ]
    avoid_line = (
        f"- NEVER reuse or resemble these previous premises: {json.dumps(prev_premises, ensure_ascii=False)}.\n"
        if prev_premises
        else ""
    )

    if creative_mode == "asmr_full_comedy":
        return (
            "\n=== AUTO CREATIVE MODE: 80/20 VIRAL COMEDY STORYTIME (ASMR / CRAFT / LOW-DIALOGUE VIDEO) ===\n"
            f"- TARGET OUTPUT LANGUAGE: `{language}`. Think and write 100% natively in `{language}` using real everyday "
            f"humor, cultural idioms, and spoken TikTok/YouTube storytelling cadence of `{language}` (NEVER literal translation!).\n"
            "\n"
            "CORE PHILOSOPHY — THE 80/20 VIRAL STORYTIME FORMULA:\n"
            "- DO NOT force every beat to describe the video! Viewers stay for a WILD, HILARIOUS, CONTINUOUS STORY playing over "
            "satisfying visuals (haircut, restoration, cooking, ASMR, craft).\n"
            "- **80% PURE COMEDY STORY:** Invent a funny, messy, hyper-relatable everyday story with real stakes, petty family/couple/friend "
            "drama, secret schemes, overheard texts/calls, escalating lies, and a killer ending twist!\n"
            "- **20% CLEVER VISUAL WINKS:** Pick ONLY the 3-5 biggest visual moments in the video (e.g., the dramatic drop, the funny mask, "
            "the unexpected reveal) and make the story collide with what is on screen right at those moments for maximum laughs.\n"
            "\n"
            "STEP 1 — SCENE-FIRST OPEN-ENDED COMEDY BRAINSTORM (`candidate_premises` — ZERO PRESET TEMPLATES!):\n"
            "- FIRST, STUDY THE WHOLE VIDEO CAREFULLY: Who are the exact people on screen (age, gender, vibe, facial expressions, body language)? "
            "Where are they (dim massage parlor, stretching studio, street barbershop, chiropractic clinic, kitchen, garage, salon)? "
            "What is the funniest, most awkward, or most dramatic energy in those exact visuals?\n"
            "- STRICT RULE #1 (PROTAGONIST = THE PERSON ON SCREEN): NEVER write a boring 'me and my sister/friend watching this clip and betting' framing! "
            "The comedy story MUST be about the real-life situation, secret motive, and chaos of the ACTUAL PEOPLE ON SCREEN.\n"
            "- STRICT RULE #2 (ZERO CORNY PG SITCOM & ZERO RECYCLED TEMPLATES): Do NOT rely on any fixed list of cliches and NEVER write mild, "
            "wholesome, boring sitcom jokes (NO 'picking Mom up at the airport', NO 'bowling team', NO 'ID photo', NO polite family banter!).\n"
            "- UNLIMITED CREATIVE FREEDOM: Freely invent 3 COMPLETELY ORIGINAL, bold, street-smart, adult-funny everyday premises born DIRECTLY "
            "from the exact people, setting, and expressions you see in this video (for example, whatever fits THIS exact scene best—sneaking out "
            "from a spouse for a secret massage, regretting signing up for extreme stretching after talking big, awkward unspoken tension between "
            "client and worker, wild petty lies, secret hustles, embarrassing misunderstandings, or any fresh real-life absurdity that makes viewers laugh out loud!).\n"
            "- Pick the sharpest, funniest, most original premise with the best ending twist, and lock it into "
            "`chosen_premise`, `premise_tag`, `running_gag`, and `character_nicknames`.\n"
            f"{avoid_line}"
            "\n"
            "STEP 2 — STRICT DURATION HONOR (>= 80% OF USER TARGET) VIA MULTI-ACT STORYTELLING:\n"
            "- You MUST hit 80%-115% of the requested target word/duration budget (e.g., if user asks for 50% of source length, "
            "deliver 40%-55%, NEVER shrink it down to 10%-15%!).\n"
            "- For longer runtimes (3-8 min), expand the STORY (NOT visual descriptions!) into 4-5 hilarious chapters:\n"
            "  * Act 1 (The Bad Idea): The ridiculous situation + petty deal that starts it all.\n"
            "  * Act 2 (The Hustle): Specific funny numbers, secret bargaining, and overconfidence.\n"
            "  * Act 3 (Things Go Sideways): First visual wink + a sudden text/phone call/complication that wrecks the plan.\n"
            "  * Act 4 (The Escalating Lie): Doubling down with an even dumber excuse + second visual wink.\n"
            "  * Act 5 (The Karma Twist): Final visual reveal colliding with the hilarious consequence.\n"
            "\n"
            "STEP 3 — HOOK TEASE vs PAYOFF LOCK:\n"
            "- Open Beat 1 with an irresistible story hook (the craziest line of the comedy premise) over a 2.5-4s pre-climax tease shot "
            "(NEVER spoil the final payoff in Beat 1!). Keep the full climax shot intact for the body, and land the final Beat on the twist + result.\n"
        )

    return (
        "\n=== AUTO CREATIVE MODE: PLOT-FAITHFUL WITTY COMEDY (SUBTITLED / MOVIE / DRAMA VIDEO) ===\n"
        f"- TARGET OUTPUT LANGUAGE: `{language}`. Write 100% natively in `{language}` using sharp, natural everyday wit "
        f"and comedic timing of `{language}` culture (NEVER literal translation!).\n"
        "- STAY 100% FAITHFUL to every real plot event and fact from the subtitles and visuals (never contradict the real story), "
        "HOWEVER write like a top viral comedy commentator sitting on the couch with a friend:\n"
        "  * Layer hilarious deadpan inner monologue ('what they are secretly thinking right now').\n"
        "  * Drop sharp, relatable everyday comparisons (rent, bills, toxic bosses, petty family arguments).\n"
        "  * Build a recurring `running_gag` callback across the video that pays off on the final Beat.\n"
        f"{avoid_line}"
        "- Honor 80%-115% of the user's target duration; use a tense pre-climax tease for Beat 1 Hook so you NEVER steal the main climax shot from the body.\n"
    )


def build_pass3a_creative_directive(
    creative_mode: str,
    language: str,
    editorial_plan: dict[str, Any] | None = None,
) -> str:
    """Build deep Pass 3A Comedy Craft & Pattern-Only Style Bank directive."""
    plan = editorial_plan if isinstance(editorial_plan, dict) else {}
    premise = str(plan.get("chosen_premise") or plan.get("chosen_angle") or "").strip()
    running_gag = str(plan.get("running_gag") or "").strip()
    nicknames = plan.get("character_nicknames") or ""

    plan_anchor = ""
    if premise or running_gag or nicknames:
        plan_anchor = (
            f"LOCKED COMEDY STORY BIBLE:\n"
            f"- Core Story Premise: {premise}\n"
            f"- Running Gag / Callback: {running_gag}\n"
            f"- Character Nicknames: {json.dumps(nicknames, ensure_ascii=False) if isinstance(nicknames, (dict, list)) else nicknames}\n"
        )

    if creative_mode == "asmr_full_comedy":
        return (
            "\n=== 80/20 VIRAL COMEDY STORYTIME WRITER (STORY FIRST — ZERO CCTV DESCRIPTION!) ===\n"
            f"{plan_anchor}"
            f"- LANGUAGE: Write 100% natively in `{language}` using casual spoken contractions, punchy interruptions, and real human humor.\n"
            "\n"
            "COMEDY CRAFT RULES (FOLLOW EVERY SINGLE ONE):\n"
            "1. **THE PERSON ON SCREEN IS THE MAIN CHARACTER:** Tell the wild, shameless story ABOUT THE PERSON WE ARE LOOKING AT — NEVER break into a boring 'me and my sister watching this video' bet!\n"
            "2. **UNFILTERED, STREET-SMART HUMOR (ZERO CORNY PG SITCOM):** Write with real bite, absurdity, petty selfishness, shameless lies, and savage punchlines that make adults actually laugh out loud. NO wholesome/mild family sitcom jokes!\n"
            "3. **80% PURE CONTINUOUS STORY / 20% VISUAL WINKS:** Write the entire script as ONE hilarious, uninterrupted story "
            "someone would tell their friends over drinks. Do NOT break the story every beat to explain what the hands/scissors/tools are doing! "
            "On 80% of beats, let the footage simply roll smoothly forward underneath while you tell the wild hustle/catfish/revenge drama. "
            "On the 3-5 biggest visual moments (the big cut, the mask, the reveal), drop a sharp VISUAL WINK that ties the screen directly into your joke!\n"
            "4. **USE SPECIFIC PETTY DETAILS & REAL DIALOGUE:** Generic jokes die; specific details kill. Use exact funny numbers "
            "('$100 cash', '65 bucks hidden in his sock', '45 minutes before his Tinder date'), quoted back-and-forth dialogue ('He leaned in and whispered...', "
            "'Then his phone buzzed...'), and shameless human logic everyone instantly recognizes.\n"
            "5. **ESCALATION (RULE OF 3):** Every few beats, raise the stakes: shameless scheme -> awkward complication -> even dumber lie -> savage karma payoff. "
            "Never repeat the same joke or observation twice.\n"
            "6. **ZERO ROBOTIC FILLER:** Strictly FORBIDDEN to narrate obvious motions ('now he picks up the comb', 'the water runs down') "
            "or write cringe fake personal comments ('my lip is tickling', 'I could never do that').\n"
            "7. **FREE STORYTELLING RHYTHM:** Do NOT force choppy micro-beats. Let a great comedic setup breathe across 25-48 words on a smooth "
            "continuous sequence of shots, followed by a razor-sharp 8-14 word punchline beat.\n"
            "\n"
            "PATTERN-ONLY STYLE EXAMPLES (ABSORB THE VOICE, DIALOGUE & TIMING — NEVER COPY THESE SAMPLE PLOTS!):\n"
            "  * [Opening Hook — Instant Petty Stakes]: 'So his wife handed him a hundred bucks cash and said, please, come home looking like a human being. "
            "Naturally, he walked straight into the shop and asked for the forty-dollar special so he could keep sixty for wings with the boys.'\n"
            "  * [Pure Story Beat — Zero Visual Play-by-Play]: 'The plan was bulletproof. Except he forgot one tiny detail: his wife has push notifications "
            "turned on for the joint card, and he accidentally tapped it for a three-dollar soda next door.'\n"
            "  * [Visual Wink — Story Collides With Screen]: 'Right as his phone lit up with a text saying send me a selfie right now, the barber swiped "
            "half his beard onto the floor in one brick. Brother cannot even unlock his own FaceID anymore.'\n"
            "  * [Karma Twist Ending]: 'He walked out looking like a million bucks, tipped the barber the exact sixty dollars he tried to hide, "
            "and still had to explain to his wife why he smelled like lavender instead of wings.'\n"
        )

    return (
        "\n=== PLOT-FAITHFUL WITTY STORYTELLER (REAL PLOT + DEADPAN COMEDY) ===\n"
        f"{plan_anchor}"
        f"- LANGUAGE: Write 100% natively in `{language}` (casual spoken rhythm, contractions, sharp punchlines, zero robotic summary).\n"
        "\n"
        "COMEDY COMMENTARY RULES:\n"
        "1. **100% FAITHFUL PLOT + HILARIOUS PERSONALITY:** Keep every real story event, name, and outcome true to `dialogue_snippets` and `visual_summary`, "
        "but narrate it like a hilarious friend roasting the characters on the couch.\n"
        "2. **DEADPAN INNER MONOLOGUE & RELATABLE COMPARISONS:** Reveal what characters are *obviously* thinking behind their poker faces, "
        "compare dramatic movie moments to painfully relatable everyday life (rent, bills, stubborn bosses, petty arguments), and weave in your `running_gag`.\n"
        "3. **CLEAR LINE BETWEEN FACT & JOKE:** Phrase your comedic guesses/inner monologue clearly as witty commentary so the viewer always follows the true plot.\n"
        "4. **ZERO CCTV DESCRIPTION:** Never narrate mundane gestures ('he raises his hand', 'he looks left') unless it sets up a punchline.\n"
        "\n"
        "PATTERN-ONLY STYLE EXAMPLE (LEARN THE DEADPAN TIMING ONLY — NEVER COPY THIS LINE!):\n"
        "  * 'Look at his face right there. That is not confidence. That is a man quietly doing math on how much rent he has left before Friday.'\n"
    )


def build_pass3b_trim_directive(creative_mode: str, language: str) -> str:
    """Build Pass 3B directive: preserve comedy & >=80% target duration, rewrite dull beats into funnier escalations."""
    mode_note = (
        "This is an 80/20 Viral Comedy Storytime script — PROTECT the invented comedy story, petty dialogue, nicknames, and running gag! "
        "NEVER strip the story out or turn it back into a boring description of what the hands/tools are doing."
        if creative_mode == "asmr_full_comedy"
        else "This is a Plot-Faithful Witty Comedy script — keep real plot facts accurate AND preserve the sharp comedic inner monologue & roast voice."
    )
    return (
        f"\n- COMEDY PRESERVATION: {mode_note}\n"
        "- REWRITE DULL BEATS INSTEAD OF SHRINKING RUNTIME: NEVER drop beats if doing so would shrink the script below 80% of the user's target duration! "
        "Whenever a middle beat sounds boring, repetitive, or too much like a visual description, REWRITE its `narration` in `patches` into a funnier "
        "story escalation, quoted dialogue, petty twist, or callback instead of deleting it.\n"
        "- OPTIONAL TRIM (`drop_beat_ids`): ONLY drop a redundant beat (max 20% of beats; NEVER Beat 1 Hook or the final Beat) when the script is ALREADY "
        "above target words — and whenever you drop Beat `k`, patch Beat `k+1` if needed so there are zero broken story transitions.\n"
        f"- Keep all patched lines 100% native in `{language}`, punchy, and genuinely funny.\n"
    )
