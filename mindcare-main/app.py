"""MindCare AI - Local-First Mental Wellness Support Chatbot.

A calm, local-first Streamlit chatbot powered by Ollama featuring a
ChatGPT-inspired light interface, mood check-ins, interactive step-by-step
wellness activities, context-aware AI conversation, and crisis safety detection.
"""

from __future__ import annotations

from datetime import datetime
import html
import json
import re
import uuid

import requests
import streamlit as st

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_MODEL_PREFERENCES = (
    "qwen2.5:3b",
    "qwen2.5:1.5b",
    "llama3.1:8b",
    "llama3.2",
    "mistral",
    "gemma2",
)
EMBEDDING_MODEL_MARKERS = ("embed", "minilm", "bge-", "e5-")
MAX_HISTORY_MESSAGES = 16

LEAF_SVG = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none"
     xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M19.5 4.5C12.5 4.5 6.5 8.2 5.2 15.2C4.9 16.8 5.2 18.2 5.8 19.2
           C6.8 19.8 8.2 20.1 9.8 19.8C16.8 18.5 20.5 12.5 19.5 4.5Z"
        fill="#E6F4EC" stroke="#2D7A58" stroke-width="1.7"
        stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M5.5 19.5C8.5 16.2 12 12.8 16.5 8.5"
        stroke="#2D7A58" stroke-width="1.7" stroke-linecap="round"/>
</svg>
"""

WELCOME_SUGGESTIONS = [
    ("How can I manage stress?", "Practical ways to ease daily pressure"),
    ("I feel anxious.", "Grounding and calm next steps"),
    ("Help me improve my sleep.", "Gentle evening wind-down ideas"),
    ("I need motivation.", "Small, manageable ways to restart"),
    ("Suggest a breathing exercise.", "A short, comfortable breathing reset"),
    ("Give me a simple yoga routine.", "Gentle, optional movement ideas"),
]

MOOD_DATA: dict[str, dict] = {
    "Happy": {
        "icon": "☀️",
        "acknowledgment": (
            "It is wonderful to hear you are feeling happy. People experience positive "
            "moments in different ways, and you can choose whether to savour this feeling "
            "quietly or build on it gently."
        ),
        "suggestions": [
            "Write down something positive from today",
            "Maintain healthy daily routines",
            "Enjoy a favourite hobby",
            "Try comfortable physical activity",
            "Practise gratitude if it feels helpful",
        ],
    },
    "Calm": {
        "icon": "🌿",
        "acknowledgment": (
            "Feeling calm can be a welcome space to breathe. Everyone experiences calm "
            "differently—if you would like, we can explore ways to protect that steadiness "
            "or simply chat."
        ),
        "suggestions": [
            "Write down something positive or meaningful",
            "Maintain supportive routines at your own pace",
            "Enjoy a quiet hobby or creative activity",
            "Try light, comfortable movement",
            "Practise a brief gratitude reflection if useful",
        ],
    },
    "Neutral": {
        "icon": "🌤️",
        "acknowledgment": (
            "Feeling neutral or steady is completely valid. You do not need a strong "
            "emotion to check in—tell me what you would like to focus on today."
        ),
        "suggestions": [
            "Share what is on your mind or plan your day",
            "Explore a general wellness or self-care idea",
            "Try a short stretch or mindful break",
        ],
    },
    "Stressed": {
        "icon": "🌊",
        "acknowledgment": (
            "Feeling stressed can feel heavy, and it shows up differently for everyone—"
            "sometimes in racing thoughts, tension, or feeling rushed. We can take things "
            "one small step at a time."
        ),
        "suggestions": [
            "Comfortable slow breathing exercise",
            "Short, relaxed walk",
            "Gentle neck and shoulder stretching",
            "Short 5-minute relaxation break",
            "Break current tasks into smaller steps",
        ],
    },
    "Anxious": {
        "icon": "🍃",
        "acknowledgment": (
            "Anxiety can feel unsettling and exhausting, and everyone experiences it in "
            "their own way. If you feel comfortable, we can try grounding in the present "
            "moment or talk through what is worrying you."
        ),
        "suggestions": [
            "5-4-3-2-1 sensory grounding exercise",
            "Gentle stretching to release tension",
            "Comfortable, unhurried breathing",
            "Reach out to a trusted person",
            "Prepare a simple, low-pressure plan",
        ],
    },
    "Sad / Low": {
        "icon": "🌧️",
        "acknowledgment": (
            "I hear that you are feeling sad or low right now. Low moods can feel quiet, "
            "heavy, or hard to explain, and you do not have to force positivity. Would you "
            "like to share more, or look at one very gentle idea?"
        ),
        "suggestions": [
            "Listen to favourite comforting music",
            "Try a low-effort, enjoyable hobby",
            "Spend a few minutes outdoors if comfortable",
            "Connect with someone you trust",
            "Choose one small, kind self-care step",
        ],
    },
    "Angry / Frustrated": {
        "icon": "🔥",
        "acknowledgment": (
            "Feeling angry or frustrated is a natural human response when things feel "
            "unfair, blocked, or overwhelming. Everyone handles frustration differently—"
            "taking a brief pause can help give you room before deciding what to do next."
        ),
        "suggestions": [
            "Take a brief pause before reacting",
            "Move to a safe, comfortable space",
            "Try a comfortable slow exhale",
            "Take a gentle walk if appropriate",
            "Express thoughts privately through writing",
        ],
    },
    "Tired": {
        "icon": "🌙",
        "acknowledgment": (
            "Being tired makes even small tasks feel much harder. Whether it is physical "
            "fatigue or mental exhaustion, be gentle with yourself right now."
        ),
        "suggestions": [
            "Take a short, genuine rest break",
            "Drink a glass of water",
            "Try very light stretching if comfortable",
            "Postpone or reduce non-essential tasks",
            "Support a calm evening sleep routine",
        ],
    },
    "Lonely": {
        "icon": "🤍",
        "acknowledgment": (
            "Loneliness can ache, even when people are around. Everyone experiences "
            "loneliness differently, and I am here to talk with you while we explore "
            "comfortable ways to feel a bit more connected."
        ),
        "suggestions": [
            "Send a brief message to someone you trust",
            "Talk with a supportive friend or family member",
            "Spend time on an engaging hobby",
            "Consider a low-pressure community or club activity",
            "Plan time around supportive people",
        ],
    },
    "Overwhelmed": {
        "icon": "🧩",
        "acknowledgment": (
            "When too many things pile up at once, everything can feel urgent. We do not "
            "have to solve all of it right now—just identifying one tiny starting point "
            "can help ease the pressure."
        ),
        "suggestions": [
            "Identify just one top priority",
            "Break one large task into tiny steps",
            "Step away for a short break",
            "Try a calm two-minute reset",
            "Focus on one manageable next step",
        ],
    },
}

WELLNESS_ACTIVITIES: dict[str, dict] = {
    "Breathing Exercises": {
        "duration": "1–2 minutes",
        "summary": "A gentle extended-exhale breathing rhythm to help your body settle.",
        "steps": [
            "Sit or lie in a comfortable position and let your shoulders drop.",
            "Inhale gently through your nose for a soft count of 4 (no need to force a deep breath).",
            "Exhale slowly and comfortably through your mouth or nose for a count of 5 or 6.",
            "Repeat for 4 to 6 unhurried rounds, keeping the rhythm natural.",
            "Return to your normal breathing and notice how your body feels.",
        ],
        "caution": (
            "This activity is completely optional and not a medical treatment. Keep your "
            "breathing light and comfortable—stop right away if you feel dizzy, "
            "lightheaded, or short of breath."
        ),
    },
    "5-4-3-2-1 Grounding Exercise": {
        "duration": "2–3 minutes",
        "summary": "Bring attention gently back to your present surroundings using your senses.",
        "steps": [
            "Notice 5 things you can see around you (colours, light, shapes).",
            "Notice 4 things you can physically feel (your feet on the floor, fabric, chair support).",
            "Notice 3 things you can hear right now (distant traffic, fan, quiet room).",
            "Notice 2 things you can smell, or recall two pleasant scents if none are nearby.",
            "Notice 1 thing you can taste, or take a slow sip of water.",
        ],
        "caution": (
            "Move at your own pace and skip any sense that feels uncomfortable. "
            "Stop if focusing on sensations increases discomfort."
        ),
    },
    "Gentle Yoga Suggestions": {
        "duration": "3–5 minutes",
        "summary": "Low-intensity seated or standing yoga movements for mild tension relief.",
        "steps": [
            "Seated Cat-Cow: Sit tall, place hands on knees, gently arch your back on an inhale and round softly on an exhale (4–5 times).",
            "Shoulder Rolls: Slowly roll both shoulders up, back, and down 5 times.",
            "Gentle Seated Side Stretch: Raise one arm comfortably if able and lean slightly to the opposite side; switch sides.",
            "Child's Pose or Forward Fold (optional): Rest comfortably forward over a cushion or knees for 3–5 slow breaths.",
        ],
        "caution": (
            "Skip any movement that strains your back, neck, or joints. Yoga is optional "
            "wellness movement, not a medical cure—stop immediately if you feel pain or dizziness."
        ),
    },
    "Simple Stretching": {
        "duration": "2–4 minutes",
        "summary": "Easy desk-friendly stretches to ease stiffness from studying or screen time.",
        "steps": [
            "Neck Tilt: Gently tilt your right ear toward your right shoulder for 10–15 seconds, then switch sides.",
            "Chest Opener: Clasp hands behind your back or rest hands on your lower back and gently draw shoulders back.",
            "Wrist & Finger Stretch: Extend one arm forward and gently flex fingers back with the other hand.",
            "Seated Ankle Circles: Lift one foot slightly off the floor and circle the ankle slowly each way.",
        ],
        "caution": (
            "Stretch only to mild tension, never into sharp pain. Stop immediately if any "
            "stretch feels uncomfortable or unsafe for your body."
        ),
    },
    "Walking Suggestions": {
        "duration": "5–15 minutes",
        "summary": "A brief, unhurried walk to clear your head and shift your environment.",
        "steps": [
            "Put on comfortable shoes and leave demanding tasks paused for a few minutes.",
            "Walk at an easy pace indoors, in a hallway, or outside somewhere safe.",
            "Notice your steps and surroundings rather than checking notifications.",
            "Sip water afterward and transition gently back into one small task.",
        ],
        "caution": (
            "Choose a safe, familiar area and keep the pace comfortable. Skip or stop if "
            "you feel unwell, dizzy, or physically fatigued."
        ),
    },
    "Relaxation Exercises": {
        "duration": "3–5 minutes",
        "summary": "A brief Progressive Muscle Relaxation (PMR) check-in to release held tension.",
        "steps": [
            "Sit comfortably and rest your hands in your lap.",
            "Notice any tight areas—jaw, shoulders, hands—without forcing them.",
            "Gently clench your hands into loose fists for 4 seconds, then release completely for 8 seconds.",
            "Raise shoulders slightly toward your ears for 4 seconds, then let them drop softly.",
            "Unclench your jaw and let your forehead relax for a few slow breaths.",
        ],
        "caution": (
            "Use gentle tension only—skip any muscle group with injury, soreness, or cramping, "
            "and stop if anything causes discomfort."
        ),
    },
    "Sleep Routine Suggestions": {
        "duration": "15–30 minutes before bed",
        "summary": "A calm wind-down routine to signal your body that the day is ending.",
        "steps": [
            "Dim bright overhead lights and lower screen brightness about 30 minutes before sleep.",
            "Write down tomorrow's top 1–2 reminders on paper so your mind does not need to hold them.",
            "Try a warm caffeine-free drink or wash your face gently.",
            "Read something light, listen to calm audio, or do 1 minute of slow breathing in bed.",
        ],
        "caution": (
            "These are general sleep-hygiene ideas, not insomnia treatment. If sleep difficulties "
            "persist for weeks or affect your health, consider speaking with a healthcare professional."
        ),
    },
    "Self-Care Activities": {
        "duration": "5–15 minutes",
        "summary": "Small, realistic acts of care when energy is low.",
        "steps": [
            "Drink a full glass of water and have a simple nourishing snack if you have not eaten recently.",
            "Step away from screens for 5 minutes and look out a window or tidy one small surface.",
            "Take a warm shower, wash your face, or change into comfortable clothes.",
            "Speak to yourself the way you would speak to a close friend having a hard day.",
        ],
        "caution": (
            "Pick only what feels realistic right now—skip anything that feels like another chore."
        ),
    },
    "Journaling Prompts": {
        "duration": "5–10 minutes",
        "summary": "Open-ended prompts to untangle thoughts privately on paper or in notes.",
        "steps": [
            "Prompt 1: 'Right now, the heaviest thought on my mind is...'",
            "Prompt 2: 'What is in my control today, and what can wait until tomorrow?'",
            "Prompt 3: 'What is one tiny step that would make the next hour 10% easier?'",
            "Prompt 4: 'If a friend felt this way, what kind thing would I tell them?'",
        ],
        "caution": (
            "Write only what feels safe and helpful to explore. You can pause anytime if "
            "reflection feels overwhelming."
        ),
    },
    "Study-Break & Motivation Suggestions": {
        "duration": "15–25 minutes",
        "summary": "Gentle structure to overcome overwhelm or study paralysis.",
        "steps": [
            "Choose just ONE tiny starter task (for example, open the document or read one page).",
            "Set a timer for 10 or 15 minutes—give yourself permission to stop when it rings.",
            "Silence distracting notifications during that short block.",
            "Take a real 5-minute break away from your desk afterward (water, stretch, fresh air).",
        ],
        "caution": (
            "Progress does not have to be all-or-nothing. Skip rigid schedules if you are "
            "exhausted and prioritize rest first."
        ),
    },
    "Hobbies & Social-Connection Ideas": {
        "duration": "10–30 minutes",
        "summary": "Low-pressure ways to recharge and feel connected with others or yourself.",
        "steps": [
            "Send a simple check-in text to a friend, sibling, or classmate ('Hey, thinking of you—how is your week going?').",
            "Spend 15 minutes on a tactile or creative hobby (drawing, cooking, music, puzzles, gardening).",
            "Study or read in a calm shared space like a library or café if being around people helps.",
            "Look into a low-pressure campus group, volunteering session, or community hobby meetup.",
        ],
        "caution": (
            "Choose interactions and hobbies that match your current social battery—there is "
            "no obligation to force high-energy socializing."
        ),
    },
}

# Benign academic / everyday idioms that should not trigger false crisis escalation.
SAFE_IDIOM_PATTERNS = [
    re.compile(r"\b(exam|exams|test|assignment|homework|deadline|work|feet|back|headache|traffic|heat|cold|boredom)\s+(is|are)\s+killing\s+me\b", re.I),
    re.compile(r"\bkilling\s+time\b", re.I),
    re.compile(r"\bdying\s+(of\s+laughter|to\s+(know|see|hear|try|go|eat))\b", re.I),
]

CRISIS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "suicidal_or_self_harm",
        re.compile(
            r"\b("
            r"suicid(e|al)|"
            r"kill\s+my\s*self|"
            r"end\s+(my\s+life|it\s+all)|"
            r"feel\s+like\s+ending\s+it|"
            r"take\s+my\s+(own\s+)?life|"
            r"want(ing)?\s+to\s+die|"
            r"wish\s+i\s+(was|were)\s+dead|"
            r"rather\s+be\s+dead|"
            r"(don'?t|do\s+not)\s+want\s+to\s+(live|be\s+alive|wake\s+up)|"
            r"(can'?t|cannot)\s+go\s+on|"
            r"no\s+(reason|point)\s+to\s+live|"
            r"better\s+off\s+(dead|without\s+me)|"
            r"thoughts?\s+of\s+(suicide|dying|self[\s-]*harm|ending\s+my\s+life)|"
            r"self[\s-]*harm(ing)?|"
            r"hurt(ing)?\s+my\s*self|"
            r"cut(ting)?\s+my\s*self|"
            r"harm(ing)?\s+my\s*self|"
            r"overdos(e|ing)"
            r")\b",
            re.I,
        ),
    ),
    (
        "harm_to_others_or_danger",
        re.compile(
            r"\b("
            r"kill\s+(someone|him|her|them|people)|"
            r"hurt\s+(someone|others|another\s+person)|"
            r"harm\s+(someone|others)|"
            r"going\s+to\s+attack|"
            r"not\s+safe\s+right\s+now|"
            r"in\s+immediate\s+danger"
            r")\b",
            re.I,
        ),
    ),
]


def assess_safety_risk(
    text: str, recent_messages: list[dict] | None = None
) -> tuple[bool, str | None]:
    """Detect suicidal ideation, self-harm, or immediate danger in user input."""
    cleaned = text.strip()
    if not cleaned:
        return False, None

    # Strip known benign everyday idioms before checking risk expressions.
    sanitized = cleaned
    for idiom_re in SAFE_IDIOM_PATTERNS:
        sanitized = idiom_re.sub(" ", sanitized)

    for category, pattern in CRISIS_PATTERNS:
        if pattern.search(sanitized):
            return True, category

    # Check short follow-up confirmations right after a safety-flagged exchange.
    if recent_messages:
        prev_assistant = next(
            (m for m in reversed(recent_messages[:-1]) if m.get("role") == "assistant"),
            None,
        )
        if prev_assistant and prev_assistant.get("is_crisis"):
            safe_confirm_re = re.compile(
                r"\b(i\s+am\s+safe|i'?m\s+safe|yes\s*,?\s*i'?m\s+safe|with\s+someone|not\s+alone|doing\s+okay)\b",
                re.I,
            )
            if safe_confirm_re.search(cleaned):
                return False, None

            affirm_re = re.compile(
                r"\b(not\s+safe|unsafe|alone|nobody|no\s+one|can'?t\s+keep\s+safe)\b|^\s*no\s*[.!]*$",
                re.I,
            )
            if affirm_re.search(cleaned):
                return True, "suicidal_or_self_harm"

    return False, None


def build_crisis_response(category: str | None) -> str:
    """Return a compassionate, direct crisis-support message with verified helplines."""
    if category == "harm_to_others_or_danger":
        intro = (
            "I hear that things feel intense or unsafe right now, and your safety—and the "
            "safety of anyone around you—matters most."
        )
    else:
        intro = (
            "I'm really sorry you are going through so much pain right now. You do not "
            "have to carry this alone, and your safety matters deeply."
        )

    return (
        f"{intro}\n\n"
        "Because **MindCare is a simple demonstration wellness chatbot, it cannot provide "
        "emergency intervention or clinical treatment.** Please connect with real human "
        "support right away:\n\n"
        "- **India — National Emergency Number:** Call **112** immediately if you are in "
        "immediate physical danger, or go to the nearest hospital emergency department.\n"
        "- **India — Tele-MANAS (24/7 Government Mental Health Helpline):** Call **14416** "
        "or **1-800-891-4416** (free, confidential support).\n"
        "- **Reach out to someone you trust:** Contact a close friend, family member, "
        "roommate, teacher, or mentor who can stay with you or help you get professional care.\n"
        "- **Other Verified Crisis Helplines:**\n"
        "  - **US & Canada:** Call or text **988** (Suicide & Crisis Lifeline, 24/7)\n"
        "  - **UK:** Call **111** (NHS urgent mental health) or **116 123** (Samaritans, 24/7)\n"
        "  - **International:** Find local free support at https://findahelpline.com\n\n"
        "**Are you in a safe place right now, and is there someone you trust who can be with you?**"
    )


FOLLOWUP_PATTERN = re.compile(
    r"\b(what\s+else|another\s+option|something\s+else|more\s+ideas|any\s+other|"
    r"alternative|gentler\s+alternative|tell\s+me\s+more)\b",
    re.I,
)

WELLNESS_RULES: list[tuple[str, re.Pattern[str], list[str]]] = [
    (
        "greetings",
        re.compile(r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|namaste)\b[!.?\s]*$", re.I),
        [
            (
                "Hello! I'm glad you checked in. How are you feeling today? You can share "
                "what is on your mind, pick a mood in the sidebar, or try a quick wellness guide."
            ),
            (
                "Hi there! Welcome to MindCare. Feel free to tell me how your day is going "
                "or what kind of support would feel helpful right now."
            ),
        ],
    ),
    (
        "gratitude_goodbye",
        re.compile(r"\b(thank\s*you|thanks|thx|bye|goodbye|see\s+you|take\s+care)\b", re.I),
        [
            (
                "You're very welcome. Take things at your own pace, and remember you can "
                "always come back for a mood check-in or a short break activity whenever you like."
            ),
            (
                "I'm glad to be here. Be kind to yourself today—step away from anything that "
                "feels too heavy if you need a pause."
            ),
        ],
    ),
    (
        "activity_breathing",
        re.compile(r"\b(breath(ing|e)?|inhale|exhale)\b", re.I),
        [
            (
                "Here is a gentle **1-minute breathing reset** you can try if comfortable:\n\n"
                "1. Sit comfortably and relax your shoulders.\n"
                "2. Inhale softly through your nose for a count of **4**.\n"
                "3. Exhale slowly for a count of **5 or 6**.\n"
                "4. Repeat for 4–5 unhurried rounds.\n\n"
                "*Note: Keep it light and stop immediately if you feel dizzy or uncomfortable. "
                "You can also open **Breathing Exercises** in the sidebar for the full guide.*"
            ),
            (
                "A simple extended-exhale breath can help your body settle:\n\n"
                "- Breathe in gently for 4 seconds, then breathe out slowly for 6 seconds.\n"
                "- Skip or stop right away if it feels uncomfortable.\n\n"
                "Would you like to try a **5-4-3-2-1 grounding exercise** or a **short stretch** instead?"
            ),
        ],
    ),
    (
        "activity_grounding",
        re.compile(r"\b(grounding|5-4-3-2-1|54321|present\s+moment)\b", re.I),
        [
            (
                "When thoughts feel fast or scattered, the **5-4-3-2-1 grounding exercise** "
                "can gently bring your attention back to the room:\n\n"
                "- **5** things you can see\n"
                "- **4** things you can physically feel (feet on floor, chair, fabric)\n"
                "- **3** things you can hear\n"
                "- **2** things you can smell\n"
                "- **1** thing you can taste (or a slow sip of water)\n\n"
                "*Go at your own pace and skip any step that feels uncomfortable.*"
            ),
            (
                "If grounding sounds helpful right now, you can place both feet flat on the "
                "floor, notice the chair supporting you, and name 3 calm things you can see "
                "around you. You can also open **5-4-3-2-1 Grounding Exercise** in the sidebar."
            ),
        ],
    ),
    (
        "activity_yoga",
        re.compile(r"\b(yoga|asanas?|child'?s\s+pose|cat[\s-]*cow)\b", re.I),
        [
            (
                "Here is a **gentle 3-minute seated yoga routine** (completely optional):\n\n"
                "1. **Shoulder Rolls:** Roll both shoulders slowly backward 5 times.\n"
                "2. **Seated Cat-Cow:** Sit tall, gently arch your chest forward as you inhale, "
                "and round your upper back softly as you exhale (4 rounds).\n"
                "3. **Gentle Side Stretch:** Raise one arm comfortably and lean slightly to the side; switch.\n\n"
                "*Stop immediately if anything feels painful or dizzy. You can also view "
                "**Gentle Yoga Suggestions** in the sidebar.*"
            ),
            (
                "A light seated yoga pause can ease stiffness without exhausting you: try "
                "slow neck tilts, gentle shoulder circles, and 3 calm breaths resting forward "
                "in a comfortable seated fold. Always skip any movement that strains your body."
            ),
        ],
    ),
    (
        "activity_stretching",
        re.compile(r"\b(stretch(ing|es)?|stiff|neck\s+pain|shoulders?\s+tight)\b", re.I),
        [
            (
                "A quick **2-minute desk stretch** might feel refreshing:\n\n"
                "- **Neck tilt:** Gently tilt one ear toward your shoulder for 10 seconds per side.\n"
                "- **Chest opener:** Draw your shoulders gently back while resting hands on your lower back.\n"
                "- **Wrist stretch:** Extend one arm and lightly flex your fingers.\n\n"
                "*Stretch only to mild comfort and stop if you feel any sharp pain.*"
            ),
            (
                "Try standing up for 60 seconds, rolling your shoulders slowly, and shaking out "
                "your hands. You can also open **Simple Stretching** in the sidebar for more steps."
            ),
        ],
    ),
    (
        "activity_walking",
        re.compile(r"\b(walk(ing)?|fresh\s+air|go\s+outside)\b", re.I),
        [
            (
                "A short **5–10 minute unhurried walk**—even along a hallway or outside in a safe "
                "area—can give your mind a healthy change of scene. Keep your phone in your pocket "
                "if you can, and stop if you feel tired or unwell."
            ),
            (
                "Stepping away for a brief walk and a glass of water afterward is a great low-pressure "
                "reset. Check **Walking Suggestions** in the sidebar if you'd like simple steps."
            ),
        ],
    ),
    (
        "activity_relaxation",
        re.compile(r"\b(relax(ing|ation)?|unwind|calm\s+down|tension|muscle)\b", re.I),
        [
            (
                "For quick relaxation, you could try a **2-minute shoulder & jaw release**: "
                "unclench your teeth, let your shoulders drop away from your ears, and take 4 "
                "slow breaths. Open **Relaxation Exercises** in the sidebar for the full guide."
            ),
            (
                "Something relaxing and low-effort right now: dim harsh lights if possible, "
                "listen to a favourite calm track, or sip warm water slowly for a couple of minutes."
            ),
        ],
    ),
    (
        "activity_journaling",
        re.compile(r"\b(journal(ing)?|write\s+(down|about)|diary)\b", re.I),
        [
            (
                "Writing thoughts down can clear mental clutter. Try finishing this sentence "
                "on paper: *'Right now, what is taking up most of my energy is..., and one "
                "small thing I can let wait until tomorrow is...'* See **Journaling Prompts** "
                "in the sidebar for more ideas."
            ),
            (
                "If journaling appeals to you, set a 5-minute timer and write freely without "
                "worrying about neatness or grammar—pause anytime if it feels heavy."
            ),
        ],
    ),
    (
        "exam_study",
        re.compile(
            r"\b(exam(s)?|test(s)?|assignment(s)?|homework|study(ing)?|concentrat(e|ion)|"
            r"focus|deadline(s)?|presentation|marks|grade(s)?|syllabus|college)\b",
            re.I,
        ),
        [
            (
                "Academic and exam pressure can feel really intense, especially when deadlines "
                "pile up. Instead of trying to finish everything at once, pick **one small topic "
                "or 15-minute block** to start with, then take a 5-minute water and stretch break.\n\n"
                "Would you like a **short breathing reset** or help picking one small next step?"
            ),
            (
                "When it is hard to focus on studies, shrinking the task helps: close extra tabs, "
                "choose just **one page or one practice question**, and give yourself permission "
                "to pause when a 15-minute timer ends. You can also check **Study-Break & "
                "Motivation Suggestions** in the sidebar."
            ),
            (
                "Exams and presentations put a lot of weight on your shoulders. Try writing down "
                "just your top **2 priorities for today**, keeping some water nearby, and giving "
                "your eyes a short break every 25 minutes."
            ),
        ],
    ),
    (
        "sleep_tired",
        re.compile(
            r"\b(sleep(ing|y)?|insomnia|can'?t\s+sleep|unable\s+to\s+sleep|"
            r"tired|exhausted|fatigue(d)?|drain(ed)?|no\s+energy|rest)\b",
            re.I,
        ),
        [
            (
                "Feeling exhausted or struggling to sleep makes everything feel harder. For tonight, "
                "try dimming bright screens 30 minutes before bed, writing tomorrow's reminders "
                "on paper so your mind can let go, and doing 1 minute of slow breathing.\n\n"
                "*If sleep trouble lasts for weeks, consider talking with a healthcare professional.*"
            ),
            (
                "Be gentle with your energy right now. If you are tired during the day, drink a "
                "glass of water, postpone non-essential chores if you can, and take a real 10-minute "
                "rest away from screens. You can also check **Sleep Routine Suggestions** in the sidebar."
            ),
        ],
    ),
    (
        "anxiety_worry",
        re.compile(
            r"\b(anxious|anxiety|worried|worry|nervous|panic|scared|fear|"
            r"overthink(ing)?|racing\s+thoughts|future)\b",
            re.I,
        ),
        [
            (
                "Feeling anxious or caught in overthinking can be exhausting. One small way to "
                "steady yourself is to separate **what needs attention today** from **what-ifs "
                "about later**, then try a brief **5-4-3-2-1 grounding check-in**.\n\n"
                "Would you like to try grounding, or talk briefly about what is worrying you most?"
            ),
            (
                "When worry spirals, gently bringing attention back to your physical surroundings "
                "helps: drop your shoulders, take a slow exhale, and pick **one tiny concrete action** "
                "you control right now. Talking things over with a trusted friend or counselor can also help."
            ),
        ],
    ),
    (
        "stress_overwhelm",
        re.compile(
            r"\b(stress(ed|ful)?|overwhelm(ed|ing)?|pressure|too\s+much|burnt\s*out|"
            r"burnout|workload|plan\s+my\s+day|bad\s+day)\b",
            re.I,
        ),
        [
            (
                "It sounds like you are carrying a lot right now. When everything feels urgent, "
                "a **2-minute reset** can help: pause, take 3 slow breaths, and choose **just one "
                "small priority** for the next hour while letting the rest wait.\n\n"
                "What feels like the biggest weight on your mind today?"
            ),
            (
                "That sounds like a heavy day. You don't have to fix everything at once—maybe "
                "step away for a glass of water, stretch your shoulders gently, or break one "
                "task into two tiny steps."
            ),
        ],
    ),
    (
        "sadness_low",
        re.compile(
            r"\b(sad|low|down|unhappy|depressed|cry(ing)?|upset|empty|hurt|heartbroken)\b",
            re.I,
        ),
        [
            (
                "I'm sorry you are feeling low right now. You don't have to force yourself to "
                "feel cheerful—sometimes just choosing one small, kind thing (comforting music, "
                "warm water, or messaging someone you trust) is enough for right now.\n\n"
                "*If low feelings stick around or make daily life hard, reaching out to a counselor "
                "or doctor can be really supportive.*"
            ),
            (
                "Low days can feel heavy even when it is hard to explain why. Would you prefer "
                "a low-effort self-care idea from the sidebar, or would you just like to share "
                "a little more about your day?"
            ),
        ],
    ),
    (
        "anger_frustration",
        re.compile(r"\b(angry|anger|frustrat(ed|ing|ion)|annoyed|irritated|mad|furious)\b", re.I),
        [
            (
                "Feeling angry or frustrated is a very human signal that something feels unfair "
                "or overwhelming. Giving yourself a **short pause**—moving to a quiet space, "
                "taking a few slow exhales, or writing your thoughts privately—can help before "
                "you decide what to do next."
            ),
            (
                "When frustration builds up, stepping away for a quick walk or unclenching your "
                "jaw and shoulders can release a bit of physical tension. What happened that "
                "left you feeling frustrated?"
            ),
        ],
    ),
    (
        "motivation",
        re.compile(
            r"\b(motivat(e|ed|ion)|unmotivated|procrastinat(e|ing|ion)|lazy|stuck|can'?t\s+start)\b",
            re.I,
        ),
        [
            (
                "Motivation often shows up *after* we start, not before. Try the **10-minute rule**: "
                "pick the smallest possible piece of the task, set a 10-minute timer, and allow "
                "yourself to stop when it rings. Often getting started is the hardest part."
            ),
            (
                "Feeling stuck doesn't mean you are lazy—it often happens when a task feels too "
                "big or your energy is low. First check if you need water or a 5-minute rest, then "
                "pick one tiny starter action."
            ),
        ],
    ),
    (
        "loneliness",
        re.compile(
            r"\b(lonely|loneliness|alone|isolated|nobody\s+cares|no\s+friends|"
            r"someone\s+to\s+listen|just\s+listen)\b",
            re.I,
        ),
        [
            (
                "Feeling lonely or wanting someone to listen is completely understandable. I'm "
                "here to listen while you share what is on your mind. When you feel ready, sending "
                "even a short casual message to a friend, family member, or classmate can gently "
                "rebuild a sense of connection."
            ),
            (
                "Loneliness can feel quiet and heavy. Spending time around supportive spaces—"
                "like studying in a library, calling someone you trust, or enjoying a hobby—can "
                "sometimes soften that isolation. What has been making you feel disconnected lately?"
            ),
        ],
    ),
    (
        "positive_mood",
        re.compile(r"\b(happy|calm|good|great|grateful|peaceful|hopeful|better)\b", re.I),
        [
            (
                "That is great to hear! When things feel steady or positive, noting one small "
                "thing that went well today or keeping up a simple healthy routine can help carry "
                "that good energy forward."
            ),
            (
                "I'm glad you're feeling that way. Is there something specific that helped today, "
                "or a hobby or wellness activity you'd like to explore?"
            ),
        ],
    ),
    (
        "general_wellness",
        re.compile(r"\b(wellness|self[\s-]*care|hobb(y|ies)|routine|mental\s+health|help\s+me|tips)\b", re.I),
        [
            (
                "Small daily habits make a steady difference: regular hydration, brief movement "
                "breaks, a consistent wind-down before sleep, and staying in touch with people "
                "you trust. You can explore **11 step-by-step Wellness Activities** in the left sidebar!"
            ),
            (
                "I'd be happy to help you explore a simple wellness step. Are you looking for "
                "support with **stress, sleep, focus, relaxation, or gentle movement** today?"
            ),
        ],
    ),
]

GENERAL_FALLBACKS = [
    (
        "Thank you for sharing that with me. While I use predefined offline wellness "
        "guides rather than generative AI, I'm still here to help you explore a gentle "
        "next step. Could you tell me if this is mostly about **stress, anxiety, sleep, "
        "exam pressure, low mood, or motivation**—or select a mood in the sidebar?"
    ),
    (
        "I hear you. Take a moment to check in with what you need most right now—whether "
        "that is a short **breathing or grounding pause**, a **study break**, or simply "
        "sharing a bit more about what is on your mind."
    ),
    (
        "Thanks for writing that out. You can ask me about **managing stress, calming "
        "anxiety, better sleep, motivation, gentle yoga, stretching, or breathing**, or "
        "open any of the **11 Wellness Activities** in the left sidebar."
    ),
]


def pick_non_repeating_reply(options: list[str], chat: dict) -> str:
    """Select a predefined response that differs from the last assistant message."""
    last_assistant = next(
        (m["content"] for m in reversed(chat["messages"]) if m.get("role") == "assistant"),
        None,
    )
    for option in options:
        if option != last_assistant:
            return option
    return options[0]


def apply_mood_context(reply: str, chat: dict, topic: str) -> str:
    """Gently weave the user's active mood check-in into relevant replies."""
    mood = chat.get("mood")
    custom_mood = chat.get("custom_mood", "").strip()
    if topic in ("greetings", "gratitude_goodbye"):
        return reply

    if mood and mood.lower() not in reply.lower():
        if mood in ("Stressed", "Anxious", "Sad / Low", "Angry / Frustrated", "Tired", "Lonely", "Overwhelmed"):
            note_suffix = f" ({custom_mood})" if custom_mood else ""
            return f"Keeping in mind that you checked in feeling **{mood}**{note_suffix}:\n\n{reply}"
    elif custom_mood and custom_mood.lower() not in reply.lower():
        return f"Keeping in mind you shared feeling *{custom_mood}*:\n\n{reply}"
    return reply


def generate_wellness_response(user_text: str, chat: dict) -> str:
    """Generate a supportive offline response using keyword rules and mood context."""
    cleaned = user_text.strip()
    is_followup = bool(FOLLOWUP_PATTERN.search(cleaned))
    wants_skip_alt = bool(re.search(r"\b(skip|alternative|another\s+option)\b", cleaned, re.I))

    if wants_skip_alt:
        active_mood = chat.get("mood")
        if active_mood and active_mood in MOOD_DATA:
            suggestions = MOOD_DATA[active_mood]["suggestions"]
            alt_list = "\n".join(f"- {item}" for item in suggestions[:3])
            return (
                f"No problem at all—every suggestion is optional. For feeling **{active_mood}**, "
                f"here are a few gentle alternatives you could consider instead:\n\n{alt_list}\n\n"
                "You can also skip these and just tell me what is on your mind."
            )
        return pick_non_repeating_reply(
            [
                (
                    "Of course—it is completely fine to skip that. As a gentler alternative, "
                    "you could try sipping a glass of water, looking out a window for a minute, "
                    "or opening **5-4-3-2-1 Grounding Exercise** or **Simple Stretching** in the sidebar."
                ),
                (
                    "No problem at all. You might prefer something lower-effort like listening "
                    "to a favourite calm song, jotting down one thought in **Journaling Prompts**, "
                    "or simply taking a quiet 2-minute rest."
                ),
            ],
            chat,
        )

    # Match topic keywords first.
    for topic, pattern, responses in WELLNESS_RULES:
        if pattern.search(cleaned):
            chat["last_topic"] = topic
            reply = pick_non_repeating_reply(responses, chat)
            return apply_mood_context(reply, chat, topic)

    # Handle follow-ups like "what else" / "another option" using recent topic or mood.
    if is_followup:
        last_topic = chat.get("last_topic")
        if last_topic:
            for topic, _pattern, responses in WELLNESS_RULES:
                if topic == last_topic:
                    reply = pick_non_repeating_reply(responses, chat)
                    return apply_mood_context(reply, chat, topic)

        active_mood = chat.get("mood")
        if active_mood and active_mood in MOOD_DATA:
            suggestions = MOOD_DATA[active_mood]["suggestions"]
            alt_list = "\n".join(f"- {item}" for item in suggestions[:3])
            return (
                f"Here are a few gentle, optional ideas tailored to feeling **{active_mood}**:\n\n"
                f"{alt_list}\n\n"
                "You can also open any step-by-step guide in **Wellness Activities** on the left, "
                "or skip these if something else would feel better."
            )

    # If user checked in with a mood and clicks "Talk about how I'm feeling", match its guidance.
    active_mood = chat.get("mood")
    if active_mood and active_mood.lower() in cleaned.lower():
        mood_info = MOOD_DATA.get(active_mood)
        if mood_info:
            ideas = "\n".join(f"- {item}" for item in mood_info["suggestions"][:3])
            return (
                f"{mood_info['acknowledgment']}\n\n"
                f"If you'd like a small optional step, you could try:\n{ideas}\n\n"
                "Would you like to share what brought this feeling on, or explore one of these?"
            )

    return pick_non_repeating_reply(GENERAL_FALLBACKS, chat)


def is_chat_model(model_name: str) -> bool:
    """Return True if the Ollama model name is a chat model rather than an embedding model."""
    lower = model_name.lower()
    return not any(marker in lower for marker in EMBEDDING_MODEL_MARKERS)


def fetch_ollama_models(timeout: float = 2.5) -> tuple[bool, list[str], str | None]:
    """Query the local Ollama server for available chat models."""
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.exceptions.ConnectionError:
        return False, [], "Ollama server is not reachable at http://localhost:11434."
    except requests.exceptions.Timeout:
        return False, [], "Timed out connecting to the local Ollama server."
    except (requests.exceptions.RequestException, ValueError) as exc:
        return False, [], f"Could not read models from Ollama: {exc}"

    raw_models = [
        m.get("name", "").strip()
        for m in payload.get("models", [])
        if isinstance(m, dict) and m.get("name")
    ]
    chat_models = [name for name in raw_models if is_chat_model(name)]
    return True, chat_models, None


def pick_default_model(models: list[str]) -> str | None:
    """Select the best available local chat model based on preference order."""
    if not models:
        return None
    for pref in DEFAULT_MODEL_PREFERENCES:
        for candidate in models:
            if candidate == pref or candidate.startswith(f"{pref}:") or pref in candidate.lower():
                return candidate
    return models[0]


def build_system_prompt(chat: dict) -> str:
    """Build the system prompt with MindCare AI's persona, boundaries, and active mood."""
    mood = chat.get("mood")
    custom_mood = chat.get("custom_mood", "").strip()

    mood_context = "No specific mood check-in is currently set."
    if mood and custom_mood:
        mood_context = f"The user checked in feeling '{mood}' with note: '{custom_mood}'."
    elif mood:
        mood_context = f"The user checked in feeling '{mood}'."
    elif custom_mood:
        mood_context = f"The user described their current mood as: '{custom_mood}'."

    activity_names = ", ".join(WELLNESS_ACTIVITIES.keys())
    return (
        "You are MindCare AI, a calm, empathetic, and knowledgeable local mental wellness "
        "and general support assistant running locally via Ollama.\n\n"
        "Core behavior:\n"
        "- Carefully read and understand whatever the user asks—whether it is emotional support, "
        "stress/anxiety/sleep/study advice, or any general question—and answer it directly, "
        "clearly, and helpfully.\n"
        "- Keep a warm, respectful, non-judgmental tone. Be concise but thorough enough to "
        "actually answer the user's question.\n"
        "- Remember you are an educational wellness support assistant, not a doctor or licensed "
        "therapist: do not diagnose medical/mental health conditions or prescribe/alter medication.\n"
        "- If the user asks about wellness exercises, you can optionally mention relevant guides "
        f"available in the MindCare sidebar ({activity_names}), without forcing them.\n\n"
        f"Active mood context: {mood_context}"
    )


def build_ollama_messages(
    chat: dict, max_history: int = MAX_HISTORY_MESSAGES
) -> list[dict[str, str]]:
    """Format system prompt and recent non-error conversation turns for Ollama /api/chat."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_system_prompt(chat)}
    ]
    history = [
        m
        for m in chat.get("messages", [])
        if not m.get("is_error") and m.get("role") in ("user", "assistant")
    ]
    for msg in history[-max_history:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    return messages


def stream_ollama_reply(
    messages: list[dict[str, str]],
    model: str,
    timeout: float = 90.0,
):
    """Stream assistant response chunks from Ollama's local /api/chat endpoint."""
    with requests.post(
        OLLAMA_CHAT_URL,
        json={"model": model, "messages": messages, "stream": True},
        stream=True,
        timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            chunk = json.loads(raw_line)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content
            if chunk.get("done"):
                break


def init_session_state() -> None:
    """Initialize in-memory session conversations and UI state."""
    if "chats" not in st.session_state:
        first_id = str(uuid.uuid4())[:8]
        st.session_state.chats = {
            first_id: {
                "id": first_id,
                "title": "New chat",
                "created_at": datetime.now().strftime("%I:%M %p").lstrip("0"),
                "mood": None,
                "custom_mood": "",
                "last_topic": None,
                "messages": [],
            }
        }
        st.session_state.active_chat_id = first_id

    if "active_activity" not in st.session_state:
        st.session_state.active_activity = None
    if "show_mood_card" not in st.session_state:
        st.session_state.show_mood_card = False
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = None


def get_active_chat() -> dict:
    """Return the currently active conversation dictionary."""
    chat_id = st.session_state.active_chat_id
    if chat_id not in st.session_state.chats:
        chat_id = next(iter(st.session_state.chats))
        st.session_state.active_chat_id = chat_id
    return st.session_state.chats[chat_id]


def create_new_chat() -> None:
    """Create a fresh conversation and make it active."""
    new_id = str(uuid.uuid4())[:8]
    st.session_state.chats[new_id] = {
        "id": new_id,
        "title": "New chat",
        "created_at": datetime.now().strftime("%I:%M %p").lstrip("0"),
        "mood": None,
        "custom_mood": "",
        "last_topic": None,
        "messages": [],
    }
    st.session_state.active_chat_id = new_id
    st.session_state.show_mood_card = False
    st.session_state.active_activity = None


def clear_active_chat() -> None:
    """Clear messages and mood context in the current conversation."""
    chat = get_active_chat()
    chat["messages"] = []
    chat["title"] = "New chat"
    chat["mood"] = None
    chat["custom_mood"] = ""
    chat["last_topic"] = None
    st.session_state.show_mood_card = False


def derive_chat_title(text: str) -> str:
    """Create a concise sidebar title from the user's opening message."""
    words = text.strip().split()
    if not words:
        return "New chat"
    title = " ".join(words[:6])
    return f"{title}..." if len(words) > 6 else title


def inject_light_theme_css() -> None:
    """Apply a calm, ChatGPT-inspired white and soft-green light theme."""
    st.markdown(
        """
        <style>
        :root {
            --mc-bg: #FFFFFF;
            --mc-surface: #F6FBF8;
            --mc-sidebar: #F1F8F4;
            --mc-border: #DCECE2;
            --mc-green: #2D7A58;
            --mc-green-dark: #1E573E;
            --mc-green-soft: #E5F3EB;
            --mc-text: #182920;
            --mc-muted: #566B60;
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: var(--mc-bg) !important;
            color: var(--mc-text) !important;
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }

        header[data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.85) !important;
            backdrop-filter: blur(6px);
        }
        #MainMenu, footer {visibility: hidden;}

        section[data-testid="stSidebar"] {
            background-color: var(--mc-sidebar) !important;
            border-right: 1px solid var(--mc-border) !important;
        }
        section[data-testid="stSidebar"] * {
            color: var(--mc-text);
        }

        .block-container {
            max-width: 860px;
            padding-top: 2.2rem;
            padding-bottom: 5.5rem;
        }

        .mc-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 2px 10px 2px;
        }
        .mc-brand-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--mc-green-dark) !important;
            line-height: 1.2;
        }
        .mc-brand-sub {
            font-size: 0.76rem;
            color: var(--mc-muted) !important;
        }

        .mc-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--mc-muted) !important;
            margin: 14px 0 6px 2px;
        }

        .mc-hero {
            text-align: center;
            padding: 2.2rem 1rem 1.4rem 1rem;
        }
        .mc-hero-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 52px;
            height: 52px;
            border-radius: 16px;
            background: var(--mc-green-soft);
            border: 1px solid var(--mc-border);
            margin-bottom: 14px;
        }
        .mc-hero h1 {
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--mc-text) !important;
            margin: 0 0 8px 0;
            letter-spacing: -0.02em;
        }
        .mc-hero p {
            font-size: 1rem;
            color: var(--mc-muted) !important;
            margin: 0 auto;
            max-width: 540px;
        }

        .mc-card {
            background: var(--mc-surface);
            border: 1px solid var(--mc-border);
            border-radius: 16px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }
        .mc-card-title {
            font-size: 1rem;
            font-weight: 600;
            color: var(--mc-green-dark) !important;
            margin-bottom: 6px;
        }
        .mc-caution {
            background: #FFF9EE;
            border: 1px solid #F0DFB8;
            border-radius: 12px;
            padding: 10px 14px;
            font-size: 0.86rem;
            color: #5C4718 !important;
            margin-top: 10px;
        }

        .mc-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: var(--mc-surface);
            border: 1px solid var(--mc-border);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.8rem;
            color: var(--mc-muted) !important;
            margin-right: 6px;
        }
        .mc-dot-ok {
            width: 8px; height: 8px; border-radius: 50%;
            background: #2D9D67; display: inline-block;
        }
        .mc-dot-off {
            width: 8px; height: 8px; border-radius: 50%;
            background: #D9822B; display: inline-block;
        }

        .mc-msg-row {
            display: flex;
            margin-bottom: 14px;
            width: 100%;
        }
        .mc-msg-row.user {
            justify-content: flex-end;
        }
        .mc-msg-row.assistant {
            justify-content: flex-start;
        }
        .mc-bubble-user {
            background: var(--mc-green-soft);
            color: var(--mc-text) !important;
            border: 1px solid #CBE4D5;
            border-radius: 18px 18px 4px 18px;
            padding: 12px 16px;
            max-width: 78%;
            font-size: 0.96rem;
            line-height: 1.55;
            box-shadow: 0 1px 2px rgba(24, 41, 32, 0.04);
        }

        /* Style native Streamlit assistant chat messages cleanly */
        div[data-testid="stChatMessage"] {
            background: #FFFFFF !important;
            border: 1px solid var(--mc-border) !important;
            border-radius: 18px !important;
            padding: 12px 16px !important;
            margin-bottom: 12px !important;
            box-shadow: 0 1px 3px rgba(24, 41, 32, 0.04);
        }

        /* Crisp light buttons */
        div.stButton > button {
            background-color: #FFFFFF !important;
            color: var(--mc-text) !important;
            border: 1px solid var(--mc-border) !important;
            border-radius: 12px !important;
            font-weight: 500 !important;
            transition: all 0.15s ease;
        }
        div.stButton > button:hover {
            border-color: var(--mc-green) !important;
            background-color: var(--mc-surface) !important;
            color: var(--mc-green-dark) !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: var(--mc-green) !important;
            color: #FFFFFF !important;
            border-color: var(--mc-green) !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: var(--mc-green-dark) !important;
            color: #FFFFFF !important;
        }

        /* Chat input styling */
        div[data-testid="stChatInput"] {
            background: #FFFFFF !important;
            border-top: 1px solid var(--mc-border);
        }
        div[data-testid="stChatInput"] textarea {
            background-color: #FFFFFF !important;
            color: var(--mc-text) !important;
        }

        .mc-disclaimer {
            font-size: 0.76rem;
            line-height: 1.45;
            color: var(--mc-muted) !important;
            background: #FFFFFF;
            border: 1px solid var(--mc-border);
            border-radius: 12px;
            padding: 10px 12px;
            margin-top: 12px;
        }

        /* MindCare accessibility: larger presentation-friendly typography */
        html { font-size: 18px !important; }
        body, .stApp, [data-testid="stAppViewContainer"] {
            font-size: 18px !important;
        }
        .block-container {
            max-width: 1120px !important;
            padding: 2rem 2rem 6rem 2rem !important;
        }
        section[data-testid="stSidebar"] {
            min-width: 290px !important;
            background-color: var(--mc-sidebar) !important;
        }
        .mc-brand { gap: 12px; padding: 8px 4px 16px; }
        .mc-brand-title { font-size: 1.55rem !important; line-height: 1.3 !important; }
        .mc-brand-sub { font-size: 1rem !important; line-height: 1.5 !important; }
        .mc-section-label {
            font-size: 0.95rem !important;
            font-weight: 750 !important;
            margin: 20px 0 9px 2px !important;
        }
        .mc-hero { padding: 2.4rem 1rem 1.7rem !important; }
        .mc-hero h1 {
            font-size: clamp(2rem, 3vw, 2.35rem) !important;
            line-height: 1.3 !important;
        }
        .mc-hero p { font-size: 1.15rem !important; line-height: 1.65 !important; }
        .stMarkdown, .stMarkdown p, .stMarkdown li {
            font-size: 1.08rem !important;
            line-height: 1.7 !important;
        }
        .mc-card { padding: 20px 22px !important; }
        .mc-card-title { font-size: 1.25rem !important; }
        .mc-caution { font-size: 1rem !important; line-height: 1.65 !important; }
        .mc-bubble-user {
            font-size: 1.08rem !important;
            line-height: 1.7 !important;
            padding: 16px 20px !important;
            max-width: 88% !important;
        }
        div[data-testid="stChatMessage"] {
            padding: 18px 22px !important;
            margin-bottom: 16px !important;
        }
        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li {
            font-size: 1.1rem !important;
            line-height: 1.75 !important;
        }
        div.stButton > button {
            font-size: 1rem !important;
            min-height: 48px !important;
            padding: 10px 14px !important;
            line-height: 1.45 !important;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] .stMarkdown {
            font-size: 1rem !important;
            line-height: 1.6 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button {
            font-size: 0.98rem !important;
        }
        .mc-disclaimer {
            font-size: 0.94rem !important;
            line-height: 1.65 !important;
            padding: 14px !important;
        }
        .mc-status-pill { font-size: 0.95rem !important; padding: 7px 13px !important; }
        div[data-testid="stChatInput"] textarea {
            font-size: 1.1rem !important;
            min-height: 54px !important;
        }
        div[data-baseweb="select"], div[data-baseweb="select"] *,
        input, textarea { font-size: 1rem !important; }
        /* Keep content comfortable on smaller laptop windows */
        @media (max-width: 800px) {
            .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
            .mc-hero h1 { font-size: 1.8rem !important; }
            section[data-testid="stSidebar"] { min-width: 250px !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(ollama_online: bool, available_models: list[str]) -> None:
    """Render navigation, history, mood check-in, wellness activities, model selector, and notice."""
    chat = get_active_chat()

    with st.sidebar:
        # Build the brand HTML without leading indentation so Streamlit's
        # Markdown parser does not display it as a literal code block.
        brand_html = (
            '<div class="mc-brand">'
            f'{LEAF_SVG}'
            '<div>'
            '<div class="mc-brand-title">MindCare AI</div>'
            '<div class="mc-brand-sub">Local AI Mental Wellness Companion</div>'
            '</div>'
            '</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("+ New Chat", use_container_width=True, type="primary"):
                create_new_chat()
                st.rerun()
        with col_clear:
            if st.button("Clear Chat", use_container_width=True):
                clear_active_chat()
                st.rerun()

        st.markdown('<div class="mc-section-label">Chat History</div>', unsafe_allow_html=True)
        for cid, cdata in reversed(list(st.session_state.chats.items())):
            is_active = cid == st.session_state.active_chat_id
            prefix = "● " if is_active else ""
            label = f"{prefix}{cdata['title']}"
            if st.button(
                label,
                key=f"hist_{cid}",
                use_container_width=True,
                help=f"Created at {cdata['created_at']}",
            ):
                st.session_state.active_chat_id = cid
                st.rerun()

        st.markdown('<div class="mc-section-label">Mood Check-In</div>', unsafe_allow_html=True)
        with st.expander("How are you feeling?", expanded=False):
            mood_choices = list(MOOD_DATA.keys()) + ["Other (describe my mood)"]
            current_idx = 0
            if chat["mood"] in MOOD_DATA:
                current_idx = mood_choices.index(chat["mood"])
            elif chat["custom_mood"]:
                current_idx = mood_choices.index("Other (describe my mood)")

            selected_choice = st.selectbox(
                "Select a mood",
                options=mood_choices,
                index=current_idx,
                key="sidebar_mood_select",
                label_visibility="collapsed",
            )
            custom_text = ""
            if selected_choice == "Other (describe my mood)":
                custom_text = st.text_input(
                    "Describe your mood in your own words",
                    value=chat.get("custom_mood", ""),
                    placeholder="e.g., restless, hopeful, burnt out...",
                    key="sidebar_custom_mood",
                )
            else:
                custom_text = st.text_input(
                    "Optional note about your mood",
                    value=chat.get("custom_mood", ""),
                    placeholder="Add a brief note (optional)...",
                    key="sidebar_mood_note",
                )

            if st.button("Check In With This Mood", use_container_width=True):
                if selected_choice == "Other (describe my mood)":
                    if not custom_text.strip():
                        st.warning("Please describe how you are feeling, or pick a mood from the list.")
                    else:
                        chat["mood"] = None
                        chat["custom_mood"] = custom_text.strip()
                        st.session_state.show_mood_card = True
                        st.rerun()
                else:
                    chat["mood"] = selected_choice
                    chat["custom_mood"] = custom_text.strip()
                    st.session_state.show_mood_card = True
                    st.rerun()

        st.markdown('<div class="mc-section-label">Wellness Activities</div>', unsafe_allow_html=True)
        with st.expander("Explore guided activities", expanded=False):
            chosen_activity = st.selectbox(
                "Choose an activity",
                options=list(WELLNESS_ACTIVITIES.keys()),
                key="sidebar_activity_select",
                label_visibility="collapsed",
            )
            if st.button("Open Step-by-Step Guide", use_container_width=True):
                st.session_state.active_activity = chosen_activity
                st.rerun()

        st.markdown('<div class="mc-section-label">Local AI Model</div>', unsafe_allow_html=True)
        if ollama_online and available_models:
            current_model = st.session_state.selected_model
            if current_model not in available_models:
                current_model = pick_default_model(available_models)
                st.session_state.selected_model = current_model
            chosen_model = st.selectbox(
                "Ollama model",
                options=available_models,
                index=available_models.index(current_model),
                key="sidebar_model_select",
                label_visibility="collapsed",
            )
            st.session_state.selected_model = chosen_model
        elif ollama_online:
            st.warning("Ollama is running, but no chat model is installed. Run `ollama pull qwen2.5:3b`.")
        else:
            st.warning("Ollama is offline. Start it with `ollama serve` to enable local AI replies.")

        st.markdown(
            """
            <div class="mc-disclaimer">
                <strong>Privacy &amp; Wellness Notice</strong><br/>
                MindCare AI is a local-first educational wellness assistant powered by
                Ollama on your own machine (no cloud AI APIs). It does not diagnose
                conditions, prescribe treatment, or replace a qualified professional
                or emergency service.<br/><br/>
                <strong>Data stored:</strong> Conversations stay only in this browser
                session's memory. Click <em>Clear Chat</em> or close the tab to remove them.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_status_bar(
    chat: dict, ollama_online: bool, active_model: str | None
) -> None:
    """Display compact local AI readiness and active mood status pills."""
    if ollama_online and active_model:
        status_pill = (
            f'<span class="mc-status-pill"><span class="mc-dot-ok"></span>'
            f'Local AI · {html.escape(active_model)}</span>'
        )
    elif ollama_online:
        status_pill = (
            '<span class="mc-status-pill"><span class="mc-dot-off"></span>'
            'Ollama Ready · No Chat Model Installed</span>'
        )
    else:
        status_pill = (
            '<span class="mc-status-pill"><span class="mc-dot-off"></span>'
            'Ollama Offline · Start Local Server</span>'
        )

    mood_pill = ""
    if chat.get("mood"):
        icon = MOOD_DATA[chat["mood"]]["icon"]
        mood_label = html.escape(chat["mood"])
        mood_pill = f'<span class="mc-status-pill">{icon} Mood: {mood_label}</span>'
    elif chat.get("custom_mood"):
        mood_pill = (
            f'<span class="mc-status-pill">💭 Mood: '
            f'{html.escape(chat["custom_mood"])}</span>'
        )

    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            {status_pill}
            {mood_pill}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mood_card(chat: dict) -> None:
    """Display tailored, optional wellness suggestions for the checked-in mood."""
    if not st.session_state.show_mood_card:
        return

    mood = chat.get("mood")
    custom = chat.get("custom_mood", "")

    if mood and mood in MOOD_DATA:
        info = MOOD_DATA[mood]
        title = f"{info['icon']} Mood Check-In: {mood}"
        ack = info["acknowledgment"]
        suggestions = info["suggestions"]
        prompt_text = f"I checked in feeling {mood.lower()}."
        if custom:
            prompt_text += f" Specifically: {custom}."
        prompt_text += " Can we talk through this gently?"
    else:
        title = f"💭 Mood Check-In: {custom}"
        ack = (
            "Thank you for putting words to how you feel. Everyone's emotional experience "
            "is personal—we can explore what feels most supportive right now, or simply talk."
        )
        suggestions = [
            "Talk through what led to this feeling",
            "Try a comfortable breathing or grounding pause",
            "Choose one gentle self-care step",
        ]
        prompt_text = f"I am feeling {custom}. Can we talk through what might help right now?"

    bullets_html = "".join(f"<li>{html.escape(item)}</li>" for item in suggestions)
    st.markdown(
        f"""
        <div class="mc-card">
            <div class="mc-card-title">{html.escape(title)}</div>
            <p style="margin:0 0 10px 0;">{html.escape(ack)}</p>
            <div style="font-size:0.88rem; font-weight:600; margin-bottom:4px;">
                Optional ideas you could try (skip anything that doesn't fit):
            </div>
            <ul style="margin:0 0 4px 18px; padding:0; font-size:0.9rem;">{bullets_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        if st.button("Talk about how I'm feeling", key="mood_talk_btn", use_container_width=True):
            st.session_state.pending_prompt = prompt_text
            st.session_state.show_mood_card = False
            st.rerun()
    with c2:
        if st.button("Suggest another option", key="mood_alt_btn", use_container_width=True):
            st.session_state.pending_prompt = (
                f"I checked in feeling {mood or custom}. I'd prefer to skip the usual "
                "suggestions—can you offer a gentle alternative?"
            )
            st.session_state.show_mood_card = False
            st.rerun()
    with c3:
        if st.button("Skip", key="mood_skip_btn", use_container_width=True):
            st.session_state.show_mood_card = False
            st.rerun()


def render_activity_card() -> None:
    """Display step-by-step instructions and safety cautions for a selected activity."""
    activity_name = st.session_state.active_activity
    if not activity_name or activity_name not in WELLNESS_ACTIVITIES:
        return

    act = WELLNESS_ACTIVITIES[activity_name]
    steps_html = "".join(f"<li>{html.escape(step)}</li>" for step in act["steps"])
    st.markdown(
        f"""
        <div class="mc-card">
            <div class="mc-card-title">🌿 {html.escape(activity_name)} · {html.escape(act['duration'])}</div>
            <p style="margin:0 0 10px 0; color:#566B60;">{html.escape(act['summary'])}</p>
            <ol style="margin:0 0 8px 20px; padding:0; line-height:1.6;">{steps_html}</ol>
            <div class="mc-caution"><strong>Safety Note:</strong> {html.escape(act['caution'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        if st.button("Show an alternative activity", key="act_alt_btn", use_container_width=True):
            st.session_state.pending_prompt = (
                f"I looked at '{activity_name}', but I'd like to skip it and try a gentler alternative."
            )
            st.session_state.active_activity = None
            st.rerun()
    with c2:
        if st.button("Close / Skip", key="act_close_btn", use_container_width=True):
            st.session_state.active_activity = None
            st.rerun()


def render_welcome_screen() -> None:
    """Display the initial ChatGPT-inspired welcome header and suggestion cards."""
    st.markdown(
        f"""
        <div class="mc-hero">
            <div class="mc-hero-badge">{LEAF_SVG}</div>
            <h1>Hello! I'm MindCare AI. How can I help today?</h1>
            <p>Ask me anything—share what's on your mind, check in with your mood, or explore a wellness step.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(2, gap="medium")
    for idx, (prompt_text, subtitle) in enumerate(WELCOME_SUGGESTIONS):
        with cols[idx % 2]:
            if st.button(
                f"{prompt_text}\n\n{subtitle}",
                key=f"welcome_card_{idx}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = prompt_text
                st.rerun()


def render_messages(messages: list[dict]) -> None:
    """Render user bubbles and assistant cards cleanly."""
    for msg in messages:
        if msg["role"] == "user":
            safe_text = html.escape(msg["content"]).replace("\n", "<br/>")
            st.markdown(
                f'<div class="mc-msg-row user"><div class="mc-bubble-user">{safe_text}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            with st.chat_message("assistant", avatar="🌿"):
                if msg.get("is_error"):
                    st.warning(msg["content"])
                else:
                    st.markdown(msg["content"])


def build_ollama_error_message(ollama_online: bool, detail: str | None = None) -> str:
    """Return clear recovery instructions when Ollama is offline or missing a model."""
    if not ollama_online:
        return (
            "I could not reach your local **Ollama** server at `http://localhost:11434`.\n\n"
            "To enable MindCare AI to understand and answer your questions:\n"
            "1. Start Ollama in a terminal: `ollama serve`\n"
            "2. Make sure a chat model is installed: `ollama pull qwen2.5:3b`\n"
            "3. Refresh this page and send your message again."
        )
    if detail:
        return (
            f"Ollama encountered an error while generating a reply: `{detail}`\n\n"
            "Please verify your local Ollama server is running (`ollama serve`) and try again."
        )
    return (
        "Ollama is running, but no local chat model was found.\n\n"
        "Pull a model in your terminal (for example: `ollama pull qwen2.5:3b`), "
        "then refresh this page and send your message again."
    )


def handle_user_submission(
    user_text: str,
    chat: dict,
    card_slot=None,
    ollama_online: bool = False,
    active_model: str | None = None,
) -> None:
    """Process user input through crisis safety checks and local Ollama AI chat."""
    clean_text = user_text.strip()
    if not clean_text:
        return

    chat["messages"].append(
        {
            "role": "user",
            "content": clean_text,
            "timestamp": datetime.now().strftime("%I:%M %p").lstrip("0"),
        }
    )
    if chat["title"] == "New chat":
        chat["title"] = derive_chat_title(clean_text)

    # Render user message immediately before generating the response.
    safe_text = html.escape(clean_text).replace("\n", "<br/>")
    st.markdown(
        f'<div class="mc-msg-row user"><div class="mc-bubble-user">{safe_text}</div></div>',
        unsafe_allow_html=True,
    )

    is_crisis, category = assess_safety_risk(clean_text, chat["messages"])
    if is_crisis:
        # Hide any open mood or wellness activity card so crisis guidance stands alone.
        st.session_state.show_mood_card = False
        st.session_state.active_activity = None
        if card_slot is not None:
            card_slot.empty()

        crisis_reply = build_crisis_response(category)
        with st.chat_message("assistant", avatar="🌿"):
            st.markdown(crisis_reply)
        chat["messages"].append(
            {
                "role": "assistant",
                "content": crisis_reply,
                "timestamp": datetime.now().strftime("%I:%M %p").lstrip("0"),
                "is_crisis": True,
            }
        )
        return

    if not ollama_online or not active_model:
        err_msg = build_ollama_error_message(ollama_online)
        with st.chat_message("assistant", avatar="🌿"):
            st.warning(err_msg)
        chat["messages"].append(
            {
                "role": "assistant",
                "content": err_msg,
                "timestamp": datetime.now().strftime("%I:%M %p").lstrip("0"),
                "is_error": True,
            }
        )
        return

    ollama_messages = build_ollama_messages(chat)
    try:
        with st.chat_message("assistant", avatar="🌿"):
            reply_text = st.write_stream(stream_ollama_reply(ollama_messages, active_model))
        if not isinstance(reply_text, str) or not reply_text.strip():
            raise RuntimeError("The model returned an empty response.")
    except (requests.exceptions.RequestException, RuntimeError, ValueError) as exc:
        err_msg = build_ollama_error_message(ollama_online=True, detail=str(exc))
        with st.chat_message("assistant", avatar="🌿"):
            st.warning(err_msg)
        chat["messages"].append(
            {
                "role": "assistant",
                "content": err_msg,
                "timestamp": datetime.now().strftime("%I:%M %p").lstrip("0"),
                "is_error": True,
            }
        )
        return

    chat["messages"].append(
        {
            "role": "assistant",
            "content": reply_text,
            "timestamp": datetime.now().strftime("%I:%M %p").lstrip("0"),
        }
    )


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="MindCare AI",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    inject_light_theme_css()

    ollama_online, available_models, _ollama_err = fetch_ollama_models()
    if ollama_online and available_models:
        if st.session_state.selected_model not in available_models:
            st.session_state.selected_model = pick_default_model(available_models)
    else:
        st.session_state.selected_model = None
    active_model = st.session_state.selected_model

    render_sidebar(ollama_online, available_models)

    chat = get_active_chat()
    render_top_status_bar(chat, ollama_online, active_model)

    card_slot = st.empty()
    with card_slot.container():
        render_activity_card()
        render_mood_card(chat)

    queued_prompt = st.session_state.pending_prompt
    if not chat["messages"] and not queued_prompt:
        render_welcome_screen()
    elif chat["messages"]:
        render_messages(chat["messages"])

    if queued_prompt:
        st.session_state.pending_prompt = None
        handle_user_submission(queued_prompt, chat, card_slot, ollama_online, active_model)

    user_input = st.chat_input("Message MindCare AI...")
    if user_input:
        handle_user_submission(user_input, chat, card_slot, ollama_online, active_model)


if __name__ == "__main__":
    main()
