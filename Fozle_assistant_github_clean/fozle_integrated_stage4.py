import os
import sys
import atexit
import json
import sqlite3
import re
import time
import subprocess
import wave
import audioop
import statistics
from collections import deque
from datetime import datetime, timedelta
import urllib.request
from piper import PiperVoice
import threading
import queue
from faster_whisper import WhisperModel

# ============================================================
# CONFIGURATION
# ============================================================

MEMORY_FILE = os.path.expanduser("~/fozle_project/fozle_memory.txt")

PIPER_MODEL = os.path.expanduser(
    "~/piper_voices/en_US-lessac-medium.onnx"
)

# ============================================================
# PERSISTENT LOCAL TTS ENGINE
# ============================================================

PIPER_VOICE = None
LAST_STREAM_METRICS = {}


print("Loading Piper TTS model into RAM...")

try:
    PIPER_VOICE = PiperVoice.load(PIPER_MODEL)

    print("Piper TTS model loaded.")

except Exception as e:
    print(f"Piper Python API load failed: {e}")
    print("CLI fallback will be used.")



MIC_DEVICE = "plughw:0,0"
MIC_RATE = "48000"
MIC_CHANNELS = "2"

MAIN_AUDIO_FILE = "/tmp/fozle_input.wav"
VERIFY_AUDIO_FILE = "/tmp/fozle_verify.wav"

# Background face recognition
FACE_PYTHON = os.path.expanduser("~/face_env/bin/python")
FACE_WORKER = os.path.expanduser(
    "~/fozle_project/vision/face_worker_v2.py"
)


# Continuous unified vision worker.
#
# IMPORTANT:
# TensorRT is available in the Jetson system Python,
# so continuous face + fall inference runs with /usr/bin/python3.
#
# FACE_PYTHON remains unchanged because the separate
# enrollment worker can continue using the face environment.
CONTINUOUS_VISION_PYTHON = "/usr/bin/python3"

CONTINUOUS_VISION_WORKER = os.path.expanduser(
    "~/fozle_project/vision/unified_vision_worker_v1.py"
)

FACE_ENROLL_WORKER = os.path.expanduser(
    "~/fozle_project/vision/sface_enroll_worker_v3.py"
)

# ============================================================
# LOCAL MEDICATION + APPOINTMENT REMINDERS
# ============================================================

REMINDER_PYTHON = sys.executable

REMINDER_WORKER = os.path.expanduser(
    "~/fozle_project/reminders/reminder_manager_v1.py"
)

# Local private SQLite reminder database.
REMINDER_DB_FILE = os.path.expanduser(
    "~/fozle_project/reminders/reminders.db"
)


# Professional natural-language reminder parser.
# OpenVoiceOS stays isolated inside its own environment.
REMINDER_OVOS_PYTHON = os.path.expanduser(
    "~/fozle_project/reminders/ovos_env/bin/python"
)

REMINDER_NLU_V2 = os.path.expanduser(
    "~/fozle_project/reminders/reminder_nlu_v2.py"
)

# Multi-turn reminder conversation state lives only in RAM.
REMINDER_DIALOG_STATE = None
REMINDER_DIALOG_TIMEOUT = 180.0

# Separate lightweight state for ordinary one-time reminders.
GENERAL_REMINDER_STATE = None
GENERAL_REMINDER_TIMEOUT = 180.0

# Multi-user self-registration conversation.
# Stored only in RAM.
USER_REGISTRATION_STATE = None
USER_REGISTRATION_TIMEOUT = 180.0

reminder_events = queue.Queue()

reminder_process = None
reminder_thread = None

# Reminder details stay only in RAM while waiting
# for a currently verified owner.
pending_private_reminders = {}

# Prevent repeatedly speaking the generic privacy prompt.
reminder_generic_announced = set()


face_events = queue.Queue()
face_process = None
face_thread = None

# Prevent repeated enrollment questions for the same camera presence.
unknown_session_active = False

# Current conversational identity comes only from face recognition.
current_face_name = None
current_face_role = None
current_face_user_id = None
current_face_last_seen = 0.0

# Real-time camera state:
# CLEAR   = no person currently visible
# UNKNOWN = person visible but not recognized
# KNOWN   = recognized person currently visible
# ERROR   = vision worker unavailable
current_face_state = "CLEAR"


# Safety state from the unified vision worker.
fall_alert_active = False

# True after the user verbally answers the current
# confirmed fall alert. Reset on the next fall event
# or when recovery is detected.
fall_alert_acknowledged = False

# The face worker runs in a background thread.
# Protect identity/state reads and writes from partial updates.
face_state_lock = threading.Lock()

# Keep identity briefly through momentary camera misses.
FACE_IDENTITY_TIMEOUT = 15.0

# Voice V2 performance testing.
# Face recognition is temporarily disabled so voice latency can
# be measured without camera/vision CPU load.
ENABLE_FACE = True

# Known-guest greeting protection.
# Same person will not be greeted again for 60 seconds.
GUEST_GREETING_COOLDOWN = 60
last_guest_greeting = {}

# ============================================================
# LOAD WHISPER ONCE
# ============================================================

print("Loading Fozle offline speech model...")

whisper_model = WhisperModel(
    "base.en",
    device="cpu",
    compute_type="int8"
)

print("Offline speech model loaded.")

# ============================================================
# MEMORY
# ============================================================

def load_memory():
    """Read local personal memory file."""

    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading memory file: {e}")

    return ""



def answer_thesis_memory_question(
    text,
    memory_text,
    allow_followup=False
):
    """
    Fast deterministic thesis answers from authenticated
    local memory. No LLM is required.
    """

    lower = text.lower().strip()

    clean = lower.translate(
        str.maketrans("", "", "?!.,")
    ).strip()

    # Complete thesis overview for direct overview requests.
    overview_phrases = (
        "tell me something about my thesis",
        "tell me about my thesis",
        "give me an overview of my thesis",
        "give me thesis overview",
        "thesis overview",
        "overview of my thesis",
        "summarize my thesis",
        "summary of my thesis",
        "what is my thesis about"
    )

    if any(phrase in lower for phrase in overview_phrases):
        return (
            "My thesis is about developing Fozle Assistant, an "
            "experimental privacy-focused Edge AI voice assistant "
            "prototype for elderly care using the NVIDIA Jetson Orin "
            "Nano. It is designed to support simple daily activities "
            "through voice interaction, general questions, basic "
            "calculations and personal reminders. The system uses "
            "Faster-Whisper base.en for speech recognition, Ollama "
            "with Llama 3.2 1B for general questions, and Piper for "
            "spoken responses. OpenCV YuNet and SFace are used for "
            "face detection and recognition, while a local Python "
            "calculator, personal memory and reminder database support "
            "other functions. Face recognition helps restrict access "
            "to selected personal reminder information. Functional "
            "testing was completed on 16 October 2026. Eight test "
            "groups passed and one was marked partial. The tests "
            "showed that the main functions worked in selected "
            "situations, but some limitations remained, including "
            "speech recognition errors, slow AI responses, command "
            "routing problems and changes in face recognition states. "
            "Fozle Assistant is an experimental prototype, not a "
            "medical device, and further testing with elderly users "
            "and more development are needed before real-world "
            "elderly-care use."
        )

    thesis_terms = (
        "thesis",
        "my project",
        "fozle project",
        "my research"
    )

    is_direct_thesis = any(
        term in lower
        for term in thesis_terms
    )

    if not is_direct_thesis and not allow_followup:
        return None

    fields = {}

    for line in memory_text.splitlines():

        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        fields[
            key.strip().lower()
        ] = value.strip()

    def get(name):
        return fields.get(
            name.lower()
        )

    # --------------------------------------------------------
    # WHY IS THIS IMPORTANT?
    # --------------------------------------------------------

    if (
        "why" in clean
        and
        (
            "important" in clean
            or "matter" in clean
        )
    ):
        return (
            "It is important because elderly users can receive "
            "local assistance and safety monitoring without "
            "sending sensitive voice or video data to the cloud."
        )

    # --------------------------------------------------------
    # RESEARCH QUESTION
    # --------------------------------------------------------

    if (
        "research question" in lower
        or "research topic" in lower
    ):

        value = get(
            "Thesis Research Question"
        )

        if value:
            return (
                "Your research question is: "
                + value
            )

    # --------------------------------------------------------
    # HARDWARE
    # --------------------------------------------------------

    if (
        "hardware" in lower
        or "jetson" in lower
        or "device" in lower
    ):

        return (
            "Your main hardware is the NVIDIA Jetson Orin "
            "Nano, with a USB camera, microphone, and speaker."
        )

    # --------------------------------------------------------
    # MAIN GOAL
    # --------------------------------------------------------

    if (
        "main goal" in lower
        or "goal" in lower
        or "objective" in lower
        or "purpose" in lower
    ):

        return (
            "The main goal is to build a privacy-focused "
            "Edge AI assistant for elderly care that performs "
            "voice, vision, and reasoning locally."
        )

    # --------------------------------------------------------
    # PRIVACY
    # --------------------------------------------------------

    if (
        "privacy" in lower
        or "private" in lower
    ):

        return (
            "Your system processes speech, face recognition, "
            "reasoning, and fall detection locally, without "
            "uploading raw video to the cloud."
        )

    # --------------------------------------------------------
    # FALL
    # --------------------------------------------------------

    if "fall" in lower:

        return (
            "Your project uses YOLO11n Pose with a TensorRT "
            "FP16 engine for local fall detection."
        )

    # --------------------------------------------------------
    # FACE
    # --------------------------------------------------------

    if (
        "face" in lower
        or "recognition" in lower
    ):

        return (
            "Your face recognition uses OpenCV YuNet and "
            "SFace with local biometric embeddings."
        )

    # --------------------------------------------------------
    # REMINDERS
    # --------------------------------------------------------

    if (
        "reminder" in lower
        or "medication" in lower
        or "appointment" in lower
    ):

        return (
            "Your project provides local medication and "
            "appointment reminders."
        )

    # --------------------------------------------------------
    # STT
    # --------------------------------------------------------

    if (
        "speech to text" in lower
        or "speech-to-text" in lower
        or "whisper" in lower
        or "stt" in lower
    ):

        return (
            "Your speech recognition uses Faster-Whisper "
            "base English locally."
        )

    # --------------------------------------------------------
    # LLM
    # --------------------------------------------------------

    if (
        "language model" in lower
        or "llm" in lower
        or "ollama" in lower
    ):

        return (
            "Your local language model is Llama 3.2 1B "
            "running through Ollama."
        )

    # --------------------------------------------------------
    # TTS
    # --------------------------------------------------------

    if (
        "text to speech" in lower
        or "text-to-speech" in lower
        or "piper" in lower
        or "tts" in lower
    ):

        return (
            "Your text-to-speech system uses Piper locally."
        )

    # --------------------------------------------------------
    # DEFAULT SHORT THESIS SUMMARY
    # --------------------------------------------------------

    return (
        "Your thesis develops Fozle, a privacy-focused Edge AI "
        "assistant for elderly care with offline voice, face "
        "recognition, fall detection, and reminders."
    )


# ============================================================
# PRIVACY-PRESERVING PERFORMANCE LOGGING
# ============================================================

LOG_DIR = os.path.expanduser("~/fozle_project/logs")
PERFORMANCE_LOG = os.path.join(LOG_DIR, "performance.jsonl")


def log_performance(mode, stt_seconds, llm_seconds,
                    tts_seconds, total_seconds, success=True):
    """Store timing metrics locally without speech or personal content."""

    try:
        os.makedirs(LOG_DIR, exist_ok=True)

        entry = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": mode,
            "stt_seconds": round(stt_seconds, 3),
            "llm_seconds": round(llm_seconds, 3),
            "tts_seconds": round(tts_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "success": bool(success)
        }

        with open(PERFORMANCE_LOG, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry) + "\n")

    except Exception as e:
        print(f"Performance logging error: {e}")


# ============================================================
# LOCAL LLM
# ============================================================


def requires_fresh_information(text):
    """
    Detect questions whose answer may have changed recently.

    The offline local LLM must not guess these facts from
    potentially outdated model knowledge.
    """
    lower = text.lower().strip()

    direct_fresh_terms = [
        "latest ",
        "current ",
        "currently ",
        "today",
        "right now",
        "at the moment",
        "recent news",
        "latest news",
        "weather",
        "forecast",
        "temperature today",
        "stock price",
        "share price",
        "exchange rate",
        "currency rate",
        "crypto price",
    ]

    if any(term in lower for term in direct_fresh_terms):
        return True

    # Current office-holder questions.
    current_role_patterns = [
        "who is the prime minister",
        "who's the prime minister",
        "who is prime minister",
        "who is the president",
        "who's the president",
        "who is president",
        "who is the ceo",
        "who's the ceo",
        "who is the minister",
        "who is minister",
    ]

    if any(pattern in lower for pattern in current_role_patterns):
        return True

    return False


def requested_sentence_count(text):
    """
    Detect an explicitly requested number of sentences.

    Supports examples such as:
    - three sentences
    - 3 sentences
    - 6th sentence
    - six sentences
    """

    lower = text.lower().strip()

    # Known Faster-Whisper mishearing.
    replacements = {
        "three centers": "three sentences",
        "three center": "three sentence",
        "3 centers": "3 sentences",
        "two centers": "two sentences",
        "four centers": "four sentences",
    }

    for wrong, correct in replacements.items():
        lower = lower.replace(wrong, correct)

    number_forms = {
        1: ["one", "first", "1", "1st"],
        2: ["two", "second", "2", "2nd"],
        3: ["three", "third", "3", "3rd"],
        4: ["four", "fourth", "4", "4th"],
        5: ["five", "fifth", "5", "5th"],
        6: ["six", "sixth", "6", "6th"],
        7: ["seven", "seventh", "7", "7th"],
        8: ["eight", "eighth", "8", "8th"],
        9: ["nine", "ninth", "9", "9th"],
        10: ["ten", "tenth", "10", "10th"],
    }

    for count, forms in number_forms.items():

        for form in forms:

            if (
                f"{form} sentence" in lower
                or f"{form} sentences" in lower
            ):
                return count

    return None

def needs_detailed_response(text):
    """Return True when a normal multi-sentence explanation is useful."""

    lower = text.lower().strip()

    phrases = [
        "explain",
        "describe",
        "tell me more",
        "what do you know about",
        "step by step",
        "step-by-step",
        "in detail",
        "detailed",
        "compare",
        "difference between",
        "how does",
        "how do",
        "how can",
        "how should",
        "why does",
        "why do",
        "advantages",
        "disadvantages",
        "benefits",
        "guidelines",
    ]

    return any(
        phrase in lower
        for phrase in phrases
    )


def needs_conversation_context(text):
    """
    Use previous conversation only when the current request
    clearly depends on it.

    Small local LLMs can be strongly influenced by unrelated
    previous answers, so independent questions must stay clean.
    """
    lower = text.lower().strip()

    follow_up_phrases = [
        "why",
        "why?",
        "how do you know",
        "tell me more",
        "explain more",
        "what about that",
        "what about it",
        "and that",
        "and then",
        "another one",
        "what else",
        "continue",
        "go on",
    ]

    if any(
        lower == phrase
        or lower.startswith(phrase + " ")
        for phrase in follow_up_phrases
    ):
        return True

    # Pronouns that commonly refer to the previous turn.
    words = set(
        lower.replace("?", " ")
             .replace(".", " ")
             .replace(",", " ")
             .split()
    )

    reference_words = {
        "it",
        "that",
        "this",
        "they",
        "them",
        "those",
        "these",
        "he",
        "she",
    }

    return bool(words & reference_words)


def build_voice_response_policy(prompt):
    """
    Build one consistent response policy for:
    - response mode
    - spoken sentence count
    - token budget
    - LLM formatting instruction
    """

    requested = requested_sentence_count(prompt)

    if requested is not None:
        # Protect voice UX from accidentally huge responses.
        requested = max(1, min(requested, 10))

        detailed = requested > 1

        # Enough generation space for complete sentences,
        # while keeping the local 1B model responsive.
        max_tokens = min(
            320,
            max(
                70,
                40 + (requested * 32)
            )
        )

        instruction = (
            f"Write exactly {requested} useful answer sentences and nothing else. "
            "Sentence one must immediately provide useful information, not "
            "repeat, paraphrase, or acknowledge the user's question. "
            "Do not say 'you want to know', 'you are asking', 'here is', "
            "'to answer your question', or similar introductory wording. "
            "Do not ask questions. "
            "Use plain natural prose only with no bullets, numbering, headings, "
            "markdown, labels, or introductory text. "
            f"There must be exactly {requested} complete sentences total."
        )

        return {
            "requested_sentences": requested,
            "detailed": detailed,
            "max_tokens": max_tokens,
            "max_spoken_sentences": requested,
            "instruction": instruction,
        }

    detailed = needs_detailed_response(prompt)

    if detailed:
        return {
            "requested_sentences": None,
            "detailed": True,
            "max_tokens": 140,
            "max_spoken_sentences": 3,
            "instruction": (
                "Answer directly in two or three concise complete sentences. "
                "Do not restate the question or add a preface. "
                "Use plain prose only, with no bullets, numbering, "
                "headings, or markdown."
            ),
        }

    return {
        "requested_sentences": None,
        "detailed": False,
        "max_tokens": 65,
        "max_spoken_sentences": 1,
        "instruction": (
            "Answer directly in one short, natural, complete sentence. "
            "Do not use bullets, headings, numbering, or a preface."
        ),
    }


def clean_voice_sentence(text):
    """
    Convert occasional LLM formatting into clean spoken text.
    This is a safety layer; the prompt already requests plain prose.
    """

    text = text.strip()

    if not text:
        return ""

    # --------------------------------------------------------
    # Voice-quality filter
    # --------------------------------------------------------
    # Small local models sometimes waste the first sentence
    # restating the user's request instead of answering it.
    lower_text = text.lower()

    restatement_prefixes = (
        "you want to know ",
        "you would like to know ",
        "you're asking ",
        "you are asking ",
        "you asked ",
        "your question is ",
        "the question is ",
        "to answer your question",
        "here is the answer",
        "here's the answer",
    )

    if lower_text.startswith(restatement_prefixes):
        # Filtering is useful for ordinary voice replies.
        # Exact-count answers are controlled by the stronger
        # generation prompt so their sentence count is preserved.
        print(
            "[Voice Filter] Question restatement detected."
        )

    # Remove common Markdown formatting.
    text = (
        text.replace("**", "")
            .replace("__", "")
            .replace("`", "")
            .strip()
    )

    # Remove bullet markers.
    for marker in ("* ", "- ", "• "):
        if text.startswith(marker):
            text = text[len(marker):].strip()
            break

    # Remove list numbering from 1-10.
    for number in range(1, 11):
        for marker in (
            f"{number}. ",
            f"{number}) ",
        ):
            if text.startswith(marker):
                text = text[len(marker):].strip()
                break

    # A bare list marker should never be spoken.
    if text in {
        *(f"{n}." for n in range(1, 11)),
        *(f"{n})" for n in range(1, 11)),
    }:
        return ""

    # Avoid speaking short list-introduction headings.
    if (
        text.endswith(":")
        and len(text.split()) <= 12
    ):
        return ""

    # Normalize whitespace for natural TTS.
    text = " ".join(text.split())

    return text


def warm_up_ollama():
    """
    Load the local Llama model into memory at startup so the
    first real user question does not pay the cold-load penalty.
    """

    url = "http://localhost:11434/api/generate"

    data = {
        "model": "llama3.2:1b",
        "prompt": "Reply only with OK.",
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "num_predict": 3,
            "num_gpu": 8,
            "num_ctx": 2048,
            "num_batch": 128,
        },
    }

    try:
        print("[LLM] Warming up local model...")

        request = urllib.request.Request(
            url,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )

        started = time.perf_counter()

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:
            response.read()

        print(
            f"[LLM] Warm-up complete in "
            f"{time.perf_counter() - started:.2f}s."
        )

    except Exception as e:
        # Warm-up failure must never stop the assistant.
        print(
            f"[LLM] Warm-up skipped: {e}"
        )


from fozle_math_helper import calculate_voice_math

def ask_llama(
    prompt,
    memory_context=None,
    conversation_context=None,
    stream_to_tts=False
):
    global LAST_STREAM_METRICS
    """Send prompt to local Ollama Llama model."""

    response_policy = build_voice_response_policy(
        prompt
    )

    explicit_sentence_count = (
        response_policy["requested_sentences"]
    )

    detailed_response = (
        response_policy["detailed"]
    )

    max_tokens = (
        response_policy["max_tokens"]
    )

    max_spoken_sentences = (
        response_policy["max_spoken_sentences"]
    )

    response_instruction = (
        response_policy["instruction"]
    )

    # Professional offline safety:
    # do not let an offline model invent information that may
    # have changed since its training data.
    if (
        memory_context is None
        and requires_fresh_information(prompt)
    ):
        print(
            "[Freshness] Current information requested. "
            "Offline model answer blocked."
        )

        return (
            "I need an up-to-date source to answer "
            "that reliably."
        )

    url = "http://localhost:11434/api/generate"

    if memory_context:
        system_prompt = (
            "You are Fozle Assistant, a private offline assistant. "
            "Answer ONLY from the Personal Memory File below. "
            "If the answer is not explicitly available there, respond exactly: "
            "'I do not have this information in your memory file.' "
            "Never guess or add missing personal information. "
            "Keep the answer to one or two short sentences.\n\n"
            "--- Personal Memory File ---\n"
            f"{memory_context}\n"
            "----------------------------\n"
        )

    else:
        system_prompt = (
            "You are Fozle Assistant, a friendly offline voice assistant. "
            "Answer the user's CURRENT REQUEST directly and correctly. "
            "For mathematics, calculate and state the actual result. "
            "For factual questions, provide the answer, not a description "
            "of what the user asked. "
            "For explanations, explain the subject in simple language. "
            f"{response_instruction} "
            "Use natural spoken English and avoid introductions or filler. "
            "Do not say you will calculate or answer later; answer now. "
            "Use recent conversation only to resolve genuine follow-ups. "
            "Never invent personal facts, live information, or internet access. "
            "If information is genuinely unknown, say so briefly. "
            "For medical questions, provide brief general information "
            "without making a diagnosis."
        )

    if memory_context:
        full_prompt = (
            f"{system_prompt}\n"
            f"CURRENT REQUEST: {prompt}"
        )

    elif (
        conversation_context
        and needs_conversation_context(prompt)
    ):
        print("[Context] Follow-up detected: using recent conversation.")

        full_prompt = (
            f"{system_prompt}\n\n"
            "--- RECENT CONVERSATION ---\n"
            f"{conversation_context}\n"
            "---------------------------\n\n"
            f"CURRENT REQUEST: {prompt}\n"
            "Return only the answer."
        )

    else:
        if conversation_context:
            print(
                "[Context] Independent request: "
                "previous conversation excluded."
            )
        full_prompt = (
            f"{system_prompt}\n"
            f"CURRENT REQUEST: {prompt}\n"
            "Return only the answer."
        )

    if detailed_response:
        print(
            "[Response Mode] Detailed concise response."
        )
    else:
        print(
            "[Response Mode] Short response."
        )

    if explicit_sentence_count is not None:
        print(
            f"[Response Length] Requested "
            f"{explicit_sentence_count} sentences."
        )

    print(
        f"[Generation Budget] {max_tokens} tokens | "
        f"Voice limit {max_spoken_sentences} sentence"
        f"{'s' if max_spoken_sentences != 1 else ''}."
    )

    data = {
        "model": "llama3.2:1b",
        "prompt": full_prompt,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "num_predict": max_tokens,
            "num_gpu": 8,
            "num_ctx": 2048,
            "num_batch": 128
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"}
    )

    # --------------------------------------------------------
    # Voice V2 streaming speech pipeline
    # --------------------------------------------------------

    sentence_queue = None
    tts_thread = None
    first_sentence_ready_time = None
    first_stream_audio_time = None
    stream_request_started = None
    stream_tts_metrics = {
        "first_call_start_seconds": None,
        "total_speak_seconds": 0.0
    }

    # Voice answers should stay concise.
    # Detailed requests may speak up to 3 sentences.
    # Normal questions speak only the first useful sentence.
    # max_spoken_sentences is supplied by the unified
    # professional response policy above.
    queued_sentences = 0

    if stream_to_tts:

        sentence_queue = queue.Queue()

        def tts_consumer():
            nonlocal first_stream_audio_time

            first_spoken = True

            while True:

                sentence = sentence_queue.get()

                if sentence is None:
                    break

                sentence = sentence.strip()

                if not sentence:
                    continue

                tts_start_local = time.perf_counter()

                if stream_tts_metrics["first_call_start_seconds"] is None:
                    stream_tts_metrics["first_call_start_seconds"] = (
                        tts_start_local - stream_request_started
                    )

                speak(sentence)

                stream_tts_metrics["total_speak_seconds"] += (
                    time.perf_counter() - tts_start_local
                )

                if first_spoken:
                    first_stream_audio_time = (
                        time.perf_counter()
                        - stream_request_started
                    )

                    first_spoken = False

        tts_thread = threading.Thread(
            target=tts_consumer,
            daemon=True
        )

        tts_thread.start()

    try:
        # Measure from the moment the request is sent.
        request_start = time.perf_counter()

        if stream_to_tts:
            stream_request_started = request_start

        response = urllib.request.urlopen(
            req,
            timeout=60
        )

        first_token_time = None
        reply_parts = []
        final_result = {}

        # Accumulates tokens until a speakable sentence exists.
        sentence_buffer = ""

        sentence_endings = (
            ".",
            "!",
            "?",
            "\n"
        )

        for raw_line in response:

            line = raw_line.decode(
                "utf-8"
            ).strip()

            if not line:
                continue

            chunk = json.loads(line)

            piece = chunk.get(
                "response",
                ""
            )

            if piece:

                if first_token_time is None:

                    first_token_time = (
                        time.perf_counter()
                        - request_start
                    )

                    print(
                        f"[Ollama Streaming] "
                        f"First token "
                        f"{first_token_time:.2f}s"
                    )

                reply_parts.append(piece)

                if stream_to_tts:

                    sentence_buffer += piece

                    # Extract complete spoken units as soon as they appear.
                    # This works even when one Ollama chunk contains part of
                    # the next sentence.
                    while (
                        sentence_buffer
                        and queued_sentences < max_spoken_sentences
                    ):

                        punctuation_positions = [
                            sentence_buffer.find(mark)
                            for mark in (".", "!", "?")
                            if sentence_buffer.find(mark) != -1
                        ]

                        punctuation_pos = (
                            min(punctuation_positions)
                            if punctuation_positions
                            else -1
                        )

                        newline_pos = sentence_buffer.find("\n")

                        # Prefer whichever complete boundary appears first.
                        if (
                            newline_pos != -1
                            and (
                                punctuation_pos == -1
                                or newline_pos < punctuation_pos
                            )
                        ):
                            raw_sentence = (
                                sentence_buffer[:newline_pos]
                            )

                            sentence_buffer = (
                                sentence_buffer[newline_pos + 1:]
                            )

                            sentence = clean_voice_sentence(
                                raw_sentence
                            )

                            if not sentence:
                                continue

                            # Bullet/line fallback:
                            # make it a normal spoken sentence.
                            if not sentence.endswith((".", "!", "?")):
                                sentence += "."

                        elif punctuation_pos != -1:

                            raw_sentence = (
                                sentence_buffer[
                                    :punctuation_pos + 1
                                ]
                            )

                            sentence_buffer = (
                                sentence_buffer[
                                    punctuation_pos + 1:
                                ]
                            ).lstrip()

                            sentence = clean_voice_sentence(
                                raw_sentence
                            )

                            if not sentence:
                                continue

                        else:
                            break

                        if first_sentence_ready_time is None:
                            first_sentence_ready_time = (
                                time.perf_counter()
                                - request_start
                            )

                            print(
                                f"[Streaming Voice] "
                                f"First sentence ready "
                                f"{first_sentence_ready_time:.2f}s"
                            )

                        sentence_queue.put(
                            sentence
                        )

                        queued_sentences += 1

            if chunk.get("done"):
                final_result = chunk

        # Handle final text without punctuation.
        if (
            stream_to_tts
            and sentence_buffer.strip()
            and queued_sentences < max_spoken_sentences
        ):
            final_sentence = clean_voice_sentence(
                sentence_buffer
            )

            # Do not speak obviously incomplete fragments.
            # A useful final phrase should have enough content.
            if (
                final_sentence
                and (
                    queued_sentences == 0
                    or len(final_sentence.split()) >= 4
                )
            ):
                if not final_sentence.endswith((".", "!", "?")):
                    final_sentence += "."

                if first_sentence_ready_time is None:
                    first_sentence_ready_time = (
                        time.perf_counter()
                        - request_start
                    )

                sentence_queue.put(
                    final_sentence
                )

                queued_sentences += 1

        # Build the complete text response returned to main().
        # Streaming TTS has already spoken the selected sentences,
        # but the full reply is still required for conversation history.
        reply = "".join(reply_parts).strip()

        load_seconds = (
            float(
                final_result.get(
                    "load_duration",
                    0
                )
            )
            / 1_000_000_000
        )

        prompt_seconds = (
            float(
                final_result.get(
                    "prompt_eval_duration",
                    0
                )
            )
            / 1_000_000_000
        )

        generation_seconds = (
            float(
                final_result.get(
                    "eval_duration",
                    0
                )
            )
            / 1_000_000_000
        )

        prompt_tokens = final_result.get(
            "prompt_eval_count",
            0
        )

        generated_tokens = final_result.get(
            "eval_count",
            0
        )

        print(
            f"[Ollama Metrics] "
            f"Load {load_seconds:.2f}s | "
            f"Prompt {prompt_seconds:.2f}s "
            f"({prompt_tokens} tok) | "
            f"Generate {generation_seconds:.2f}s "
            f"({generated_tokens} tok)"
        )

        # LLM generation is complete here.
        llm_complete_seconds = (
            time.perf_counter() - request_start
        )

        LAST_STREAM_METRICS = {
            "first_token_seconds": first_token_time,
            "first_sentence_seconds": first_sentence_ready_time,
            "llm_complete_seconds": llm_complete_seconds,
            "spoken_sentences": queued_sentences,
        }

        if stream_to_tts:

            sentence_queue.put(None)

            print(
                f"[Streaming Voice] "
                f"LLM complete {llm_complete_seconds:.2f}s | "
                f"Queued sentences {queued_sentences}"
            )

            # Half-duplex safety:
            # wait for speech to finish before microphone listens again.
            tts_thread.join()

            LAST_STREAM_METRICS["first_speak_call_seconds"] = (
                stream_tts_metrics["first_call_start_seconds"]
            )
            LAST_STREAM_METRICS["tts_speak_seconds"] = (
                stream_tts_metrics["total_speak_seconds"]
            )

            print(
                "[Streaming TTS Metrics] "
                f"First speak call "
                f"{(stream_tts_metrics['first_call_start_seconds'] or 0):.2f}s | "
                f"Total speak calls "
                f"{stream_tts_metrics['total_speak_seconds']:.2f}s"
            )

            if first_sentence_ready_time is not None:
                print(
                    f"[Streaming Voice] "
                    f"First sentence ready "
                    f"{first_sentence_ready_time:.2f}s"
                )

        if not reply:
            return "I don't have that information."

        return reply

    except Exception as e:
        print(f"LLM error: {e}")
        return "I'm having trouble responding right now."


# ============================================================
# PIPER TTS
# ============================================================

# Used by record_audio() to avoid calibrating while the
# speaker/room is still ringing after TTS playback.
LAST_TTS_END_TIME = 0.0
POST_TTS_SETTLE_SECONDS = 0.30

# Keep the most recent trustworthy room-noise measurement.
# This avoids speaker echo temporarily raising the speech
# threshold immediately after Fozle finishes speaking.
LAST_GOOD_AMBIENT_RMS = None


def play_ready_beep():
    """
    Short cue played after assistant speech finishes.
    It tells the user that the assistant is ready to listen.
    """

    try:
        subprocess.run(
            [
                "aplay",
                "-q",
                os.path.expanduser("~/fozle_project/ready_beep.wav")
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2
        )

    except Exception:
        pass


def speak(text):
    """
    Professional Voice V2 TTS.

    Piper model stays loaded in RAM for the entire application.
    Audio is streamed directly from the Python API to ALSA.

    Metrics:
    - First PCM: time until Piper produces first audio chunk.
    - Audio handoff: time until first PCM reaches aplay.
    - Playback complete: includes actual speaking duration.
    """

    global LAST_TTS_METRICS
    global PIPER_VOICE
    global LAST_TTS_END_TIME

    text = text.strip()

    if not text:
        return

    LAST_TTS_METRICS = {}

    print(f"\nAssistant: {text}\n")

    pipeline_start = time.perf_counter()

    # --------------------------------------------------------
    # Preferred path: persistent Piper Python API
    # --------------------------------------------------------

    if PIPER_VOICE is not None:

        aplay = None

        try:
            # synthesize() yields AudioChunk objects.
            audio_chunks = iter(
                PIPER_VOICE.synthesize(text)
            )

            first_chunk = next(audio_chunks)

            first_pcm_seconds = (
                time.perf_counter()
                - pipeline_start
            )

            if first_chunk.sample_width != 2:
                raise RuntimeError(
                    "Unexpected Piper sample width: "
                    f"{first_chunk.sample_width}"
                )

            # Start ALSA only after first PCM chunk exists.
            aplay = subprocess.Popen(
                [
                    "aplay",
                    "-r",
                    str(first_chunk.sample_rate),
                    "-f",
                    "S16_LE",
                    "-c",
                    str(first_chunk.sample_channels),
                    "-t",
                    "raw",
                    "-D",
                    "plughw:1,0",
                    "-q"
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0
            )

            if aplay.stdin is None:
                raise RuntimeError(
                    "Could not open ALSA playback pipe."
                )

            # Send only a tiny PCM piece first so measuring
            # time-to-first-audio is not blocked by ALSA's pipe buffer.
            first_audio = first_chunk.audio_int16_bytes

            first_piece_size = min(
                2048,
                len(first_audio)
            )

            aplay.stdin.write(
                first_audio[:first_piece_size]
            )
            aplay.stdin.flush()

            audio_handoff_seconds = (
                time.perf_counter()
                - pipeline_start
            )

            # Send the rest of the first synthesized chunk.
            remaining_first_audio = (
                first_audio[first_piece_size:]
            )

            write_size = 8192

            for offset in range(
                0,
                len(remaining_first_audio),
                write_size
            ):
                aplay.stdin.write(
                    remaining_first_audio[
                        offset:offset + write_size
                    ]
                )

            # Continue streaming following Piper chunks.
            for chunk in audio_chunks:

                audio_bytes = (
                    chunk.audio_int16_bytes
                )

                for offset in range(
                    0,
                    len(audio_bytes),
                    write_size
                ):
                    aplay.stdin.write(
                        audio_bytes[
                            offset:offset + write_size
                        ]
                    )

            aplay.stdin.close()
            aplay.wait()

            # Audible cue: assistant finished speaking.
            play_ready_beep()

            playback_complete_seconds = (
                time.perf_counter()
                - pipeline_start
            )

            LAST_TTS_METRICS = {
                "first_pcm_seconds":
                    first_pcm_seconds,
                "audio_handoff_seconds":
                    audio_handoff_seconds,
                "playback_complete_seconds":
                    playback_complete_seconds
            }

            print(
                f"[TTS Metrics] "
                f"First PCM "
                f"{first_pcm_seconds:.2f}s | "
                f"Audio handoff "
                f"{audio_handoff_seconds:.2f}s | "
                f"Playback complete "
                f"{playback_complete_seconds:.2f}s"
            )

            # Playback has genuinely finished.
            LAST_TTS_END_TIME = time.perf_counter()

            return

        except StopIteration:
            print("Piper produced no audio.")

        except Exception as e:
            print(
                f"Persistent Piper error: {e}"
            )

            if aplay is not None:
                try:
                    aplay.kill()
                except Exception:
                    pass


    # --------------------------------------------------------
    # Safe fallback: original Piper CLI
    # --------------------------------------------------------

    print("[TTS] Using Piper CLI fallback.")

    piper_process = None
    aplay_process = None

    try:
        piper_process = subprocess.Popen(
            [
                "piper",
                "--model",
                PIPER_MODEL,
                "--output_raw"
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        if (
            piper_process.stdin is None
            or piper_process.stdout is None
        ):
            raise RuntimeError(
                "Could not open Piper CLI pipes."
            )

        aplay_process = subprocess.Popen(
            [
                "aplay",
                "-r", "22050",
                "-f", "S16_LE",
                "-c", "1",
                "-t", "raw",
                "-D", "plughw:1,0",
                "-q"
            ],
            stdin=piper_process.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        piper_process.stdin.write(
            (text + "\n").encode("utf-8")
        )
        piper_process.stdin.close()

        if piper_process.stdout:
            piper_process.stdout.close()

        aplay_process.wait()

        # Audible cue: assistant finished speaking.
        play_ready_beep()
        piper_process.wait()

    except Exception as e:
        print(f"Piper CLI fallback error: {e}")

        # Last-resort offline fallback.
        subprocess.run(
            ["espeak-ng", text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )


# ============================================================
# MICROPHONE RECORDING
# ============================================================

def read_exact(stream, size):
    """Read exactly size bytes from a pipe unless the stream really ends."""
    chunks = []
    remaining = size

    while remaining > 0:
        data = stream.read(remaining)

        if not data:
            return b"".join(chunks)

        chunks.append(data)
        remaining -= len(data)

    return b"".join(chunks)


def record_audio(filename, seconds=None):
    global LAST_GOOD_AMBIENT_RMS
    """
    Smart local microphone recording using ALSA arecord.

    Behaviour:
    - Calibrates ambient noise briefly.
    - Waits for the user to begin speaking.
    - Keeps a short pre-roll so the first word is not lost.
    - Allows natural pauses while speaking.
    - Ends after about 1.0 second of continuous silence.
    - Maximum utterance length is 20 seconds.
    """

    # --------------------------------------------------------
    # Acoustic settling
    # --------------------------------------------------------
    # Avoid calibrating against the final echo/reverberation
    # from Fozle's own speaker.
    if LAST_TTS_END_TIME > 0:
        elapsed_since_tts = (
            time.perf_counter()
            - LAST_TTS_END_TIME
        )

        remaining_settle = (
            POST_TTS_SETTLE_SECONDS
            - elapsed_since_tts
        )

        if remaining_settle > 0:
            print(
                f"[Mic] Acoustic settling "
                f"{remaining_settle:.2f}s..."
            )
            time.sleep(remaining_settle)

    if os.path.exists(filename):
        os.remove(filename)

    rate = int(MIC_RATE)
    channels = int(MIC_CHANNELS)
    sample_width = 2

    chunk_seconds = 0.05
    chunk_frames = int(rate * chunk_seconds)
    chunk_bytes = chunk_frames * channels * sample_width

    # Fast calibration after the short echo guard.
    # Keeps adaptive thresholds while reducing turn latency.
    calibration_seconds = 0.10
    wait_timeout = 8.0
    silence_seconds = 1.0
    max_speech_seconds = 20.0
    pre_roll_seconds = 0.4

    calibration_chunks = int(calibration_seconds / chunk_seconds)
    wait_chunks = int(wait_timeout / chunk_seconds)
    silence_chunks_needed = int(silence_seconds / chunk_seconds)
    max_speech_chunks = int(max_speech_seconds / chunk_seconds)
    pre_roll_chunks = int(pre_roll_seconds / chunk_seconds)

    command = [
        "arecord",
        "-D", MIC_DEVICE,
        "-f", "S16_LE",
        "-r", str(rate),
        "-c", str(channels),
        "-t", "raw",
        "-q"
    ]

    process = None

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0
        )

        print("Calibrating microphone...")

        # Short ALSA warm-up. 50 ms chunks keep startup responsive.
        for _ in range(2):
            data = read_exact(process.stdout, chunk_bytes)
            if len(data) != chunk_bytes:
                raise RuntimeError("Microphone stream ended unexpectedly.")

        # ----------------------------------------------------
        # Professional ambient calibration
        # ----------------------------------------------------
        # Speaker echo, ALSA startup transients, chair movement,
        # or a brief environmental sound can corrupt a 250 ms
        # calibration. Retry unusually loud calibration instead
        # of wasting the whole listening cycle.

        ambient_rms = 0
        calibration_attempts = 3

        for calibration_attempt in range(
            1,
            calibration_attempts + 1
        ):
            noise_levels = []

            for _ in range(calibration_chunks):
                data = read_exact(
                    process.stdout,
                    chunk_bytes
                )

                if len(data) != chunk_bytes:
                    raise RuntimeError(
                        "Microphone stream ended during calibration."
                    )

                noise_levels.append(
                    audioop.rms(
                        data,
                        sample_width
                    )
                )

            ambient_rms = (
                statistics.median(noise_levels)
                if noise_levels else 0
            )

            # Normal room values in our tests are usually far
            # below this. A high result is likely temporary
            # speaker echo or an input transient.
            if ambient_rms < 1200:
                break

            # If every fresh measurement is contaminated
            # by recent speaker echo, reuse the last clean
            # room measurement instead of accepting a huge
            # speech threshold.
            if (
                calibration_attempt
                == calibration_attempts
            ):

                if (
                    LAST_GOOD_AMBIENT_RMS
                    is not None
                ):

                    print(
                        f"[Mic] Echo-contaminated calibration "
                        f"({int(ambient_rms)}). "
                        f"Using cached ambient "
                        f"{int(LAST_GOOD_AMBIENT_RMS)}."
                    )

                    ambient_rms = (
                        LAST_GOOD_AMBIENT_RMS
                    )

                else:

                    # First ever listening cycle has no cache.
                    # Use a conservative fallback rather than
                    # allowing a transient to create a 3500
                    # trigger threshold.
                    print(
                        f"[Mic] No clean ambient cache yet. "
                        f"Using safe fallback."
                    )

                    ambient_rms = 150

                break

            print(
                f"[Mic] High ambient transient "
                f"({int(ambient_rms)}). "
                "Recalibrating..."
            )

            # Flush approximately 350 ms of incoming audio
            # before measuring the room again.
            flush_chunks = int(
                0.20 / chunk_seconds
            )

            for _ in range(flush_chunks):
                data = read_exact(
                    process.stdout,
                    chunk_bytes
                )

                if len(data) != chunk_bytes:
                    raise RuntimeError(
                        "Microphone stream ended during recalibration."
                    )

        # Cache only trustworthy room measurements.
        if ambient_rms < 1200:
            LAST_GOOD_AMBIENT_RMS = ambient_rms

        # Thresholds based on our Sandberg microphone tests.
        speech_threshold = max(300, int(ambient_rms * 3.0))
        speech_threshold = min(speech_threshold, 3500)

        silence_threshold = max(200, int(ambient_rms * 1.8))
        silence_threshold = min(silence_threshold, 1800)

        print(
            f"Ready. Speak naturally... "
            f"(ambient={int(ambient_rms)}, "
            f"trigger={speech_threshold})"
        )

        pre_roll = deque(maxlen=pre_roll_chunks)
        recorded_chunks = []

        speech_started = False
        waited_chunks = 0
        speech_chunks = 0
        silent_chunks = 0
        pause_message_shown = False

        while True:
            data = read_exact(process.stdout, chunk_bytes)

            if len(data) != chunk_bytes:
                break

            rms = audioop.rms(data, sample_width)

            if not speech_started:
                pre_roll.append(data)
                waited_chunks += 1

                if rms >= speech_threshold:
                    speech_started = True
                    recorded_chunks.extend(pre_roll)
                    recorded_chunks.append(data)

                    speech_chunks = 1
                    silent_chunks = 0

                    print("Speech detected.")

                elif waited_chunks >= wait_chunks:
                    print("No speech detected.")
                    return False

                continue

            recorded_chunks.append(data)
            speech_chunks += 1

            if rms <= silence_threshold:
                silent_chunks += 1

                # Keep the interaction quiet and responsive.
                # End-of-turn detection below handles natural short pauses.

                if silent_chunks >= silence_chunks_needed:
                    print("End of turn detected.")
                    break

            else:
                # Speech resumed, so the pause was not the end.
                silent_chunks = 0
                pause_message_shown = False

            if speech_chunks >= max_speech_chunks:
                print("Maximum speech duration reached.")
                break

        if not recorded_chunks:
            return False

        with wave.open(filename, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(rate)
            wav_file.writeframes(b"".join(recorded_chunks))

        duration = (
            len(recorded_chunks) * chunk_seconds
        )

        print(f"Recorded {duration:.1f} seconds.")

        return (
            os.path.exists(filename)
            and os.path.getsize(filename) > 1000
        )

    except KeyboardInterrupt:
        raise

    except Exception as e:
        print(f"Microphone recording error: {e}")
        return False

    finally:
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass


# ============================================================
# OFFLINE SPEECH TO TEXT
# ============================================================

def transcribe_audio(filename):
    """Transcribe recorded WAV locally with Faster-Whisper."""

    try:
        start = time.time()

        segments, info = whisper_model.transcribe(
            filename,
            language="en",
            beam_size=5,
            vad_filter=True,
            initial_prompt=(
                "Fozle is a privacy-focused elderly care assistant. "
                "The user may say Fozle, Finland, Helsinki, Jetson, "
                "medicine, medication, doctor, appointment, reminder, "
                "family, emergency, fall detection, and elderly care."
            )
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        elapsed = time.time() - start

        print(f"Offline transcription time: {elapsed:.2f} sec")

        return text

    except Exception as e:
        print(f"Offline transcription error: {e}")
        return ""


# ============================================================
# USER VERIFICATION
# ============================================================

def verify_user():
    """
    Authorize access to the current private memory file.

    The shared fozle_memory.txt belongs to owner_001 only.
    Authentication comes from live local face recognition,
    not from somebody simply saying the owner's name.
    """

    identity = get_current_face_identity()

    if identity is None:
        print(
            "[Privacy] Personal memory access denied: "
            "no verified face."
        )

        speak(
            "I need to recognize your face before "
            "accessing personal memory."
        )

        return False

    user_id = str(
        identity.get(
            "user_id",
            ""
        )
    )

    role = str(
        identity.get(
            "role",
            ""
        )
    )

    name = str(
        identity.get(
            "name",
            "user"
        )
    )

    if (
        user_id != "owner_001"
        or role != "owner"
    ):
        print(
            f"[Privacy] Personal memory access denied "
            f"for {name} "
            f"(ID={user_id}, role={role})."
        )

        speak(
            "This private memory belongs to the owner. "
            "Access denied."
        )

        return False

    print(
        f"[Privacy] Personal memory access authorized "
        f"for {name} "
        f"(ID={user_id})."
    )

    return True


# ============================================================
# LOCAL VOICE REMINDER CREATION
#
# Supported examples:
#
# "Remind me to take Vitamin D every day at 9 PM."
#
# "Remind me about my doctor appointment tomorrow at 2 PM."
#
# Parsing and storage are completely local.
# ============================================================

REMINDER_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6
}


def reminder_parse_time(
    value
):
    """
    Convert spoken-like times to HH:MM.

    Examples:
        9 PM
        9:30 PM
        09:30
        21:00
    """

    value = (
        value.lower()
        .strip()
        .strip(" .,!?:;")
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    # 12-hour format.
    match = re.fullmatch(
        r"(\d{1,2})"
        r"(?:[:.](\d{2}))?"
        r"\s*(am|pm)",
        value,
        flags=re.IGNORECASE
    )

    if match:

        hour = int(
            match.group(1)
        )

        minute = int(
            match.group(2)
            or
            0
        )

        am_pm = (
            match.group(3)
            .lower()
        )

        if not (
            1 <= hour <= 12
            and
            0 <= minute <= 59
        ):
            return None

        if am_pm == "am":

            if hour == 12:
                hour = 0

        else:

            if hour != 12:
                hour += 12

        return (
            f"{hour:02d}:"
            f"{minute:02d}"
        )

    # 24-hour format.
    match = re.fullmatch(
        r"(\d{1,2}):(\d{2})",
        value
    )

    if match:

        hour = int(
            match.group(1)
        )

        minute = int(
            match.group(2)
        )

        if (
            0 <= hour <= 23
            and
            0 <= minute <= 59
        ):

            return (
                f"{hour:02d}:"
                f"{minute:02d}"
            )

    return None


def reminder_spoken_time(
    hhmm
):

    try:

        value = datetime.strptime(
            hhmm,
            "%H:%M"
        )

        return value.strftime(
            "%I:%M %p"
        ).lstrip("0")

    except Exception:

        return hhmm


def reminder_parse_recurrence(
    text
):
    """
    Return weekday database string.

    daily:
        0,1,2,3,4,5,6

    Also supports:
        every Monday
        every Monday and Wednesday
    """

    clean = (
        text.lower()
        .strip()
        .strip(" .,!?:;")
    )

    if clean in {
        "daily",
        "every day",
        "everyday"
    }:

        return (
            "0,1,2,3,4,5,6",
            "every day"
        )

    if clean.startswith(
        "every "
    ):

        day_text = clean[
            len("every "):
        ]

        day_text = day_text.replace(
            " and ",
            ","
        )

        parts = [
            item.strip()
            for item
            in day_text.split(",")
            if item.strip()
        ]

        days = []

        names = []

        for item in parts:

            if (
                item
                not in
                REMINDER_WEEKDAYS
            ):
                return None

            days.append(
                REMINDER_WEEKDAYS[
                    item
                ]
            )

            names.append(
                item.capitalize()
            )

        if not days:
            return None

        db_days = ",".join(
            str(day)
            for day
            in sorted(
                set(days)
            )
        )

        if len(names) == 1:

            spoken = (
                f"every {names[0]}"
            )

        else:

            spoken = (
                "every "
                +
                ", ".join(
                    names[:-1]
                )
                +
                " and "
                +
                names[-1]
            )

        return (
            db_days,
            spoken
        )

    return None


def reminder_save_medication(
    name,
    time_hhmm,
    weekdays
):

    conn = sqlite3.connect(
        REMINDER_DB_FILE
    )

    try:

        cursor = conn.execute(
            """
            INSERT INTO medications (
                name,
                instruction,
                time_hhmm,
                weekdays,
                active,
                created_at
            )
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (
                name,
                "",
                time_hhmm,
                weekdays,
                datetime.now().isoformat(
                    timespec="seconds"
                )
            )
        )

        reminder_id = (
            cursor.lastrowid
        )

        conn.commit()

        return reminder_id

    finally:

        conn.close()



def reminder_save_one_time_medication(
    name,
    scheduled_at
):

    conn = sqlite3.connect(
        REMINDER_DB_FILE
    )

    try:

        # Ensure table exists even if this function
        # is called before the background worker
        # finishes startup.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS one_time_medications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                instruction TEXT DEFAULT '',
                scheduled_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
            """
        )

        cursor = conn.execute(
            """
            INSERT INTO one_time_medications (
                name,
                instruction,
                scheduled_at,
                active,
                created_at
            )
            VALUES (?, '', ?, 1, ?)
            """,
            (
                name,
                scheduled_at.isoformat(
                    timespec="minutes"
                ),
                datetime.now().isoformat(
                    timespec="seconds"
                )
            )
        )

        reminder_id = (
            cursor.lastrowid
        )

        conn.commit()

        return reminder_id

    finally:

        conn.close()


def reminder_save_appointment(
    title,
    start_at,
    user_id=None
):

    # --------------------------------------------------------
    # Attach every appointment to the currently verified user.
    # --------------------------------------------------------

    user_id = str(
        user_id or ""
    ).strip()

    if not user_id:

        identity = get_current_face_identity()

        if not identity:

            raise ValueError(
                "No verified user is available "
                "for this appointment."
            )

        try:
            identity_age = float(
                identity.get(
                    "age",
                    999.0
                )
            )
        except Exception:
            identity_age = 999.0

        if identity_age > 5.0:

            raise ValueError(
                "Face verification is too old "
                "for saving this appointment."
            )

        user_id = str(
            identity.get(
                "user_id",
                ""
            )
        ).strip()

    if not user_id:

        raise ValueError(
            "A verified user_id is required."
        )

    # start_at may already be a datetime.
    if isinstance(
        start_at,
        datetime
    ):

        appointment_dt = start_at

    else:

        appointment_dt = (
            datetime.fromisoformat(
                str(start_at)
                .replace(
                    " ",
                    "T"
                )
            )
        )

    conn = sqlite3.connect(
        REMINDER_DB_FILE
    )

    try:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                start_at TEXT NOT NULL,
                location TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                remind_before_min INTEGER NOT NULL DEFAULT 60,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                user_id TEXT
            )
            """
        )

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(appointments)"
            ).fetchall()
        }

        if "user_id" not in columns:

            conn.execute(
                """
                ALTER TABLE appointments
                ADD COLUMN user_id TEXT
                """
            )

        cursor = conn.execute(
            """
            INSERT INTO appointments (
                title,
                start_at,
                location,
                notes,
                remind_before_min,
                active,
                created_at,
                user_id
            )
            VALUES (?, ?, '', '', 60, 1, ?, ?)
            """,
            (
                str(title).strip(),
                appointment_dt.isoformat(
                    timespec="minutes"
                ),
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                user_id
            )
        )

        appointment_id = (
            cursor.lastrowid
        )

        conn.commit()

        return appointment_id

    finally:

        conn.close()



def reminder_parse_medication_command(
    text
):

    cleaned = (
        text.strip()
        .strip(" .!?")
    )

    # Whisper frequently places punctuation between
    # "today" and the spoken time.
    normalized = re.sub(
        r"[,?;]+",
        " ",
        cleaned
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized
    ).strip()

    # Accept:
    #   Remind me...
    #   Can you remind me...
    #   Could you remind me...
    #   Please remind me...
    prefix = re.match(
        r"^(?:can you\s+|could you\s+|please\s+)?"
        r"remind me to take\s+(.+)$",
        normalized,
        flags=re.IGNORECASE
    )

    if not prefix:
        return None

    body = (
        prefix.group(1)
        .strip()
    )

    # ========================================================
    # ONE-TIME:
    #
    # Vitamin D today at 10.25 PM
    # Vitamin D today 10.25 PM
    # Vitamin D tomorrow at 9 AM
    # ========================================================

    one_time = re.match(
        r"^(.+?)\s+"
        r"(today|tomorrow)"
        r"\s+(?:at\s+)?"
        r"(\d{1,2}"
        r"(?:[:.]\d{2})?"
        r"\s*(?:am|pm))$",
        body,
        flags=re.IGNORECASE
    )

    if one_time:

        medicine_name = (
            one_time.group(1)
            .strip()
        )

        date_word = (
            one_time.group(2)
            .lower()
        )

        time_text = (
            one_time.group(3)
            .strip()
        )

        parsed_time = (
            reminder_parse_time(
                time_text
            )
        )

        if not parsed_time:

            return {
                "error": (
                    "I understood the medication reminder, "
                    "but I could not understand the time."
                )
            }

        target_date = (
            datetime.now().date()
        )

        if date_word == "tomorrow":

            from datetime import timedelta

            target_date = (
                target_date
                +
                timedelta(
                    days=1
                )
            )

        hour, minute = map(
            int,
            parsed_time.split(":")
        )

        scheduled_at = datetime.combine(
            target_date,
            datetime.min.time()
        ).replace(
            hour=hour,
            minute=minute
        )

        if (
            scheduled_at
            <=
            datetime.now()
        ):

            return {
                "error": (
                    "That reminder time has already passed."
                )
            }

        return {
            "kind": "MEDICATION",
            "schedule_type": "ONE_TIME",
            "name": medicine_name,
            "time": parsed_time,
            "scheduled_at": scheduled_at,
            "date_word": date_word
        }


    # ========================================================
    # RECURRING:
    #
    # Vitamin D every day at 9 PM
    # ========================================================

    recurrence_pattern = (
        r"(every day|everyday|daily|"
        r"every\s+(?:monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday)"
        r"(?:\s*(?:,|and)\s*"
        r"(?:monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday))*)"
    )

    pattern_a = re.match(
        r"^(.+?)\s+"
        +
        recurrence_pattern
        +
        r"\s+at\s+(.+)$",
        body,
        flags=re.IGNORECASE
    )

    if pattern_a:

        medicine_name = (
            pattern_a.group(1)
            .strip()
        )

        recurrence_text = (
            pattern_a.group(2)
            .strip()
        )

        time_text = (
            pattern_a.group(3)
            .strip()
        )

    else:

        pattern_b = re.match(
            r"^(.+?)\s+at\s+(.+?)\s+"
            +
            recurrence_pattern
            +
            r"$",
            body,
            flags=re.IGNORECASE
        )

        if not pattern_b:

            return {
                "error": (
                    "I understood that you want a medication "
                    "reminder. Please include either today, "
                    "tomorrow, or a recurring schedule such "
                    "as every day."
                )
            }

        medicine_name = (
            pattern_b.group(1)
            .strip()
        )

        time_text = (
            pattern_b.group(2)
            .strip()
        )

        recurrence_text = (
            pattern_b.group(3)
            .strip()
        )

    parsed_time = (
        reminder_parse_time(
            time_text
        )
    )

    recurrence = (
        reminder_parse_recurrence(
            recurrence_text
        )
    )

    if not parsed_time:

        return {
            "error": (
                "I understood the medication reminder, "
                "but I could not understand the time."
            )
        }

    if not recurrence:

        return {
            "error": (
                "I could not understand the recurring schedule."
            )
        }

    weekdays, spoken_days = (
        recurrence
    )

    return {
        "kind": "MEDICATION",
        "schedule_type": "RECURRING",
        "name": medicine_name,
        "time": parsed_time,
        "weekdays": weekdays,
        "spoken_days": spoken_days
    }
def reminder_parse_appointment_date(
    value
):

    clean = (
        value.lower()
        .strip()
    )

    today = datetime.now().date()

    if clean == "today":
        return today

    if clean == "tomorrow":

        return (
            today
            +
            __import__(
                "datetime"
            ).timedelta(
                days=1
            )
        )

    try:

        return datetime.strptime(
            clean,
            "%Y-%m-%d"
        ).date()

    except Exception:
        return None


def reminder_parse_appointment_command(
    text
):

    cleaned = (
        text.strip()
        .strip(" .!?")
    )

    normalized = re.sub(
        r"[,?;]+",
        " ",
        cleaned
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized
    ).strip()

    lower = normalized.lower()

    if "appointment" not in lower:
        return None

    # Remove natural command prefix.
    prefix_match = re.match(
        r"^(?:can you\s+|could you\s+|please\s+)?"
        r"remind me\s+(?:about|of)\s+(.+)$",
        normalized,
        flags=re.IGNORECASE
    )

    if prefix_match:

        body = (
            prefix_match.group(1)
            .strip()
        )

    else:

        prefix_match = re.match(
            r"^(?:create|add|set)\s+(.+)$",
            normalized,
            flags=re.IGNORECASE
        )

        if not prefix_match:
            return None

        body = (
            prefix_match.group(1)
            .strip()
        )

    date_match = re.search(
        r"\s+"
        r"(today|tomorrow|\d{4}-\d{2}-\d{2})"
        r"\s+at\s+"
        r"(.+)$",
        body,
        flags=re.IGNORECASE
    )

    if not date_match:

        return {
            "error": (
                "I understood that you want to create "
                "an appointment reminder, but I need "
                "the date and time."
            )
        }

    date_text = (
        date_match.group(1)
        .strip()
    )

    time_text = (
        date_match.group(2)
        .strip()
    )

    parsed_date = (
        reminder_parse_appointment_date(
            date_text
        )
    )

    parsed_time = (
        reminder_parse_time(
            time_text
        )
    )

    if not parsed_date:

        return {
            "error": (
                "I could not understand the appointment date."
            )
        }

    if not parsed_time:

        return {
            "error": (
                "I could not understand the appointment time."
            )
        }

    title_part = (
        body[
            :
            date_match.start()
        ]
        .strip()
    )

    if (
        title_part.lower()
        .startswith("my ")
    ):

        title_part = (
            title_part[3:]
            .strip()
        )

    if (
        title_part.lower()
        .startswith("an ")
    ):

        title_part = (
            title_part[3:]
            .strip()
        )

    if not title_part:

        title_part = (
            "appointment"
        )

    hour, minute = map(
        int,
        parsed_time.split(":")
    )

    start_at = datetime.combine(
        parsed_date,
        datetime.min.time()
    ).replace(
        hour=hour,
        minute=minute
    )

    if start_at <= datetime.now():

        return {
            "error": (
                "That appointment time has already passed."
            )
        }

    return {
        "kind": "APPOINTMENT",
        "title": title_part,
        "start_at": start_at,
        "date_word": date_text.lower(),
        "time": parsed_time
    }
def is_reminder_create_command(
    text
):

    clean = (
        text.lower()
        .strip()
        .strip(" .!?")
    )

    has_remind_me = (
        "remind me" in clean
    )

    medication_command = (
        has_remind_me
        and
        "take " in clean
    )

    appointment_command = (
        "appointment" in clean
        and
        (
            has_remind_me
            or
            clean.startswith("create ")
            or
            clean.startswith("add ")
            or
            clean.startswith("set ")
        )
    )

    return (
        medication_command
        or
        appointment_command
    )
def wait_for_reminder_owner_verification(
    timeout=2.5
):
    """
    Do not weaken face authentication.

    If recognition briefly changes to UNKNOWN because of
    pose/lighting, allow the vision worker a short period
    to freshly recognize the owner again.

    A persistent unknown person still fails verification.
    """

    deadline = time.time() + timeout

    while time.time() < deadline:

        try:
            handle_face_events()
        except Exception:
            pass

        if reminder_verified_owner():
            return True

        time.sleep(0.10)

    try:
        handle_face_events()
    except Exception:
        pass

    return reminder_verified_owner()



# PROFESSIONAL REMINDER DIALOG V2
# ============================================================
# PROFESSIONAL REMINDER DIALOG V2
#
# OpenVoiceOS:
#   natural date/time parsing
#
# Fozle:
#   intent
#   recurrence
#   multi-turn slot filling
#   identity verification
#   confirmation
#   local SQLite storage
# ============================================================


def reminder_v2_parse_time_text(
    text
):

    payload = {
        "text": text,
        "anchor": datetime.now().isoformat(
            timespec="seconds"
        )
    }

    try:

        process = subprocess.run(
            [
                REMINDER_OVOS_PYTHON,
                REMINDER_NLU_V2
            ],
            input=json.dumps(
                payload
            ),
            capture_output=True,
            text=True,
            timeout=4
        )

        output = (
            process.stdout
            .strip()
        )

        if not output:

            print(
                "[Reminder V2] Empty OVOS response."
            )

            return None

        data = json.loads(
            output.splitlines()[-1]
        )

        if not data.get(
            "ok"
        ):

            print(
                "[Reminder V2] OVOS error:",
                data.get(
                    "error"
                )
            )

            return None

        return data

    except Exception as e:

        print(
            "[Reminder V2] Parser failure:",
            e
        )

        return None


def reminder_v2_detect_request(
    text
):

    clean = (
        text.strip()
        .strip(" .!?")
    )

    # --------------------------------------------------------
    # Medication
    # --------------------------------------------------------

    match = re.match(
        r"^(?:can you\s+|could you\s+|please\s+)?"
        r"remind me to take\s+(.+)$",
        clean,
        flags=re.IGNORECASE
    )

    if match:

        return {
            "kind": "MEDICATION",
            "body": (
                match.group(1)
                .strip()
            )
        }


    # --------------------------------------------------------
    # Appointment
    # --------------------------------------------------------

    match = re.match(
        r"^(?:can you\s+|could you\s+|please\s+)?"
        r"remind me\s+(?:about|of)\s+(.+)$",
        clean,
        flags=re.IGNORECASE
    )

    if match:

        body = (
            match.group(1)
            .strip()
        )

        if (
            "appointment"
            in body.lower()
        ):

            return {
                "kind": "APPOINTMENT",
                "body": body
            }

    return None


def reminder_v2_owner_verified():

    try:

        return (
            wait_for_reminder_owner_verification()
        )

    except Exception:

        try:

            return (
                reminder_verified_owner()
            )

        except Exception:

            return False


def reminder_v2_reset():

    global REMINDER_DIALOG_STATE

    REMINDER_DIALOG_STATE = None


def reminder_v2_new_state(
    kind
):

    return {
        "kind": kind,
        "subject": None,
        "date": None,
        "time": None,
        "recurrence": None,
        "recurrence_spoken": None,
        "stage": "COLLECTING",
        "created_monotonic": time.monotonic()
    }


def reminder_v2_state_expired():

    if not REMINDER_DIALOG_STATE:
        return True

    started = REMINDER_DIALOG_STATE.get(
        "created_monotonic",
        0.0
    )

    return (
        time.monotonic()
        -
        started
        >
        REMINDER_DIALOG_TIMEOUT
    )


def reminder_v2_clean_subject(
    value,
    kind
):

    if not value:
        return None

    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip(
        " ,.!?:;"
    )

    if kind == "APPOINTMENT":

        value = re.sub(
            r"^my\s+",
            "",
            value,
            flags=re.IGNORECASE
        )

    if not value:
        return None

    return value


def reminder_v2_apply_slots(
    state,
    parsed,
    allow_subject=True
):

    if not parsed:
        return

    dt_text = parsed.get(
        "datetime"
    )

    dt_value = None

    if dt_text:

        try:

            dt_value = (
                datetime.fromisoformat(
                    dt_text
                )
            )

        except Exception:

            dt_value = None


    recurrence = parsed.get(
        "recurrence"
    ) or {}

    if recurrence.get(
        "matched"
    ):

        state[
            "recurrence"
        ] = recurrence.get(
            "weekdays"
        )

        state[
            "recurrence_spoken"
        ] = recurrence.get(
            "spoken"
        )

        # Recurring medication does not need
        # a one-time date.
        if (
            state["kind"]
            ==
            "MEDICATION"
        ):

            state[
                "date"
            ] = None


    if (
        parsed.get(
            "has_date"
        )
        and
        dt_value is not None
        and
        not (
            state["kind"]
            ==
            "MEDICATION"
            and
            state.get(
                "recurrence"
            )
        )
    ):

        state[
            "date"
        ] = dt_value.date().isoformat()


    if (
        parsed.get(
            "has_time"
        )
        and
        dt_value is not None
    ):

        state[
            "time"
        ] = dt_value.strftime(
            "%H:%M"
        )


    if (
        allow_subject
        and
        not state.get(
            "subject"
        )
    ):

        subject = (
            reminder_v2_clean_subject(
                parsed.get(
                    "leftover"
                ),
                state[
                    "kind"
                ]
            )
        )

        # Avoid treating small temporal continuation
        # words as a reminder subject.
        if subject:

            if subject.lower() not in {
                "only",
                "today",
                "tomorrow",
                "only today",
                "only tomorrow",
                "every day",
                "daily"
            }:

                state[
                    "subject"
                ] = subject


def reminder_v2_date_speech(
    date_iso
):

    try:

        value = datetime.fromisoformat(
            date_iso
        ).date()

    except Exception:

        return date_iso

    today = datetime.now().date()

    if value == today:
        return "today"

    tomorrow = (
        today
        +
        __import__(
            "datetime"
        ).timedelta(
            days=1
        )
    )

    if value == tomorrow:
        return "tomorrow"

    value_dt = datetime.combine(
        value,
        datetime.min.time()
    )

    return (
        value_dt.strftime(
            "%A, %B %d"
        )
        .replace(
            " 0",
            " "
        )
    )


def reminder_v2_validate(
    state
):

    if not state.get(
        "subject"
    ):
        return None

    # Recurring medication.
    if (
        state["kind"]
        ==
        "MEDICATION"
        and
        state.get(
            "recurrence"
        )
    ):

        return None


    if not (
        state.get(
            "date"
        )
        and
        state.get(
            "time"
        )
    ):

        return None


    try:

        target = datetime.fromisoformat(
            state["date"]
            +
            "T"
            +
            state["time"]
        )

    except Exception:

        return None


    if target <= datetime.now():

        state[
            "time"
        ] = None

        return (
            "That time has already passed. "
            "What time should I use?"
        )

    return None


def reminder_v2_confirmation(
    state
):

    subject = state[
        "subject"
    ]

    spoken_time = (
        reminder_spoken_time(
            state[
                "time"
            ]
        )
    )


    if state[
        "kind"
    ] == "MEDICATION":

        if state.get(
            "recurrence"
        ):

            return (
                "I heard "
                f"{subject}, "
                f"{state['recurrence_spoken']} "
                f"at {spoken_time}. "
                "Should I save this reminder?"
            )

        spoken_date = (
            reminder_v2_date_speech(
                state[
                    "date"
                ]
            )
        )

        return (
            "I heard "
            f"{subject}, "
            f"{spoken_date} "
            f"at {spoken_time}. "
            "Should I save this reminder?"
        )


    spoken_date = (
        reminder_v2_date_speech(
            state[
                "date"
            ]
        )
    )

    return (
        "I heard "
        f"{subject}, "
        f"{spoken_date} "
        f"at {spoken_time}. "
        "I will remind you one hour before. "
        "Should I save this appointment?"
    )


def reminder_v2_next_question(
    state
):

    if not state.get(
        "subject"
    ):

        if (
            state[
                "kind"
            ]
            ==
            "MEDICATION"
        ):

            return (
                "What medicine should I remind you to take?"
            )

        return (
            "What appointment should I remind you about?"
        )


    if (
        state[
            "kind"
        ]
        ==
        "MEDICATION"
    ):

        if (
            not state.get(
                "recurrence"
            )
            and
            not state.get(
                "date"
            )
        ):

            return (
                "What day should I remind you? "
                "You can say today, tomorrow, "
                "or every day."
            )

        if not state.get(
            "time"
        ):

            return (
                "What time should I remind you?"
            )


    else:

        if not state.get(
            "date"
        ):

            return (
                "What day is the appointment?"
            )

        if not state.get(
            "time"
        ):

            return (
                "What time is the appointment?"
            )


    state[
        "stage"
    ] = "CONFIRMING"

    return (
        reminder_v2_confirmation(
            state
        )
    )


def reminder_v2_is_yes(
    text
):

    clean = (
        text.lower()
        .strip(" .,!?:;")
    )

    return clean in {
        "yes",
        "yes please",
        "correct",
        "confirm",
        "save it",
        "yes save it",
        "okay save it",
        "ok save it"
    }


def reminder_v2_is_no(
    text
):

    clean = (
        text.lower()
        .strip(" .,!?:;")
    )

    return clean in {
        "no",
        "no thanks",
        "cancel",
        "cancel it",
        "don't save it",
        "dont save it",
        "do not save it"
    }


def reminder_v2_save_state(
    state
):

    subject = state[
        "subject"
    ]


    # --------------------------------------------------------
    # MEDICATION
    # --------------------------------------------------------

    if (
        state[
            "kind"
        ]
        ==
        "MEDICATION"
    ):

        if state.get(
            "recurrence"
        ):

            reminder_id = (
                reminder_save_medication(
                    subject,
                    state[
                        "time"
                    ],
                    state[
                        "recurrence"
                    ]
                )
            )

            spoken_time = (
                reminder_spoken_time(
                    state[
                        "time"
                    ]
                )
            )

            print(
                "[Reminder V2] Recurring medication "
                f"saved ID={reminder_id}"
            )

            return (
                "Saved. I will remind you to take "
                f"{subject} "
                f"{state['recurrence_spoken']} "
                f"at {spoken_time}."
            )


        target = datetime.fromisoformat(
            state["date"]
            +
            "T"
            +
            state["time"]
        )

        reminder_id = (
            reminder_save_one_time_medication(
                subject,
                target
            )
        )

        spoken_date = (
            reminder_v2_date_speech(
                state[
                    "date"
                ]
            )
        )

        spoken_time = (
            reminder_spoken_time(
                state[
                    "time"
                ]
            )
        )

        print(
            "[Reminder V2] One-time medication "
            f"saved ID={reminder_id}"
        )

        return (
            "Saved. I will remind you to take "
            f"{subject} "
            f"{spoken_date} "
            f"at {spoken_time}."
        )


    # --------------------------------------------------------
    # APPOINTMENT
    # --------------------------------------------------------

    target = datetime.fromisoformat(
        state["date"]
        +
        "T"
        +
        state["time"]
    )

    appointment_id = (
        reminder_save_appointment(
            subject,
            target
        )
    )

    spoken_date = (
        reminder_v2_date_speech(
            state[
                "date"
            ]
        )
    )

    spoken_time = (
        reminder_spoken_time(
            state[
                "time"
            ]
        )
    )

    print(
        "[Reminder V2] Appointment "
        f"saved ID={appointment_id}"
    )

    return (
        "Saved. Your "
        f"{subject} is scheduled "
        f"{spoken_date} at "
        f"{spoken_time}. "
        "I will remind you one hour before."
    )



def general_reminder_reset():

    global GENERAL_REMINDER_STATE

    GENERAL_REMINDER_STATE = None


def general_reminder_parse_day(text):

    clean = str(text).lower()

    if "tomorrow" in clean:

        target = (
            datetime.now().date()
            +
            __import__("datetime").timedelta(
                days=1
            )
        )

        return target.isoformat()

    if "today" in clean:

        return (
            datetime.now()
            .date()
            .isoformat()
        )

    return None


def general_reminder_parse_time(text):

    clean = (
        str(text)
        .lower()
        .strip()
    )

    # 8 PM
    # 8:30 PM
    # 8.30 PM
    # 8 p.m.
    match = re.search(
        r"\b(\d{1,2})"
        r"(?:[:.](\d{2}))?"
        r"\s*"
        r"(a\.?m\.?|p\.?m\.?)\b",
        clean,
        flags=re.IGNORECASE
    )

    if match:

        hour = int(
            match.group(1)
        )

        minute = int(
            match.group(2)
            or
            0
        )

        marker = (
            match.group(3)
            .replace(".", "")
            .lower()
        )

        if (
            hour < 1
            or
            hour > 12
            or
            minute > 59
        ):
            return None

        if marker == "pm" and hour != 12:
            hour += 12

        if marker == "am" and hour == 12:
            hour = 0

        return f"{hour:02d}:{minute:02d}"

    # 20:30 / 20.30
    match = re.search(
        r"\b(\d{1,2})[:.](\d{2})\b",
        clean
    )

    if match:

        hour = int(
            match.group(1)
        )

        minute = int(
            match.group(2)
        )

        if (
            0 <= hour <= 23
            and
            0 <= minute <= 59
        ):

            return f"{hour:02d}:{minute:02d}"

    return None


def reminder_save_general(
    subject,
    scheduled_at,
    user_id=None
):

    user_id = str(
        user_id or ""
    ).strip()

    # Backward-compatible fallback:
    # old reminder call sites may not pass user_id yet.
    # In that case use the current fresh face identity.
    if not user_id:

        identity = get_current_face_identity()

        if not identity:
            raise ValueError(
                "No verified face identity is available "
                "for this personal reminder."
            )

        try:
            identity_age = float(
                identity.get("age", 999.0)
            )
        except Exception:
            identity_age = 999.0

        if identity_age > 5.0:
            raise ValueError(
                "Face identity is too old for "
                "saving a personal reminder."
            )

        user_id = str(
            identity.get("user_id", "")
        ).strip()

    if not user_id:
        raise ValueError(
            "A verified user_id is required "
            "for a personal reminder."
        )

    conn = sqlite3.connect(
        REMINDER_DB_FILE
    )

    try:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS general_reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                user_id TEXT
            )
            """
        )

        # Safe migration for an older database.
        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(general_reminders)"
            ).fetchall()
        }

        if "user_id" not in columns:

            conn.execute(
                """
                ALTER TABLE general_reminders
                ADD COLUMN user_id TEXT
                """
            )

        cursor = conn.execute(
            """
            INSERT INTO general_reminders (
                subject,
                scheduled_at,
                active,
                created_at,
                user_id
            )
            VALUES (?, ?, 1, ?, ?)
            """,
            (
                subject,
                scheduled_at.isoformat(
                    timespec="minutes"
                ),
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                user_id
            )
        )

        reminder_id = cursor.lastrowid

        conn.commit()

        return reminder_id

    finally:

        conn.close()



# Local reminder upgrades: leave medication and appointment paths unchanged.
ENHANCED_REMINDER_PENDING = None


def enhanced_reminder_identity():
    """Require a fresh, verified face and a stable user ID."""
    if not reminder_verified_user():
        return None
    identity = get_current_face_identity()
    if not identity:
        return None
    try:
        age = float(identity.get("age", 999))
    except (TypeError, ValueError):
        return None
    user_id = str(identity.get("user_id", "")).strip()
    return user_id if user_id and age <= 5.0 else None


def enhanced_relative_target(text, allow_bare=False):
    """Return (target, start_offset) for an explicit relative-time suffix."""
    number = (
        r"\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|fifteen|twenty|thirty|forty|forty five|sixty"
    )
    pattern = (
        r"(?:(?:in|after)\s+)?"
        r"(?P<count>" + number + r"|half\s+an?)\s+"
        r"(?P<unit>minutes?|hours?)"
        r"(?:\s+(?:later|from\s+now))?\s*$"
    )
    clean = str(text).lower().strip(" .!?\t\n")
    match = re.search(pattern, clean)
    if not match:
        return None
    phrase = clean[match.start():]
    if not allow_bare and not (
        phrase.startswith("in ") or phrase.startswith("after ")
        or phrase.endswith(" later") or phrase.endswith(" from now")
    ):
        return None
    count = match.group("count")
    words = {
        "a": 1, "an": 1, "one": 1, "two": 2, "three": 3,
        "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
        "forty five": 45, "sixty": 60,
    }
    if count.startswith("half "):
        if not match.group("unit").startswith("hour"):
            return None
        minutes = 30
    else:
        amount = int(count) if count.isdigit() else words.get(count)
        if amount is None:
            return None
        minutes = amount * (60 if match.group("unit").startswith("hour") else 1)
    if not 1 <= minutes <= 1440:
        return None
    # Storage is minute precision: round up, never schedule earlier than asked.
    target = datetime.now() + __import__("datetime").timedelta(minutes=minutes)
    if target.second or target.microsecond:
        target = target.replace(second=0, microsecond=0) + __import__("datetime").timedelta(minutes=1)
    return target, match.start()


def answer_enhanced_reminder(text):
    """Relative one-time reminders and verified, confirmed cancellations."""
    global ENHANCED_REMINDER_PENDING, GENERAL_REMINDER_STATE
    clean = str(text).lower().strip(" .!?,")
    # Whisper may insert a comma after Cancel/Delete.
    clean = re.sub(
        r"^(cancel|delete|remove)\s*[,;:]\s*",
        r"\1 ",
        clean
    )
    clean = re.sub(r"\s+", " ", clean)
    now_mono = time.monotonic()

    if ENHANCED_REMINDER_PENDING and (
        now_mono - ENHANCED_REMINDER_PENDING["created"] > 180
    ):
        ENHANCED_REMINDER_PENDING = None

    # Keep the user bound to the identity that began relative confirmation.
    if (
        GENERAL_REMINDER_STATE
        and GENERAL_REMINDER_STATE.get("stage") == "WAITING_CONFIRM"
        and GENERAL_REMINDER_STATE.get("enhanced_user_id")
        and clean in ("yes", "yes please", "yeah", "yep", "confirm")
        and enhanced_reminder_identity() != GENERAL_REMINDER_STATE["enhanced_user_id"]
    ):
        return "Please look at me so I can verify the same user before saving."

    pending = ENHANCED_REMINDER_PENDING
    if pending:
        uid = enhanced_reminder_identity()
        if not uid or uid != pending["user_id"]:
            return "Please look at me so I can verify the same user before continuing."
        if pending["kind"] == "subject":
            if clean in ("cancel", "stop", "no", "never mind"):
                ENHANCED_REMINDER_PENDING = None
                return "Okay, I did not save that reminder."
            if not clean or clean in ("yes", "okay", "ok"):
                return "What should I remind you about?"
            subject = str(text).strip(" .!?,")
            target = pending["target"]
            ENHANCED_REMINDER_PENDING = None
            GENERAL_REMINDER_STATE = {
                "stage": "WAITING_CONFIRM", "subject": subject,
                "date": target.date().isoformat(),
                "time": target.strftime("%H:%M"),
                "created_monotonic": now_mono,
                "enhanced_user_id": uid,
            }
            return (
                f"I will remind you to {subject} at "
                f"{target.strftime('%I:%M %p')} on "
                f"{target.strftime('%B %d')}. Should I save this reminder?"
            )
        if pending["kind"] == "cancel":
            if clean in ("no", "nope", "cancel", "stop", "never mind"):
                ENHANCED_REMINDER_PENDING = None
                return "Okay. I did not cancel the saved reminder."
            if clean not in ("yes", "yes please", "yeah", "yep", "confirm"):
                return "Please say yes to cancel the saved reminder, or no to keep it."
            conn = sqlite3.connect(REMINDER_DB_FILE)
            try:
                cur = conn.execute(
                    "UPDATE general_reminders SET active=0 "
                    "WHERE id=? AND user_id=? AND active=1",
                    (pending["id"], uid),
                )
                conn.commit()
                changed = cur.rowcount == 1
            except sqlite3.Error:
                return "I could not cancel that reminder. Please try again."
            finally:
                conn.close()
                ENHANCED_REMINDER_PENDING = None
            if changed:
                print(f"[Reminder General] Deactivated ID={pending['id']}")
                return f"Cancelled the saved reminder: {pending['subject']}."
            return "That reminder is no longer active. No change was made."

    # Complete an existing general-reminder dialogue using relative time.
    relative = enhanced_relative_target(clean, allow_bare=True)
    if (
        relative and GENERAL_REMINDER_STATE
        and GENERAL_REMINDER_STATE.get("subject")
        and GENERAL_REMINDER_STATE.get("stage") != "WAITING_CONFIRM"
        and re.fullmatch(
            r"(?:(?:in|after)\s+)?[a-z\d ]+\s+(?:minutes?|hours?)"
            r"(?:\s+(?:later|from now))?", clean,
        )
    ):
        uid = enhanced_reminder_identity()
        if not uid:
            return "I cannot verify a registered user. Please look at me and try again."
        target = relative[0]
        GENERAL_REMINDER_STATE.update({
            "date": target.date().isoformat(),
            "time": target.strftime("%H:%M"),
            "stage": "WAITING_CONFIRM",
            "created_monotonic": now_mono,
            "enhanced_user_id": uid,
        })
        subject = GENERAL_REMINDER_STATE["subject"]
        return (
            f"I will remind you to {subject} at "
            f"{target.strftime('%I:%M %p')} on {target.strftime('%B %d')}. "
            "Should I save this reminder?"
        )

    # Cancel a *saved* general reminder, never a medication/appointment.
    cancel = re.fullmatch(
        r"(?:please\s+)?(?:cancel|delete|remove)\s+(.+?)\s+reminder(?:s)?",
        clean,
    ) or re.fullmatch(
        r"(?:please\s+)?(?:cancel|delete|remove)\s+reminder(?:\s+(?:number\s+)?\d+)?",
        clean,
    )
    if cancel:
        uid = enhanced_reminder_identity()
        if not uid:
            return "I cannot verify a registered user. Please look at me and try again."
        identifier = re.search(r"\b(?:number\s+)?(\d+)\s*$", clean)
        requested_id = int(identifier.group(1)) if identifier else None
        wanted = "" if requested_id else (
            re.sub(r"^(?:(?:the|a|my|an)\s+)+", "", cancel.group(1)).strip()
            if cancel.lastindex else ""
        )
        if not wanted and requested_id is None:
            return "Which general reminder should I cancel? Please say its subject."
        if re.search(r"\b(?:medication|medicine|pill|appointment)\b", wanted):
            return (
                "This command cannot cancel medication or appointment reminders. "
                "No reminder was changed."
            )
        conn = sqlite3.connect(REMINDER_DB_FILE)
        try:
            rows = conn.execute(
                "SELECT id, subject FROM general_reminders "
                "WHERE user_id=? AND active=1 ORDER BY scheduled_at",
                (uid,),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        finally:
            conn.close()
        candidates = [
            (rid, subject) for rid, subject in rows
            if (rid == requested_id if requested_id else
                (wanted and wanted in subject.lower()))
        ]
        if not candidates:
            return "I found no matching active general reminder for your profile."
        if len(candidates) > 1:
            options = ", ".join(
                f"number {rid}: {name}" for rid, name in candidates[:3]
            )
            return (
                f"Several reminders match: {options}. "
                "Say cancel reminder number followed by its ID."
            )
        rid, subject = candidates[0]
        ENHANCED_REMINDER_PENDING = {
            "kind": "cancel", "id": rid, "subject": subject,
            "user_id": uid, "created": now_mono,
        }
        return f"Do you want to cancel your saved reminder: {subject}? Say yes or no."

    # Never let an unsupported cancellation be falsely confirmed by Ollama.
    if re.match(r"^(?:please\s+)?(?:cancel|delete|remove)\b", clean) and re.search(
        r"\b(?:reminder|appointment)\b", clean
    ):
        return "I could not identify a general reminder to cancel. No reminder was changed."

    # Create a new general reminder directly with a relative time.
    if relative:
        target, offset = relative
        command = clean[:offset].strip()
        command = re.sub(r"\s+(?:in|after)$", "", command).strip()
        direct = re.fullmatch(
            r"(?:(?:please|can you|could you)\s+)?remind me to\s+(.+)",
            command,
        )
        start = re.fullmatch(
            r"(?:please\s+)?(?:create|add|set|make)\s+"
            r"(?:a\s+|one\s+)?test\s+reminder", command,
        )
        if direct or start:
            uid = enhanced_reminder_identity()
            if not uid:
                return "I cannot verify a registered user. Please look at me and try again."
            if direct:
                subject = direct.group(1).strip()
                if subject.startswith("take "):
                    return None  # Keep medication reminders in their existing flow.
                GENERAL_REMINDER_STATE = {
                    "stage": "WAITING_CONFIRM", "subject": subject,
                    "date": target.date().isoformat(),
                    "time": target.strftime("%H:%M"),
                    "created_monotonic": now_mono,
                    "enhanced_user_id": uid,
                }
                return (
                    f"I will remind you to {subject} at "
                    f"{target.strftime('%I:%M %p')} on "
                    f"{target.strftime('%B %d')}. Should I save this reminder?"
                )
            ENHANCED_REMINDER_PENDING = {
                "kind": "subject", "target": target,
                "user_id": uid, "created": now_mono,
            }
            return "What should I remind you about?"
    return None


def answer_extended_reminder_command(
    text
):
    """
    Local deterministic routing for:
      - ordinary/general reminders
      - common medication/appointment creation phrases

    No Ollama is used here.
    """

    global GENERAL_REMINDER_STATE
    global REMINDER_DIALOG_STATE

    now_mono = time.monotonic()

    clean = (
        str(text)
        .lower()
        .translate(
            str.maketrans(
                "",
                "",
                "?!,;"
            )
        )
        .strip()
    )

    clean = re.sub(
        r"\s+",
        " ",
        clean
    ).strip(" .")


    # --------------------------------------------------------
    # Expire incomplete general reminder dialog.
    # --------------------------------------------------------

    if GENERAL_REMINDER_STATE:

        started = (
            GENERAL_REMINDER_STATE
            .get(
                "created_monotonic",
                0.0
            )
        )

        if (
            now_mono
            -
            started
            >
            GENERAL_REMINDER_TIMEOUT
        ):

            general_reminder_reset()


    # --------------------------------------------------------
    # Existing "Add a reminder" dialog:
    # allow "general reminder" as third category.
    # --------------------------------------------------------

    if (
        REMINDER_DIALOG_STATE
        and
        REMINDER_DIALOG_STATE.get(
            "stage"
        )
        ==
        "CHOOSING_KIND"
        and
        clean
        in {
            "general",
            "normal",
            "general reminder",
            "normal reminder",
            "ordinary reminder",
            "the general reminder",
            "the normal reminder",
            "the ordinary reminder"
        }
    ):

        if not reminder_verified_user():

            return (
                "I can create that reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        REMINDER_DIALOG_STATE = None

        GENERAL_REMINDER_STATE = {
            "stage": "SUBJECT",
            "subject": None,
            "date": None,
            "time": None,
            "created_monotonic": now_mono
        }

        return (
            "What should I remind you about?"
        )


    # --------------------------------------------------------
    # Generic reminder creation phrases.
    #
    # Examples:
    #   Add a reminder
    #   Add one reminder
    #   Can I add a reminder
    #   Can I add a one reminder
    #   Can you create one reminder
    #
    # Keep this local so these commands never fall through
    # to Ollama.
    # --------------------------------------------------------

    generic_start = re.fullmatch(
        r"(?:(?:can|could)\s+(?:i|you)\s+|please\s+)?"
        r"(?:add|create|set|make)"
        r"\s+"
        r"(?:(?:a\s+one|a|one)\s+)?"
        r"reminder(?:\\s+for\\s+me)?",
        clean,
        flags=re.IGNORECASE
    )

    if generic_start:

        if not reminder_verified_user():

            return (
                "I can create that reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        state = (
            reminder_v2_new_state(
                None
            )
        )

        state["stage"] = "CHOOSING_KIND"

        REMINDER_DIALOG_STATE = state

        return (
            "Is it a medication reminder, "
            "appointment reminder, or general reminder?"
        )


    # --------------------------------------------------------
    # Common medication creation phrases.
    # Fixes: "Add one medication reminder"
    # --------------------------------------------------------

    medication_start = re.fullmatch(
        r"(?:can you\s+|could you\s+|please\s+)?"
        r"(?:add|create|set|make)"
        r"\s+(?:a\s+|one\s+)?"
        r"(?:medication|medicine|pill)"
        r"\s+reminder",
        clean,
        flags=re.IGNORECASE
    )

    if medication_start:

        if not reminder_verified_user():

            return (
                "I can create that medication reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        REMINDER_DIALOG_STATE = (
            reminder_v2_new_state(
                "MEDICATION"
            )
        )

        return (
            reminder_v2_next_question(
                REMINDER_DIALOG_STATE
            )
        )


    # --------------------------------------------------------
    # Common appointment creation phrases.
    # --------------------------------------------------------

    appointment_start = re.fullmatch(
        r"(?:can you\s+|could you\s+|please\s+)?"
        r"(?:add|create|set|make)"
        r"\s+(?:a\s+|one\s+)?"
        r"appointment"
        r"\s+reminder",
        clean,
        flags=re.IGNORECASE
    )

    if appointment_start:

        if not reminder_verified_user():

            return (
                "I can create that appointment reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        REMINDER_DIALOG_STATE = (
            reminder_v2_new_state(
                "APPOINTMENT"
            )
        )

        return (
            reminder_v2_next_question(
                REMINDER_DIALOG_STATE
            )
        )


    # --------------------------------------------------------
    # Direct general reminder:
    # "Remind me to call my brother tomorrow at 8 PM"
    #
    # Medication "remind me to take ..." remains handled by
    # the existing medication reminder code.
    # --------------------------------------------------------

    direct = re.match(
        r"^(?:can you\s+|could you\s+|please\s+)?"
        r"remind me to\s+(.+?)\s+"
        r"(today|tomorrow)\s+"
        r"(?:at\s+)?(.+)$",
        clean,
        flags=re.IGNORECASE
    )

    if direct:

        subject = (
            direct.group(1)
            .strip(" .")
        )

        if subject.lower().startswith(
            "take "
        ):
            return None

        date_text = (
            direct.group(2)
        )

        time_text = (
            direct.group(3)
        )

        date_value = (
            general_reminder_parse_day(
                date_text
            )
        )

        time_value = (
            general_reminder_parse_time(
                time_text
            )
        )

        if not time_value:
            return (
                "I understood the reminder, "
                "but I could not understand the time."
            )

        if not reminder_verified_user():

            return (
                "I can create that reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        target = datetime.fromisoformat(
            date_value
            +
            "T"
            +
            time_value
        )

        if target <= datetime.now():

            return (
                "That time has already passed. "
                "Please give me a future time."
            )

        identity = (
            get_current_face_identity()
        )

        user_id = (
            str(
                identity.get(
                    "user_id",
                    ""
                )
            ).strip()
            if identity
            else ""
        )

        if not user_id:

            return (
                "I cannot verify your identity. "
                "Please look at me and say yes again."
            )

        reminder_id = (
            reminder_save_general(
                subject,
                target,
                user_id
            )
        )

        print(
            "[Reminder General] Saved "
            f"ID={reminder_id}"
        )

        return (
            "Saved. I will remind you to "
            f"{subject} "
            f"{reminder_v2_date_speech(date_value)} "
            f"at {reminder_spoken_time(time_value)}."
        )


    # --------------------------------------------------------
    # Start explicit general reminder dialog.
    # --------------------------------------------------------

    general_start_phrases = {
        "add a general reminder",
        "add one general reminder",
        "add general reminder",
        "create a general reminder",
        "create one general reminder",
        "set a general reminder",
        "set one general reminder",
        "make a general reminder",
        "add a normal reminder",
        "add one normal reminder",
        "add normal reminder",
        "create a normal reminder",
        "set a normal reminder"
    }

    if (
        not GENERAL_REMINDER_STATE
        and
        clean in general_start_phrases
    ):

        if not reminder_verified_user():

            return (
                "I can create that reminder, "
                "but I cannot currently verify a registered user. "
                "Please look at me and ask again."
            )

        GENERAL_REMINDER_STATE = {
            "stage": "SUBJECT",
            "subject": None,
            "date": None,
            "time": None,
            "created_monotonic": now_mono
        }

        return (
            "What should I remind you about?"
        )


    if not GENERAL_REMINDER_STATE:
        return None


    state = GENERAL_REMINDER_STATE
    stage = state.get(
        "stage"
    )


    # --------------------------------------------------------
    # Cancel
    # --------------------------------------------------------

    if reminder_v2_is_no(text):

        general_reminder_reset()

        return (
            "Okay. I cancelled that reminder."
        )


    # --------------------------------------------------------
    # Subject
    # --------------------------------------------------------

    if stage == "SUBJECT":

        subject_text = (
            str(text)
            .strip()
            .strip(" .!?")
        )

        filler_words = {
            "okay",
            "ok",
            "yes",
            "yes please",
            "sure",
            "alright",
            "all right",
            "yeah",
            "yep"
        }

        if (
            not subject_text
            or
            subject_text.lower()
            in filler_words
        ):

            return (
                "Please tell me what "
                "I should remind you about."
            )


        # Accept a complete natural reply such as:
        # "Today, call my brother at 11.45 PM"
        combined = re.match(
            r"^(today|tomorrow)"
            r"\s*,?\s*"
            r"(.+?)"
            r"\s+at\s+"
            r"(.+)$",
            subject_text,
            flags=re.IGNORECASE
        )

        if combined:

            date_value = (
                general_reminder_parse_day(
                    combined.group(1)
                )
            )

            time_value = (
                general_reminder_parse_time(
                    combined.group(3)
                )
            )

            if time_value:

                state["subject"] = (
                    combined.group(2)
                    .strip(" .")
                )

                state["date"] = date_value
                state["time"] = time_value

                state["stage"] = (
                    "WAITING_CONFIRM"
                )

                return (
                    "I will remind you to "
                    f"{state['subject']} "
                    f"{reminder_v2_date_speech(state['date'])} "
                    f"at {reminder_spoken_time(state['time'])}. "
                    "Should I save this reminder?"
                )


        # Also accept:
        # "Call my brother tomorrow at 8 PM"
        combined = re.match(
            r"^(.+?)"
            r"\s+(today|tomorrow)"
            r"\s+at\s+"
            r"(.+)$",
            subject_text,
            flags=re.IGNORECASE
        )

        if combined:

            date_value = (
                general_reminder_parse_day(
                    combined.group(2)
                )
            )

            time_value = (
                general_reminder_parse_time(
                    combined.group(3)
                )
            )

            if time_value:

                state["subject"] = (
                    combined.group(1)
                    .strip(" .")
                )

                state["date"] = date_value
                state["time"] = time_value

                state["stage"] = (
                    "WAITING_CONFIRM"
                )

                return (
                    "I will remind you to "
                    f"{state['subject']} "
                    f"{reminder_v2_date_speech(state['date'])} "
                    f"at {reminder_spoken_time(state['time'])}. "
                    "Should I save this reminder?"
                )


        state["subject"] = subject_text
        state["stage"] = "DATE"

        return (
            "What day should I remind you? "
            "You can say today or tomorrow."
        )


    # --------------------------------------------------------
    # Date
    # --------------------------------------------------------

    if stage == "DATE":

        date_value = (
            general_reminder_parse_day(
                text
            )
        )

        if not date_value:

            return (
                "Please say today or tomorrow."
            )

        state["date"] = date_value

        # Also accept:
        # "Tomorrow at 8 PM"
        time_value = (
            general_reminder_parse_time(
                text
            )
        )

        if time_value:

            state["time"] = time_value
            state["stage"] = "CONFIRM"

        else:

            state["stage"] = "TIME"

            return (
                "What time should I remind you?"
            )


    # --------------------------------------------------------
    # Time
    # --------------------------------------------------------

    if state.get("stage") == "TIME":

        time_value = (
            general_reminder_parse_time(
                text
            )
        )

        if not time_value:

            return (
                "I could not understand the time. "
                "Please say something like 8 PM "
                "or 8:30 PM."
            )

        state["time"] = time_value
        state["stage"] = "CONFIRM"


    # --------------------------------------------------------
    # Confirmation
    # --------------------------------------------------------

    if state.get("stage") == "CONFIRM":

        # First entry into confirmation.
        if clean not in {
            "yes",
            "yes please",
            "confirm",
            "save it",
            "yes save it",
            "okay save it",
            "ok save it"
        }:

            state["stage"] = (
                "WAITING_CONFIRM"
            )

            return (
                "I will remind you to "
                f"{state['subject']} "
                f"{reminder_v2_date_speech(state['date'])} "
                f"at {reminder_spoken_time(state['time'])}. "
                "Should I save this reminder?"
            )


    if state.get("stage") == "WAITING_CONFIRM":

        if reminder_v2_is_no(text):

            general_reminder_reset()

            return (
                "Okay. I cancelled that reminder."
            )

        if not reminder_v2_is_yes(text):

            return (
                "Please say yes to save it, "
                "or no to cancel it."
            )

        if not reminder_verified_user():

            return (
                "I cannot currently verify a registered user. "
                "Please look at me and say yes again."
            )

        target = datetime.fromisoformat(
            state["date"]
            +
            "T"
            +
            state["time"]
        )

        if target <= datetime.now():

            state["stage"] = "TIME"
            state["time"] = None

            return (
                "That time has already passed. "
                "Please give me a future time."
            )

        subject = state[
            "subject"
        ]

        date_value = state[
            "date"
        ]

        time_value = state[
            "time"
        ]

        reminder_id = (
            reminder_save_general(
                subject,
                target
            )
        )

        print(
            "[Reminder General] Saved "
            f"ID={reminder_id}"
        )

        general_reminder_reset()

        return (
            "Saved. I will remind you to "
            f"{subject} "
            f"{reminder_v2_date_speech(date_value)} "
            f"at {reminder_spoken_time(time_value)}."
        )


    return None


def answer_reminder_create_command(
    text
):

    global REMINDER_DIALOG_STATE


    # ========================================================
    # EXPIRE OLD INCOMPLETE DIALOG
    # ========================================================

    if (
        REMINDER_DIALOG_STATE
        and
        reminder_v2_state_expired()
    ):

        print(
            "[Reminder V2] Pending dialog expired."
        )

        reminder_v2_reset()


    # ========================================================
    # CONTINUE EXISTING REMINDER DIALOG
    # ========================================================

    if REMINDER_DIALOG_STATE:

        state = (
            REMINDER_DIALOG_STATE
        )


        # ----------------------------------------------------
        # GENERIC REMINDER TYPE SELECTION
        # ----------------------------------------------------

        if (
            state.get("stage")
            ==
            "CHOOSING_KIND"
        ):

            choice = (
                text.lower()
                .translate(
                    str.maketrans(
                        "",
                        "",
                        "?!.,"
                    )
                )
                .strip()
            )

            if reminder_v2_is_no(text):
                reminder_v2_reset()

                return (
                    "Okay. I cancelled that reminder."
                )

            medication_words = (
                "medication",
                "medicine",
                "pill",
                "tablet"
            )

            appointment_words = (
                "appointment",
                "doctor",
                "meeting"
            )

            if any(
                word in choice
                for word in medication_words
            ):
                state = (
                    reminder_v2_new_state(
                        "MEDICATION"
                    )
                )

                REMINDER_DIALOG_STATE = state

                return (
                    reminder_v2_next_question(
                        state
                    )
                )

            if any(
                word in choice
                for word in appointment_words
            ):
                state = (
                    reminder_v2_new_state(
                        "APPOINTMENT"
                    )
                )

                REMINDER_DIALOG_STATE = state

                return (
                    reminder_v2_next_question(
                        state
                    )
                )

            return (
                "Please say medication reminder, "
                "appointment reminder, or general reminder."
            )


        # ----------------------------------------------------
        # CONFIRMATION
        # ----------------------------------------------------

        if (
            state.get(
                "stage"
            )
            ==
            "CONFIRMING"
        ):

            if reminder_v2_is_yes(
                text
            ):

                if not reminder_v2_owner_verified():

                    return (
                        "I cannot currently verify the owner. "
                        "Please look at me and say yes again."
                    )

                reply = (
                    reminder_v2_save_state(
                        state
                    )
                )

                reminder_v2_reset()

                return reply


            if reminder_v2_is_no(
                text
            ):

                reminder_v2_reset()

                return (
                    "Okay. I cancelled that reminder."
                )


            return (
                "Please say yes to save it, "
                "or no to cancel it."
            )


        # ----------------------------------------------------
        # COLLECT MISSING INFORMATION
        # ----------------------------------------------------

        if reminder_v2_is_no(
            text
        ):

            reminder_v2_reset()

            return (
                "Okay. I cancelled that reminder."
            )


        # ----------------------------------------------------
        # SIMPLE DATE / RECURRENCE CONTINUATIONS
        #
        # Handle short natural replies deterministically:
        # "Today", "Tomorrow", "Every day".
        # This avoids depending on the external date parser
        # for very short dialog answers.
        # ----------------------------------------------------

        clean_continuation = (
            text.lower()
            .translate(
                str.maketrans(
                    "",
                    "",
                    "?!.,"
                )
            )
            .strip()
        )

        simple_slot_applied = False

        if clean_continuation in {
            "today",
            "today only",
            "only today"
        }:

            state["date"] = (
                datetime.now()
                .date()
                .isoformat()
            )

            state["recurrence"] = None
            state["recurrence_spoken"] = None

            simple_slot_applied = True

        elif clean_continuation in {
            "tomorrow",
            "tomorrow only",
            "only tomorrow"
        }:

            tomorrow = (
                datetime.now().date()
                +
                __import__("datetime").timedelta(
                    days=1
                )
            )

            state["date"] = (
                tomorrow.isoformat()
            )

            state["recurrence"] = None
            state["recurrence_spoken"] = None

            simple_slot_applied = True

        elif (
            state.get("kind")
            ==
            "MEDICATION"
            and
            clean_continuation
            in {
                "every day",
                "everyday",
                "daily"
            }
        ):

            state["recurrence"] = (
                "0,1,2,3,4,5,6"
            )

            state["recurrence_spoken"] = (
                "every day"
            )

            state["date"] = None

            simple_slot_applied = True


        if not simple_slot_applied:

            parsed = (
                reminder_v2_parse_time_text(
                    text
                )
            )

            if parsed:

                reminder_v2_apply_slots(
                    state,
                    parsed,
                    allow_subject=True
                )


        validation_reply = (
            reminder_v2_validate(
                state
            )
        )

        if validation_reply:

            return validation_reply


        return (
            reminder_v2_next_question(
                state
            )
        )


    # ========================================================
    # NEW REMINDER REQUEST
    # ========================================================

    clean_request = (
        text.lower()
        .translate(
            str.maketrans(
                "",
                "",
                "?!.,"
            )
        )
        .strip()
    )

    generic_reminder_phrases = {
        "add a reminder",
        "add one reminder",
        "create a reminder",
        "create one reminder",
        "set a reminder",
        "set one reminder",
        "make a reminder",
        "make one reminder",
        "can you add a reminder",
        "can you add one reminder",
        "can you create a reminder",
        "can you create one reminder",
        "can you set a reminder",
        "can you set one reminder",
        "can you make a reminder",
        "can you make one reminder",
        "i need a reminder",
        "i want a reminder",
        "i want to add a reminder",
        "remind me"
    }

    if clean_request in generic_reminder_phrases:

        if not reminder_v2_owner_verified():

            return (
                "I can create that reminder, "
                "but I cannot currently verify the owner. "
                "Please look at me and ask again."
            )

        state = (
            reminder_v2_new_state(
                None
            )
        )

        state["stage"] = "CHOOSING_KIND"

        REMINDER_DIALOG_STATE = state

        return (
            "Is it a medication reminder, "
            "appointment reminder, or general reminder?"
        )


    request = (
        reminder_v2_detect_request(
            text
        )
    )

    if request is None:

        return None


    # Private schedule creation requires
    # a currently verified registered user.
    if not reminder_verified_user():

        return (
            "I can create that reminder, "
            "but I cannot currently verify a registered user. "
            "Please look at me and ask again."
        )


    state = (
        reminder_v2_new_state(
            request[
                "kind"
            ]
        )
    )

    REMINDER_DIALOG_STATE = state


    parsed = (
        reminder_v2_parse_time_text(
            request[
                "body"
            ]
        )
    )

    if parsed:

        reminder_v2_apply_slots(
            state,
            parsed,
            allow_subject=True
        )


    validation_reply = (
        reminder_v2_validate(
            state
        )
    )

    if validation_reply:

        return validation_reply


    return (
        reminder_v2_next_question(
            state
        )
    )
def reminder_time_to_speech(
    hhmm
):

    try:

        dt = datetime.strptime(
            hhmm,
            "%H:%M"
        )

        return dt.strftime(
            "%I:%M %p"
        ).lstrip("0")

    except Exception:

        return hhmm


def reminder_days_to_speech(
    weekdays
):

    if weekdays == "0,1,2,3,4,5,6":
        return "every day"

    names = {
        "0": "Monday",
        "1": "Tuesday",
        "2": "Wednesday",
        "3": "Thursday",
        "4": "Friday",
        "5": "Saturday",
        "6": "Sunday"
    }

    days = [
        names[x]
        for x
        in weekdays.split(",")
        if x in names
    ]

    if not days:
        return ""

    if len(days) == 1:
        return f"on {days[0]}"

    return (
        "on "
        +
        ", ".join(
            days[:-1]
        )
        +
        " and "
        +
        days[-1]
    )


def get_reminder_summary():

    # --------------------------------------------------------
    # Multi-user privacy:
    # only show reminders belonging to the currently
    # face-verified registered user.
    # --------------------------------------------------------

    try:
        identity = get_current_face_identity()
    except Exception:
        identity = None

    if not identity:

        return (
            "I need to recognize you before I can "
            "show personal reminders."
        )

    user_id = str(
        identity.get(
            "user_id",
            ""
        )
    ).strip()

    user_name = str(
        identity.get(
            "name",
            "you"
        )
    ).strip()

    if not user_id:

        return (
            "I cannot verify your user profile "
            "right now."
        )

    if not os.path.exists(
        REMINDER_DB_FILE
    ):

        return (
            f"{user_name}, you do not have "
            "any saved reminders."
        )

    conn = sqlite3.connect(
        REMINDER_DB_FILE
    )

    conn.row_factory = sqlite3.Row


    # --------------------------------------------------------
    # Automatically archive overdue one-time items.
    #
    # We use a short 10-minute grace period so a reminder
    # is not removed immediately if delivery is slightly late.
    # History remains in the database with active = 0.
    # --------------------------------------------------------

    cleanup_cutoff = (
        datetime.now()
        -
        timedelta(minutes=10)
    ).isoformat(
        timespec="minutes"
    )

    try:
        conn.execute(
            """
            UPDATE general_reminders
            SET active = 0
            WHERE active = 1
              AND scheduled_at < ?
            """,
            (
                cleanup_cutoff,
            )
        )

        conn.execute(
            """
            UPDATE one_time_medications
            SET active = 0
            WHERE active = 1
              AND scheduled_at < ?
            """,
            (
                cleanup_cutoff,
            )
        )

        # Appointments are archived after their start time
        # has been passed by one hour.
        appointment_cutoff = (
            datetime.now()
            -
            timedelta(hours=1)
        ).isoformat(
            timespec="minutes"
        )

        conn.execute(
            """
            UPDATE appointments
            SET active = 0
            WHERE active = 1
              AND start_at < ?
            """,
            (
                appointment_cutoff,
            )
        )

        conn.commit()

    except sqlite3.Error as cleanup_error:
        print(
            "[Reminder Cleanup] "
            f"Database cleanup warning: {cleanup_error}"
        )


    try:

        medications = conn.execute(
            """
            SELECT *
            FROM medications
            WHERE active = 1
              AND user_id = ?
            ORDER BY time_hhmm
            """,
            (
                user_id,
            )
        ).fetchall()

        one_time_meds = conn.execute(
            """
            SELECT *
            FROM one_time_medications
            WHERE active = 1
              AND user_id = ?
            ORDER BY scheduled_at
            """,
            (
                user_id,
            )
        ).fetchall()

        appointments = conn.execute(
            """
            SELECT *
            FROM appointments
            WHERE active = 1
              AND user_id = ?
            ORDER BY start_at
            """,
            (
                user_id,
            )
        ).fetchall()

        general_reminders = conn.execute(
            """
            SELECT *
            FROM general_reminders
            WHERE active = 1
              AND user_id = ?
            ORDER BY scheduled_at
            """,
            (
                user_id,
            )
        ).fetchall()

    finally:

        conn.close()

    now = datetime.now()

    # --------------------------------------------------------
    # Date/time speech helper
    # --------------------------------------------------------

    def describe_datetime(value):

        try:
            dt = datetime.fromisoformat(
                str(value)
            )
        except Exception:
            return str(value)

        time_text = dt.strftime(
            "%I:%M %p"
        ).lstrip("0")

        if dt.date() == now.date():

            if dt < now:
                return (
                    f"today at {time_text}, "
                    "which is overdue"
                )

            return (
                f"today at {time_text}"
            )

        tomorrow = (
            now.date()
            +
            timedelta(days=1)
        )

        if dt.date() == tomorrow:

            return (
                f"tomorrow at {time_text}"
            )

        return dt.strftime(
            "%A, %B %d at %I:%M %p"
        ).replace(
            " 0",
            " "
        )

    parts = []

    # --------------------------------------------------------
    # General reminders
    # --------------------------------------------------------

    if general_reminders:

        count = len(
            general_reminders
        )

        if count == 1:

            reminder = (
                general_reminders[0]
            )

            parts.append(
                "You have one general reminder: "
                f"{reminder['subject']} "
                f"{describe_datetime(reminder['scheduled_at'])}."
            )

        else:

            details = []

            for reminder in (
                general_reminders[:3]
            ):

                details.append(
                    f"{reminder['subject']} "
                    f"{describe_datetime(reminder['scheduled_at'])}"
                )

            parts.append(
                f"You have {count} active general reminders. "
                +
                "; ".join(details)
                +
                "."
            )

    # --------------------------------------------------------
    # Recurring medications
    # --------------------------------------------------------

    if medications:

        count = len(
            medications
        )

        if count == 1:

            med = medications[0]

            parts.append(
                "You have one active medication reminder: "
                f"{med['name']} at "
                f"{reminder_time_to_speech(med['time_hhmm'])} "
                f"{reminder_days_to_speech(med['weekdays'])}."
            )

        else:

            parts.append(
                f"You have {count} active "
                "medication reminders."
            )

    # --------------------------------------------------------
    # One-time medications
    # --------------------------------------------------------

    active_one_time = []

    for med in one_time_meds:

        try:
            scheduled = datetime.fromisoformat(
                med["scheduled_at"]
            )
        except Exception:
            continue

        # Keep overdue active reminders visible too.
        active_one_time.append(
            (
                med,
                scheduled
            )
        )

    if active_one_time:

        med, scheduled = (
            active_one_time[0]
        )

        parts.append(
            f"You have a one-time medication reminder "
            f"for {med['name']} "
            f"{describe_datetime(med['scheduled_at'])}."
        )

        if len(active_one_time) > 1:

            parts.append(
                f"You have {len(active_one_time)} "
                "one-time medication reminders in total."
            )

    # --------------------------------------------------------
    # Appointments
    # --------------------------------------------------------

    future_appointments = []

    for appointment in appointments:

        try:
            start_at = datetime.fromisoformat(
                appointment[
                    "start_at"
                ]
            )
        except Exception:
            continue

        if start_at >= now:

            future_appointments.append(
                (
                    appointment,
                    start_at
                )
            )

    if future_appointments:

        appointment, start_at = (
            future_appointments[0]
        )

        parts.append(
            "Your next appointment is "
            f"{appointment['title']} "
            f"{describe_datetime(appointment['start_at'])}."
        )

        if appointment["location"]:

            parts.append(
                f"The location is "
                f"{appointment['location']}."
            )

    # --------------------------------------------------------
    # Nothing found for this user
    # --------------------------------------------------------

    if not parts:

        return (
            f"{user_name}, you do not have "
            "any active reminders right now."
        )

    return " ".join(parts)



def is_reminder_query(
    text
):

    clean = (
        text.lower()
        .replace("?", "")
        .replace(".", "")
        .strip()
    )

    # Additional natural reminder and appointment questions.
    if re.search(
        r"\b(?:when|fine)\s+is\s+my\s+"
        r"(?:next\s+)?(?:doctor\s+)?appointment\b",
        clean
    ):
        return True

    if (
        re.search(r"\b(?:reminder|remainder)s?\b", clean)
        and re.search(
            r"\b(?:what|which|any|have|list|show|when)\b",
            clean
        )
        and not re.search(
            r"\b(?:create|add|set|cancel|delete|remove|remind)\b",
            clean
        )
    ):
        return True

    # Recognize next appointment even if Whisper
    # mishears "when" as "why", "fine", or another word.
    if (
        re.search(
            r"\bmy\s+next\s+(?:doctor\s+)?appointment\b",
            clean
        )
        and not re.search(
            r"\b(?:add|create|set|cancel|delete|remove)\b",
            clean
        )
    ):
        return True

    # Robust next appointment lookup despite Whisper first-word errors.
    if (
        re.search(r"\bmy\s+next\s+(?:doctor\s+)?appointment\b", clean)
        and not re.search(r"\b(?:create|add|set|cancel|delete|remove)\b", clean)
    ):
        return True

    query_phrases = [
        "do i have any reminder",
        "do i have any reminders",
        "do i have any appointment",
        "do i have any appointments",
        "what reminders do i have",
        "what reminder do i have",
        "what appointments do i have",
        "what appointment do i have",
        "what medicine reminder do i have",
        "what medication reminder do i have",
        "my reminders",
        "my appointments",
        "my medication reminders",
        "my medicine reminders",
        "i have any appointment",
        "i have any appointments",
        "i have any reminder",
        "i have any reminders",
        "appointment or medical reminder",
        "appointment or medication reminder"
    ]

    if any(
        phrase in clean
        for phrase
        in query_phrases
    ):
        return True

    # More natural STT variations.
    has_question_word = any(
        word in clean.split()
        for word in (
            "what",
            "any",
            "have"
        )
    )

    has_reminder_subject = any(
        word in clean
        for word in (
            "appointment",
            "reminder",
            "medication reminder",
            "medicine reminder"
        )
    )

    # Do not intercept commands such as
    # "remind me to take..."
    add_command = (
        "remind me" in clean
        or
        "add reminder" in clean
        or
        "create reminder" in clean
    )

    return (
        has_question_word
        and
        has_reminder_subject
        and
        not add_command
    )


def answer_reminder_query(text):
    """
    Return reminders for the currently face-verified user.

    Privacy is handled in get_reminder_summary():
    face identity -> user_id -> only that user's rows.

    Do not perform a second owner/role/freshness check here,
    because duplicate authentication can reject a valid user
    while the vision system has already verified them.
    """

    if not is_reminder_query(text):
        return None

    return get_reminder_summary()



def read_reminder_worker(process):
    """
    Read privacy-safe reminder events from the
    local SQLite reminder service.
    """

    try:

        for line in iter(
            process.stdout.readline,
            ""
        ):

            event = line.strip()

            if event:
                reminder_events.put(
                    event
                )

    except Exception as e:

        reminder_events.put(
            f"REMINDER_ERROR|bridge|{e}"
        )

    finally:

        reminder_events.put(
            "REMINDER_WORKER_EXITED"
        )


def start_reminder_worker():

    global reminder_process
    global reminder_thread

    if (
        reminder_process is not None
        and
        reminder_process.poll() is None
    ):
        return

    print(
        "[Reminder] Starting local reminder service..."
    )

    try:

        reminder_process = subprocess.Popen(
            [
                REMINDER_PYTHON,
                REMINDER_WORKER,
                "watch",
                "--interval",
                "5"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        reminder_thread = threading.Thread(
            target=read_reminder_worker,
            args=(
                reminder_process,
            ),
            daemon=True
        )

        reminder_thread.start()

    except Exception as e:

        reminder_process = None

        print(
            f"[Reminder] Could not start: {e}"
        )


def stop_reminder_worker():

    global reminder_process

    if reminder_process is None:
        return

    if reminder_process.poll() is None:

        reminder_process.terminate()

        try:

            reminder_process.wait(
                timeout=3
            )

        except subprocess.TimeoutExpired:

            reminder_process.kill()

    reminder_process = None


atexit.register(
    stop_reminder_worker
)


# ============================================================
# REMINDER PRIVACY AUTHENTICATION
# ============================================================

def reminder_verified_owner():
    """
    Medication and appointment details are private.

    Require a recent verified owner identity.
    """

    try:

        identity = (
            get_current_face_identity()
        )

    except Exception:

        return False

    if not identity:
        return False

    if (
        identity.get("role")
        !=
        "owner"
    ):
        return False

    # Extra freshness requirement for health/schedule data.
    age = float(
        identity.get(
            "age",
            999.0
        )
    )

    return age <= 5.0


def reminder_verified_user():
    """
    Any currently face-verified registered user can access
    only reminders belonging to their own user_id.

    get_current_face_identity() already applies the normal
    face identity timeout, so no second freshness gate is used.
    """

    try:
        identity = get_current_face_identity()
    except Exception:
        return False

    if not identity:
        return False

    user_id = str(
        identity.get(
            "user_id",
            ""
        )
    ).strip()

    return bool(user_id)



# ============================================================
# REMINDER SPEECH
# ============================================================

def reminder_natural_datetime(
    iso_text
):

    try:

        value = datetime.fromisoformat(
            iso_text
        )

        now = datetime.now()

        time_text = value.strftime(
            "%I:%M %p"
        ).lstrip("0")

        if value.date() == now.date():

            return (
                f"today at {time_text}"
            )

        return value.strftime(
            "%A, %B %d at %I:%M %p"
        ).replace(
            " 0",
            " "
        )

    except Exception:

        return iso_text


def speak_private_reminder(
    reminder
):

    kind = reminder[
        "kind"
    ]

    if kind == "MEDICATION":

        name = reminder[
            "name"
        ]

        instruction = reminder[
            "instruction"
        ]

        message = (
            "According to your saved schedule, "
            f"it is time for {name}."
        )

        if instruction:

            message += (
                f" {instruction}."
            )

        print(
            "[Reminder] Delivering medication "
            "reminder to verified owner."
        )

        speak(
            message
        )

        return


    if kind == "APPOINTMENT":

        title = reminder[
            "title"
        ]

        start_at = (
            reminder_natural_datetime(
                reminder[
                    "start_at"
                ]
            )
        )

        location = reminder[
            "location"
        ]

        message = (
            f"You have {title} "
            f"{start_at}."
        )

        if location:

            message += (
                f" The location is {location}."
            )

        print(
            "[Reminder] Delivering appointment "
            "reminder to verified owner."
        )

        speak(
            message
        )


# ============================================================
# REMINDER EVENT HANDLER
# ============================================================

def handle_reminder_events():

    # --------------------------------------------------------
    # Receive new reminder events.
    # --------------------------------------------------------

    while not reminder_events.empty():

        try:

            event = (
                reminder_events
                .get_nowait()
            )

        except queue.Empty:
            break


        if event.startswith(
            "REMINDER_READY|"
        ):

            print(
                "[Reminder] Local reminder service ready."
            )

            continue


        if event == (
            "REMINDER_WORKER_EXITED"
        ):

            print(
                "[Reminder] Reminder service stopped."
            )

            continue


        if event.startswith(
            "REMINDER_ERROR|"
        ):

            print(
                f"[Reminder] {event}"
            )

            continue


        # ----------------------------------------------------
        # MEDICATION
        #
        # REMINDER|MEDICATION|id|time|name|instruction
        # ----------------------------------------------------

        if event.startswith(
            "REMINDER|MEDICATION|"
        ):

            parts = event.split(
                "|",
                5
            )

            if len(parts) != 6:
                continue

            reminder_id = parts[2]
            scheduled = parts[3]
            name = parts[4]
            instruction = parts[5]

            key = (
                f"MEDICATION:"
                f"{reminder_id}:"
                f"{scheduled}"
            )

            pending_private_reminders[
                key
            ] = {
                "kind": "MEDICATION",
                "id": reminder_id,
                "scheduled": scheduled,
                "name": name,
                "instruction": instruction
            }

            print(
                "[Reminder] Medication reminder due."
            )

            continue


        # ----------------------------------------------------
        # GENERAL / NORMAL REMINDER
        #
        # REMINDER|GENERAL|id|time|subject
        # ----------------------------------------------------

        if event.startswith(
            "REMINDER|GENERAL|"
        ):

            parts = event.split(
                "|",
                4
            )

            if len(parts) != 5:
                continue

            reminder_id = parts[2]
            scheduled = parts[3]
            subject = parts[4]

            key = (
                f"GENERAL:"
                f"{reminder_id}:"
                f"{scheduled}"
            )

            pending_private_reminders[
                key
            ] = {
                "kind": "GENERAL",
                "id": reminder_id,
                "scheduled": scheduled,
                "subject": subject
            }

            print(
                "[Reminder] General reminder due."
            )

            continue


        # ----------------------------------------------------
        # APPOINTMENT
        #
        # REMINDER|APPOINTMENT|id|start|title|location|before
        # ----------------------------------------------------

        if event.startswith(
            "REMINDER|APPOINTMENT|"
        ):

            parts = event.split(
                "|",
                6
            )

            if len(parts) != 7:
                continue

            reminder_id = parts[2]
            start_at = parts[3]
            title = parts[4]
            location = parts[5]
            before = parts[6]

            key = (
                f"APPOINTMENT:"
                f"{reminder_id}:"
                f"{start_at}"
            )

            pending_private_reminders[
                key
            ] = {
                "kind": "APPOINTMENT",
                "id": reminder_id,
                "start_at": start_at,
                "title": title,
                "location": location,
                "before": before
            }

            print(
                "[Reminder] Appointment reminder due."
            )

            continue


    # --------------------------------------------------------
    # Nothing waiting.
    # --------------------------------------------------------

    if not pending_private_reminders:
        return


    # --------------------------------------------------------
    # VERIFIED OWNER:
    # reveal private details.
    # --------------------------------------------------------

    if reminder_verified_owner():

        keys = list(
            pending_private_reminders.keys()
        )

        for key in keys:

            reminder = (
                pending_private_reminders[
                    key
                ]
            )

            if (
                reminder.get("kind")
                ==
                "GENERAL"
            ):

                subject = (
                    reminder.get(
                        "subject",
                        ""
                    )
                )

                print(
                    "[Reminder] Delivering general "
                    "reminder to verified owner."
                )

                speak(
                    f"Reminder: {subject}."
                )

            else:

                speak_private_reminder(
                    reminder
                )

            pending_private_reminders.pop(
                key,
                None
            )

            reminder_generic_announced.discard(
                key
            )

        return


    # --------------------------------------------------------
    # OWNER NOT VERIFIED:
    # never reveal medicine/appointment details.
    #
    # Speak one generic notification even if several
    # private reminders are currently pending.
    # --------------------------------------------------------

    unannounced = [
        key
        for key
        in pending_private_reminders
        if (
            key
            not in
            reminder_generic_announced
        )
    ]

    if unannounced:

        print(
            "[Reminder] Private reminder waiting "
            "for owner verification."
        )

        speak(
            "You have a personal reminder. "
            "Please look at me to hear the details."
        )

        reminder_generic_announced.update(
            pending_private_reminders.keys()
        )



# ============================================================
# BACKGROUND FACE RECOGNITION
# ============================================================

def update_face_state_from_event(event):
    """
    Update vision state immediately when the background worker
    produces an event.

    This is intentionally separate from handle_face_events().
    Voice questions must not wait for the main loop to drain
    the event queue before seeing the latest camera identity.
    """

    global current_face_state
    global current_face_name
    global current_face_role
    global current_face_user_id
    global current_face_last_seen

    with face_state_lock:

        if event.startswith("KNOWN|"):

            parts = event.split("|", 3)

            if len(parts) != 4:
                return

            current_face_state = "KNOWN"
            current_face_user_id = parts[1]
            current_face_name = parts[2]
            current_face_role = parts[3]
            current_face_last_seen = time.time()

        elif event == "UNKNOWN":

            # Privacy rule:
            # an unknown person must never inherit the previous
            # recognized person's identity.
            current_face_state = "UNKNOWN"
            current_face_name = None
            current_face_role = None
            current_face_user_id = None
            current_face_last_seen = 0.0

        elif event == "CLEAR":

            # Presence becomes CLEAR immediately.
            # Keep the recent identity cache briefly so a tiny
            # detection gap does not destroy conversation context.
            current_face_state = "CLEAR"

        elif (
            event == "WORKER_EXITED"
            or event.startswith("ERROR|")
        ):

            current_face_state = "ERROR"
            current_face_name = None
            current_face_role = None
            current_face_user_id = None
            current_face_last_seen = 0.0


def get_current_face_state():
    """Return the latest camera-presence state."""

    with face_state_lock:
        return current_face_state


def read_face_worker(process):
    """
    Receive events continuously from the isolated
    YuNet + SFace vision worker.
    """

    try:

        for line in iter(process.stdout.readline, ""):

            event = line.strip()

            if not event:
                continue

            # IMPORTANT:
            # Update camera/identity state immediately.
            update_face_state_from_event(event)

            # Queue the same event for safe console logging,
            # guest greetings, and other between-turn actions.
            face_events.put(event)

    except Exception as e:

        event = f"ERROR|bridge|{e}"

        update_face_state_from_event(event)
        face_events.put(event)

    finally:

        update_face_state_from_event(
            "WORKER_EXITED"
        )

        face_events.put(
            "WORKER_EXITED"
        )



def start_face_worker():
    """Start face recognition using the isolated face environment."""

    global face_process, face_thread

    print("Starting unified face + fall vision...")

    try:
        face_process = subprocess.Popen(
            [
                CONTINUOUS_VISION_PYTHON,
                CONTINUOUS_VISION_WORKER
            ],
            stdout=subprocess.PIPE,

            # Keep TensorRT/CUDA diagnostics visible.
            # stdout remains reserved for structured
            # KNOWN / UNKNOWN / FALL_* events.
            stderr=None,

            text=True,
            bufsize=1
        )

        face_thread = threading.Thread(
            target=read_face_worker,
            args=(face_process,),
            daemon=True
        )

        face_thread.start()

    except Exception as e:
        print(f"[Vision] Could not start face worker: {e}")


def stop_face_worker():
    """Stop the background face recognition process safely."""

    global face_process

    if face_process is None:
        return

    if face_process.poll() is None:
        face_process.terminate()

        try:
            face_process.wait(timeout=3)

        except subprocess.TimeoutExpired:
            face_process.kill()

    face_process = None



def run_face_enrollment(name, dry_run=False):
    """
    Temporarily stop unified recognition, capture local
    YuNet + SFace embeddings for one consenting person,
    then restart unified recognition.
    """

    print(f"[Vision] Starting local enrollment for {name}...")

    # Recognition worker owns the camera, so release it first.
    stop_face_worker()
    time.sleep(1.0)

    # Remove old queued recognition events.
    while not face_events.empty():
        try:
            face_events.get_nowait()
        except queue.Empty:
            break

    process = None
    enrollment_success = False

    try:
        enrollment_command = [
            FACE_PYTHON,
            FACE_ENROLL_WORKER,
            name
        ]

        if dry_run:
            enrollment_command.append(
                "--dry-run"
            )

        process = subprocess.Popen(
            enrollment_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1
        )

        for raw_line in iter(process.stdout.readline, ""):

            line = raw_line.strip()

            if not line:
                continue

            print(f"[Enrollment] {line}")

            if line.startswith("STARTED|"):

                if dry_run:

                    speak(
                        f"Okay {name}. "
                        "I will now test local face enrollment. "
                        "No permanent biometric profile will be saved. "
                        "Please follow my instructions."
                    )

                else:

                    speak(
                        f"Okay {name}. "
                        "I will now learn your face locally. "
                        "Please follow my instructions."
                    )

            elif line.startswith("INSTRUCTION|"):
                instruction = line.split("|", 1)[1]
                speak(instruction)

            elif line.startswith("CAPTURED|"):
                parts = line.split("|")

                if len(parts) >= 3:
                    count = parts[1]

                    # SFace V3 stores only seven local
                    # embeddings and no raw face images.
                    if count in ("2", "4", "6", "7"):
                        print(
                            f"[Vision] Enrollment progress: "
                            f"{count}/7"
                        )

            elif line == "RETRAINING":
                print(
                    "[Vision] Retraining local "
                    "face recognition model..."
                )

            elif line.startswith("TEST_DONE|"):

                parts = line.split("|", 4)

                sample_count = (
                    parts[4]
                    if len(parts) >= 5
                    else "7"
                )

                print(
                    "[Vision] Biometric dry-run complete: "
                    f"{sample_count} SFace embeddings generated. "
                    "No profile saved."
                )

                speak(
                    "Biometric enrollment test passed. "
                    f"{sample_count} face embeddings were generated "
                    "locally. No permanent profile was saved."
                )

                enrollment_success = True

            elif line.startswith("DONE|"):
                parts = line.split("|", 3)

                if len(parts) == 4:
                    user_id = parts[1]
                    saved_name = parts[2]
                    role = parts[3]

                    print(
                        f"[Vision] Enrollment complete: "
                        f"{saved_name} "
                        f"(ID={user_id}, role={role})"
                    )

                    speak(
                        f"Thank you {saved_name}. "
                        "I will remember you on this device."
                    )

                    enrollment_success = True

            elif line.startswith("ALREADY_EXISTS|"):
                parts = line.split("|", 3)

                saved_name = (
                    parts[2]
                    if len(parts) >= 3
                    else name
                )

                print(
                    f"[Vision] {saved_name} "
                    "is already registered."
                )

                speak(
                    f"{saved_name} is already "
                    "registered on this device."
                )

                enrollment_success = True

            elif line.startswith("CANCELLED|"):
                print("[Vision] Enrollment incomplete.")

                speak(
                    "Face enrollment was not completed. "
                    "I did not save the new profile."
                )

            elif line.startswith("ERROR|"):
                print(f"[Vision] Enrollment error: {line}")

                speak(
                    "I could not complete face enrollment. "
                    "I did not save the new profile."
                )

        process.wait()

    except Exception as e:
        print(f"[Vision] Enrollment exception: {e}")

        speak(
            "I could not complete face enrollment."
        )

    finally:
        if process is not None and process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()

        # Restart normal continuous recognition.
        time.sleep(1.0)
        start_face_worker()

    return enrollment_success


def handle_face_events():
    global unknown_session_active
    global current_face_name
    global current_face_role
    global current_face_user_id
    global current_face_last_seen
    global last_guest_greeting
    global fall_alert_active
    global fall_alert_acknowledged

    """
    Process face events only between normal assistant turns.
    Stage 1 does not perform enrollment yet.
    """

    while not face_events.empty():

        event = face_events.get()

        if event == "READY":
            print("[Vision] Unified face + fall vision ready.")

        elif event.startswith("KNOWN|"):

            parts = event.split("|", 3)

            if len(parts) != 4:
                continue

            user_id = parts[1]
            name = parts[2]
            role = parts[3]

            print(
                f"[Vision] Recognized {name} "
                f"(ID={user_id}, role={role})"
            )

            # Face recognition is the source of conversational identity.
            current_face_name = name
            current_face_role = role
            current_face_user_id = user_id
            current_face_last_seen = time.time()

            # Owner is recognized silently.
            # Known guests have a greeting cooldown.
            if role != "owner":

                now = time.time()
                last_time = last_guest_greeting.get(
                    user_id,
                    0
                )

                if (
                    now - last_time
                    >= GUEST_GREETING_COOLDOWN
                ):
                    speak(f"Hello {name}.")

                    last_guest_greeting[user_id] = now

                else:
                    remaining = int(
                        GUEST_GREETING_COOLDOWN
                        - (now - last_time)
                    )

                    print(
                        f"[Vision] Greeting for {name} "
                        f"suppressed "
                        f"({remaining}s cooldown remaining)."
                    )

        elif event == "UNKNOWN":

            # Privacy/safety:
            # an unknown person must never inherit the identity
            # of the previously recognized person.
            current_face_name = None
            current_face_role = None
            current_face_user_id = None
            current_face_last_seen = 0.0

            # Unknown faces are tracked silently.
            # Never interrupt an active voice conversation to ask
            # for enrollment consent.
            if not unknown_session_active:
                unknown_session_active = True
                print("[Vision] Unknown person detected silently.")
            else:
                print(
                    "[Vision] Repeated UNKNOWN ignored "
                    "(unknown session already active)."
                )

        elif event == "CLEAR":
            print("[Vision] Camera area clear.")

            # Do not clear identity immediately.
            # Brief camera detection gaps are common.
            # get_current_face_identity() will expire the identity
            # using FACE_IDENTITY_TIMEOUT.

            if unknown_session_active:
                unknown_session_active = False
                print(
                    "[Vision] Unknown session reset. "
                    "Ready for a new person."
                )

        elif event.startswith("CAMERA|"):

            parts = event.split("|", 2)

            if len(parts) >= 3:
                print(
                    "[Vision] Camera ready: "
                    f"{parts[1]}, {parts[2]}"
                )
            else:
                print(
                    f"[Vision] {event}"
                )


        elif event == "FALL_READY":

            print(
                "[Vision] Fall detector ready."
            )


        elif event.startswith("FALL_POSSIBLE|"):

            # Candidate only.
            # Do not speak yet because this stage can recover
            # naturally and should not create unnecessary alarms.
            print(
                f"[Fall] Possible fall detected: {event}"
            )


        elif event.startswith("FALL_CONFIRMED|"):

            print(
                f"[Fall] CONFIRMED: {event}"
            )

            if not fall_alert_active:

                fall_alert_active = True
                fall_alert_acknowledged = False

                speak(
                    "I detected a possible fall. "
                    "Are you okay?"
                )


        elif event.startswith("FALL_CANCELLED|"):

            print(
                f"[Fall] Candidate cancelled: {event}"
            )

            # A cancelled candidate never became an
            # active confirmed emergency.
            if not fall_alert_active:
                fall_alert_active = False


        elif event == "FALL_RECOVERED":

            print(
                "[Fall] Person recovered to an upright position."
            )

            fall_alert_active = False
            fall_alert_acknowledged = False


        elif event == "WORKER_EXITED":
            print("[Vision] Face worker stopped.")

        elif event.startswith("ERROR|"):
            print(f"[Vision] {event}")



def handle_fall_voice_response(text):
    """
    Handle answers to a confirmed fall alert without requiring
    the normal wake phrase.

    Safety interaction has priority over sleep/wake state.
    """

    global fall_alert_acknowledged

    if not fall_alert_active:
        return False

    if fall_alert_acknowledged:
        return False

    clean = (
        text.lower()
        .strip()
    )

    clean = re.sub(
        r"[^a-z0-9\s']",
        "",
        clean
    )

    clean = re.sub(
        r"\s+",
        " ",
        clean
    ).strip()


    okay_phrases = {
        "yes",
        "yes im okay",
        "yes i'm okay",
        "yes i am okay",
        "yes i am fine",
        "yes im fine",
        "yes i'm fine",
        "im okay",
        "i'm okay",
        "i am okay",
        "i am fine",
        "im fine",
        "i'm fine",
        "okay",
        "fine"
    }


    help_phrases = {
        "no",
        "no im not okay",
        "no i'm not okay",
        "im not okay",
        "i'm not okay",
        "i am not okay",
        "help",
        "help me",
        "i need help",
        "call for help"
    }


    if clean in okay_phrases:

        fall_alert_acknowledged = True

        print(
            "[Fall] User confirmed they are okay."
        )

        speak(
            "Okay. I'm glad you're okay. "
            "Please move carefully."
        )

        return True


    if clean in help_phrases:

        fall_alert_acknowledged = True

        print(
            "[Fall] User requested help."
        )

        speak(
            "I understand. "
            "Please call emergency services "
            "or ask someone nearby for help."
        )

        return True


    return False


# ============================================================
# MAIN ASSISTANT
# ============================================================


def get_current_face_identity():
    """
    Return the currently visible recognized person.

    The vision worker already performs temporal smoothing.
    Once the live camera state becomes CLEAR or UNKNOWN,
    an old identity must not be reused.
    """

    with face_state_lock:

        state = current_face_state
        name = current_face_name
        role = current_face_role
        user_id = current_face_user_id
        last_seen = current_face_last_seen

    if state != "KNOWN":
        return None

    if not name:
        return None

    age = time.time() - last_seen

    # Worker sends a KNOWN heartbeat every few seconds.
    # This is only a stale-worker safety check.
    if age > 5.0:
        return None

    return {
        "user_id": user_id,
        "name": name,
        "role": role,
        "age": age
    }



def answer_face_identity_question(text):
    """
    Answer camera-presence and identity questions locally.

    Vision facts never go to the LLM.
    """

    lower = text.lower().strip()

    clean = lower.translate(
        str.maketrans("", "", "?!.,")
    ).strip()

    presence_phrases = {
        "do you see me",
        "can you see me",
        "can you see my face",
        "do you see my face",
        "am i visible",
        "am i in front of you",
        "am i in front of the camera",
        "can the camera see me",
        "do you see someone",
        "can you see someone"
    }

    identity_phrases = {
        "who am i",
        "who i am",
        "what is my name",
        "what's my name",
        "whats my name",
        "tell me my name",
        "do you know me",
        "do you know who i am",
        "can you recognize me",
        "can you recognise me",
        "do you recognize me",
        "do you recognise me",
        "remember my name",
        "do you remember my name",
        "who is standing here"
    }

    is_presence_question = (
        clean in presence_phrases
    )

    is_identity_question = any(
        phrase in clean
        for phrase in identity_phrases
    )

    if (
        not is_presence_question
        and not is_identity_question
    ):
        return None

    state = get_current_face_state()
    identity = get_current_face_identity()

    # ---------------------------------------------------------
    # LIVE CAMERA PRESENCE
    # ---------------------------------------------------------

    if is_presence_question:

        if state == "KNOWN" and identity is not None:

            return (
                "Yes. I can see you and I recognize "
                f"you as {identity['name']}."
            )

        if state == "UNKNOWN":

            return (
                "I can see someone, but I don't "
                "recognize them."
            )

        if state == "CLEAR":

            return (
                "I can't currently see anyone "
                "in front of the camera."
            )

        return (
            "My vision system is not currently available."
        )

    # ---------------------------------------------------------
    # IDENTITY
    # ---------------------------------------------------------

    if state == "UNKNOWN":

        return (
            "I can see you, but I don't recognize you."
        )

    if identity is None:

        return (
            "I don't currently recognize a known person "
            "in front of the camera."
        )

    name = identity["name"]

    if (
        "what is my name" in clean
        or "what's my name" in clean
        or "whats my name" in clean
        or "tell me my name" in clean
        or "remember my name" in clean
    ):
        return f"Your name is {name}."

    if (
        "do you know me" in clean
        or "recognize me" in clean
        or "recognise me" in clean
        or "do you know who i am" in clean
    ):
        return (
            f"Yes. I recognize you as {name}."
        )

    return f"You're {name}."




def reset_user_registration():
    global USER_REGISTRATION_STATE
    USER_REGISTRATION_STATE = None


def registration_clean_text(text):

    clean = str(text).lower().strip()

    clean = clean.translate(
        str.maketrans(
            "",
            "",
            "?!.,;:"
        )
    )

    clean = re.sub(
        r"\s+",
        " ",
        clean
    ).strip()

    return clean


def registration_extract_name(text):
    """
    Strict registration-name parser.

    Privacy/safety rule:
    A name is accepted only when the user explicitly says
    "My name is <name>".

    Random room speech and bare names are not accepted.
    """

    raw = str(text).strip().strip(
        " .,!?:;"
    )

    match = re.match(
        r"^(?:my name is|i am)\s+(.+)$",
        raw,
        flags=re.IGNORECASE
    )

    if not match:
        return None

    candidate = (
        match.group(1)
        .strip()
        .strip(" .,!?:;")
    )

    candidate = re.sub(
        r"\s+",
        " ",
        candidate
    ).strip()

    # Keep names short and realistic.
    words = candidate.split()

    if (
        len(candidate) < 2
        or len(candidate) > 40
        or len(words) > 4
    ):
        return None

    # Names may contain Unicode letters,
    # spaces, apostrophes and hyphens.
    if not all(
        ch.isalpha()
        or ch in " '-"
        for ch in candidate
    ):
        return None

    invalid_names = {
        "yes",
        "no",
        "okay",
        "ok",
        "cancel",
        "stop",
        "hello",
        "hello fozle",
        "thank you",
        "i agree"
    }

    if candidate.lower() in invalid_names:
        return None

    return " ".join(
        part.capitalize()
        for part in candidate.split()
    )

def handle_user_registration(text):
    """
    Fast local privacy-first registration.

    Self registration:
        "Add me as a user"

    Owner initiated registration:
        "Add new user"

    Registration never uses Ollama.
    """

    global USER_REGISTRATION_STATE
    global unknown_session_active

    now = time.time()
    clean = registration_clean_text(text)

    # --------------------------------------------------------
    # EXPIRE
    # --------------------------------------------------------

    if USER_REGISTRATION_STATE:

        started = USER_REGISTRATION_STATE.get(
            "started",
            now
        )

        if (
            now - started
            >
            USER_REGISTRATION_TIMEOUT
        ):
            reset_user_registration()

    # --------------------------------------------------------
    # CANCEL
    # --------------------------------------------------------

    if (
        USER_REGISTRATION_STATE
        and
        clean in {
            "cancel",
            "cancel registration",
            "stop registration",
            "never mind",
            "nevermind",
            "do not register me"
        }
    ):

        reset_user_registration()

        return (
            True,
            "Okay. Registration cancelled."
        )

    # --------------------------------------------------------
    # TEST REGISTRATION MODE
    # Owner can test the complete voice registration dialog
    # using their own face. No biometric profile is saved.
    # --------------------------------------------------------

    test_registration_phrases = {
        "test add me as a user",
        "test add user",
        "test user registration",
        "test registration",
        "test registration using me",
        "use me for testing",
        "for testing use me",
        "for our testing use me",
        "for our testing using me",
        "use my face for testing",
        "add me as a user for testing"
    }

    test_registration_hint = (
        "user" in clean
        and
        (
            "test" in clean
            or "testing" in clean
            or "trust me" in clean
        )
    )

    if (
        clean in test_registration_phrases
        or test_registration_hint
    ):

        identity = get_current_face_identity()

        if (
            identity is None
            or identity.get("role") != "owner"
        ):

            return (
                True,
                "Test registration is available only "
                "to the recognized owner."
            )

        USER_REGISTRATION_STATE = {
            "stage": "name",
            "started": now,
            "started_by_owner": True,
            "test_mode": True
        }

        return (
            True,
            "Test registration started. "
            "No permanent face profile will be saved. "
            "Please say, my name is, or I am, "
            "followed by your test name."
        )

    # --------------------------------------------------------
    # START
    # --------------------------------------------------------

    if not USER_REGISTRATION_STATE:

        self_phrases = {
            "add me as a user",
            "add me as user",
            "add me user",
            "add me as the user",

            "register me as a user",
            "register me as user",
            "register me",

            "enroll me",
            "enrol me",

            "add me to fozle",
            "create my user profile",
            "remember my face",

            # Observed STT variants.
            "and me as a user",
            "and me as user",
            "ad me as a user",
            "ad me as user",
            "correct me as a user",
            "they had me as a user",
            "they add me as a user"
        }

        owner_add_phrases = {
            "add new user",
            "add a new user",
            "add another user",
            "add user",
            "register new user",
            "register another user",
            "enroll new user",
            "enrol new user"
        }

        # Registration-looking speech must never fall to Ollama.
        registration_hint = (
            "user" in clean
            and
            any(
                token in clean
                for token in (
                    "add",
                    "ad ",
                    "register",
                    "enroll",
                    "enrol",
                    "correct",
                    "create",
                    "remember"
                )
            )
        )

        # ----------------------------------------------------
        # OWNER ADDS ANOTHER USER
        # ----------------------------------------------------

        if clean in owner_add_phrases:

            identity = get_current_face_identity()

            if (
                identity is None
                or
                identity.get("role") != "owner"
            ):

                return (
                    True,
                    "Only the recognized owner can add another user. "
                    "If you want to register yourself, "
                    "say add me as a user."
                )

            USER_REGISTRATION_STATE = {
                "stage": "wait_new_face",
                "started": now,
                "started_by_owner": True
            }

            return (
                True,
                "Okay. I am ready to add a new user. "
                "Please let the new person stand in front "
                "of the camera."
            )

        # ----------------------------------------------------
        # SELF REGISTRATION
        # ----------------------------------------------------

        self_registration_hint = (
            "user" in clean
            and
            any(
                phrase in clean
                for phrase in (
                    "add me",
                    "register me",
                    "enroll me",
                    "enrol me"
                )
            )
            and
            not any(
                phrase in clean
                for phrase in (
                    "do not add me",
                    "don't add me",
                    "dont add me"
                )
            )
        )

        if (
            clean not in self_phrases
            and
            not self_registration_hint
        ):

            if registration_hint:

                return (
                    True,
                    "To register yourself, say add me as a user. "
                    "To add another person, say add new user."
                )

            return (
                False,
                None
            )

        identity = get_current_face_identity()
        state = get_current_face_state()

        # The recognized owner may safely test the complete
        # registration dialogue using their own face.
        # No biometric profile will be saved.
        if (
            identity is not None
            and
            identity.get("role") == "owner"
        ):

            USER_REGISTRATION_STATE = {
                "stage": "name",
                "started": now,
                "started_by_owner": True,
                "test_mode": True
            }

            return (
                True,
                "Test registration started. "
                "No permanent face profile will be saved. "
                "Please say, my name is, or I am, "
                "followed by your test name."
            )

        if identity is not None:

            return (
                True,
                f"I already recognize you as "
                f"{identity['name']}."
            )

        if state == "CLEAR":

            return (
                True,
                "Please stand in front of the camera "
                "and say add me as a user again."
            )

        if state != "UNKNOWN":

            return (
                True,
                "I need to see one unrecognized person "
                "before registration can start."
            )

        USER_REGISTRATION_STATE = {
            "stage": "name",
            "started": now,
            "started_by_owner": False
        }

        return (
            True,
            "Sure. Please say, my name is, "
            "followed by your name."
        )

    # --------------------------------------------------------
    # CURRENT STAGE
    # --------------------------------------------------------

    stage = USER_REGISTRATION_STATE.get(
        "stage"
    )

    # --------------------------------------------------------
    # OWNER WAITING FOR NEW UNKNOWN FACE
    # --------------------------------------------------------

    if stage == "wait_new_face":

        state = get_current_face_state()

        if state == "CLEAR":

            return (
                True,
                "I am waiting for the new user. "
                "Please stand in front of the camera."
            )

        if state == "KNOWN":

            return (
                True,
                "I still see a registered user. "
                "Please let the new unregistered person "
                "stand in front of the camera."
            )

        if state != "UNKNOWN":

            return (
                True,
                "I cannot verify the new user yet."
            )

        # New unknown face is now present.
        name = registration_extract_name(text)

        if name:

            USER_REGISTRATION_STATE[
                "name"
            ] = name

            USER_REGISTRATION_STATE[
                "stage"
            ] = "name_confirm"

            return (
                True,
                f"I heard {name}. "
                "Is that your name? Please say yes or no."
            )

        USER_REGISTRATION_STATE[
            "stage"
        ] = "name"

        return (
            True,
            "I can see the new user. "
            "Please say, my name is, followed by your name."
        )

    # --------------------------------------------------------
    # LIVE FACE REQUIRED
    # --------------------------------------------------------

    test_mode = bool(
        USER_REGISTRATION_STATE.get(
            "test_mode",
            False
        )
    )

    if stage != "enrolling":

        state = get_current_face_state()

        if test_mode:

            # Test mode may use the already registered owner.
            # We only require a visible face after owner
            # authorization. Nothing biometric will be saved.
            if state == "CLEAR":

                return (
                    True,
                    "Please stay in front of the camera "
                    "to continue the test registration."
                )

        else:

            # Real registration requires an UNKNOWN face.
            if state != "UNKNOWN":

                return (
                    True,
                    "Please stay in front of the camera "
                    "to continue registration."
                )

    # --------------------------------------------------------
    # NAME
    # --------------------------------------------------------

    if stage == "name":

        name = registration_extract_name(
            text
        )

        if not name:

            return (
                True,
                "I did not accept that as a name. "
                "Please say, my name is, or I am, "
                "followed by your name."
            )

        USER_REGISTRATION_STATE[
            "name"
        ] = name

        USER_REGISTRATION_STATE[
            "stage"
        ] = "name_confirm"

        return (
            True,
            f"I heard {name}. "
            "Is that your name? Please say yes or no."
        )

    # --------------------------------------------------------
    # NAME CONFIRMATION + CORRECTION
    # --------------------------------------------------------

    if stage == "name_confirm":

        # If Fozle heard the name incorrectly, the user can
        # immediately say the corrected name instead of being
        # trapped in a yes/no loop.
        corrected_name = registration_extract_name(
            text
        )

        if corrected_name:

            USER_REGISTRATION_STATE[
                "name"
            ] = corrected_name

            return (
                True,
                f"I heard {corrected_name}. "
                "Is that your name? Please say yes or no."
            )

        yes_phrases = {
            "yes",
            "yes it is",
            "yes that's my name",
            "yes thats my name",
            "that is my name",
            "that's my name",
            "thats my name",
            "correct",
            "yes correct"
        }

        no_phrases = {
            "no",
            "no it is not",
            "no that's wrong",
            "no thats wrong",
            "that's wrong",
            "thats wrong",
            "wrong",
            "incorrect"
        }

        if clean in no_phrases:

            USER_REGISTRATION_STATE.pop(
                "name",
                None
            )

            USER_REGISTRATION_STATE[
                "stage"
            ] = "name"

            return (
                True,
                "Okay. Please say your name again using, "
                "my name is, or I am."
            )

        if clean not in yes_phrases:

            name = USER_REGISTRATION_STATE.get(
                "name",
                "that name"
            )

            return (
                True,
                f"Please confirm whether your name is "
                f"{name}. Say yes or no. "
                "You can also say your corrected name."
            )

        name = USER_REGISTRATION_STATE[
            "name"
        ]

        USER_REGISTRATION_STATE[
            "stage"
        ] = "consent"

        return (
            True,
            f"Thanks {name}. "
            "To recognize you later, I will store "
            "a local biometric face embedding on this device. "
            "Raw face photos will not be saved. "
            "Do you consent?"
        )

    # --------------------------------------------------------
    # CONSENT
    # --------------------------------------------------------

    if stage == "consent":

        yes_phrases = {
            "yes",
            "yes i agree",
            "i agree",
            "i consent",
            "yes i consent",
            "yes that's okay",
            "yes thats okay"
        }

        no_phrases = {
            "no",
            "no i do not agree",
            "i do not agree",
            "i don't agree",
            "i do not consent",
            "do not save it",
            "cancel"
        }

        if clean in no_phrases:

            reset_user_registration()

            return (
                True,
                "Okay. I will not create a face profile."
            )

        if clean not in yes_phrases:

            return (
                True,
                "Please say yes to consent, "
                "or no to cancel registration."
            )

        # ----------------------------------------------------
        # BIOMETRIC TEST MODE
        # ----------------------------------------------------
        # Run the real YuNet + SFace enrollment pipeline,
        # including face capture and embedding generation,
        # but instruct the worker not to save any profile.

        if USER_REGISTRATION_STATE.get(
            "test_mode",
            False
        ):

            name = USER_REGISTRATION_STATE[
                "name"
            ]

            USER_REGISTRATION_STATE[
                "stage"
            ] = "enrolling"

            print(
                f"[Registration Test] Starting real biometric "
                f"dry-run for {name}."
            )

            success = run_face_enrollment(
                name,
                dry_run=True
            )

            reset_user_registration()

            if success:

                print(
                    f"[Registration Test] PASS for {name}. "
                    "No biometric profile saved."
                )

            else:

                print(
                    f"[Registration Test] FAILED for {name}."
                )

            # run_face_enrollment() already speaks the
            # success/failure result.
            return (
                True,
                None
            )

        identity = get_current_face_identity()
        camera_state = get_current_face_state()

        if identity is not None:

            reset_user_registration()

            return (
                True,
                f"I already recognize this person as "
                f"{identity['name']}."
            )

        if camera_state != "UNKNOWN":

            return (
                True,
                "Please look at the camera and "
                "say yes I consent again."
            )

        name = USER_REGISTRATION_STATE[
            "name"
        ]

        USER_REGISTRATION_STATE[
            "stage"
        ] = "enrolling"

        print(
            f"[Registration] Biometric consent received "
            f"from {name}."
        )

        success = run_face_enrollment(
            name
        )

        reset_user_registration()

        if success:

            unknown_session_active = False

            print(
                f"[Registration] Local SFace profile "
                f"created for {name}."
            )

        else:

            print(
                f"[Registration] Enrollment failed "
                f"for {name}."
            )

        return (
            True,
            None
        )

    if stage == "enrolling":

        return (
            True,
            "Registration is already in progress."
        )

    reset_user_registration()

    return (
        True,
        "Registration was reset. Please try again."
    )

def get_fast_local_response(text):
    """
    Handle simple social conversation locally.

    These responses do not require the LLM.
    Face identity is used for personalization when available.
    """

    lower = text.lower().strip()

    # Remove common punctuation for simple matching.
    clean = lower.translate(
        str.maketrans("", "", "?!.,")
    ).strip()

    # =================================================
    # FAST_LOCAL_TIME_DATE_V1
    # Deterministic current time/date/location handling.
    # Never use the LLM for facts that must come from
    # the local system or local sensors.
    # =================================================

    time_phrases = {
        "what time is it",
        "what is the time",
        "whats the time",
        "tell me the time",
        "tell me current time",
        "what is current time",
        "current time"
    }

    if clean in time_phrases:

        now = datetime.now()

        spoken_time = now.strftime(
            "%I:%M %p"
        ).lstrip("0")

        return (
            f"It is {spoken_time}."
        )


    date_phrases = {
        "what date is it",
        "what is the date",
        "whats the date",
        "what is todays date",
        "whats todays date",
        "tell me todays date",
        "todays date"
    }

    if clean in date_phrases:

        now = datetime.now()

        spoken_date = now.strftime(
            "%B %d, %Y"
        ).replace(
            " 0",
            " "
        )

        return (
            f"Today is {spoken_date}."
        )


    day_phrases = {
        "what day is it",
        "what day is today",
        "what day is it today"
    }

    if clean in day_phrases:

        now = datetime.now()

        return (
            f"Today is {now.strftime('%A')}."
        )


    # Do not let the LLM invent the assistant's
    # physical surroundings or location.
    location_phrases = {
        "where are you",
        "where are you now",
        "what is your location",
        "whats your location",
        "where am i"
    }

    if clean in location_phrases:

        return (
            "I do not know my physical location "
            "from my local sensors."
        )


    identity = get_current_face_identity()

    name = (
        identity["name"]
        if identity is not None
        else None
    )

    # -------------------------------------------------
    # Greetings + wellbeing
    # -------------------------------------------------

    greeting_phrases = {
        "hello",
        "hi",
        "hey",
        "hello there",
        "hi there"
    }

    how_are_you_phrases = {
        "how are you",
        "how are you doing",
        "how are you today",
        "hello how are you",
        "hi how are you",
        "hey how are you",
        "hello how are you doing",
        "hi how are you doing"
    }

    if clean in how_are_you_phrases:
        if name:
            return (
                f"I'm doing well, {name}. "
                "How can I help you?"
            )

        return (
            "I'm doing well, thank you. "
            "How can I help you?"
        )

    if clean in greeting_phrases:
        if name:
            return f"Hello {name}. How can I help you?"

        return "Hello. How can I help you?"

    # -------------------------------------------------
    # Time-of-day greetings
    # -------------------------------------------------

    if clean in {
        "good morning",
        "morning"
    }:
        if name:
            return f"Good morning, {name}."

        return "Good morning."

    if clean in {
        "good afternoon"
    }:
        if name:
            return f"Good afternoon, {name}."

        return "Good afternoon."

    if clean in {
        "good evening",
        "evening"
    }:
        if name:
            return f"Good evening, {name}."

        return "Good evening."

    # -------------------------------------------------
    # Thanks
    # -------------------------------------------------

    gratitude_detected = (
        clean in {
            "thank you",
            "thanks",
            "thank you very much",
            "thanks a lot"
        }
        or "thank you" in clean
        or "thanks" in clean
    )

    if gratitude_detected:
        if name:
            return f"You're welcome, {name}."

        return "You're welcome."

    # -------------------------------------------------
    # Assistant identity
    # -------------------------------------------------

    if clean in {
        "who are you",
        "what are you",
        "what is your name",
        "what's your name",
        "whats your name"
    }:
        return (
            "I'm Fozle Assistant, your local "
            "privacy-focused assistant."
        )

    # -------------------------------------------------
    # Simple capability question
    # -------------------------------------------------

    if clean in {
        "what can you do",
        "how can you help me",
        "what do you do"
    }:
        return (
            "I can talk with you, recognize known people, "
            "use your local memory securely, and help with "
            "everyday questions."
        )

    return None



# ============================================================
# WAKE / SLEEP SESSION CONTROL
# ============================================================

# ============================================================
# STRICT WAKE PHRASE
# ============================================================
# The user must say "Hello Fozle".
# The alternatives below are only Faster-Whisper spelling
# variations of the same spoken phrase.

WAKE_PHRASE_VARIANTS = {
    "hello fozle",
    "hello fosle",
    "hello fossil",
    "hello fazle",
    "hello fazley",
    "hello fuzzle",
    "hello fazzle",
    "hello falsely",
}


SLEEP_COMMANDS = {
    "stop",
    "stop listening",
    "go to sleep",
    "sleep",
}

EXIT_COMMANDS = {
    "exit assistant",
    "quit assistant",
    "shutdown assistant",
}


def extract_wake_command(text):
    """
    Strict wake control.

    Only the spoken phrase "Hello Fozle" wakes the assistant.
    Whisper spelling variations of Fozle are accepted internally.

    Returns:
        ""   -> valid wake phrase
        None -> anything else
    """

    cleaned = text.lower().strip()

    # Normalize punctuation that Whisper may insert between
    # "Hello" and "Fozle", for example:
    # "Hello, Fozle." -> "hello fozle"
    for mark in ",.!?:;":
        cleaned = cleaned.replace(mark, " ")

    # Collapse repeated spaces after punctuation removal.
    cleaned = " ".join(cleaned.split())

    if cleaned in WAKE_PHRASE_VARIANTS:
        return ""

    return None



def is_sleep_command(text):
    cleaned = text.lower().strip(" .,!?:;")

    sleep_phrases = {
        "stop",
        "stop now",
        "close",
        "close now",
        "don't talk",
        "don't talk now",
        "dont talk",
        "dont talk now",
        "do not talk",
        "do not talk now",
        "sleep",
        "sleep now",
        "go to sleep",
        "go to sleep now",
        "stop listening",
        "stop listening now",
        "that's all",
        "that is all",
        "be quiet",
        "be quiet now",
        "quiet",
        "not now",
    }

    return cleaned in sleep_phrases

def is_exit_command(text):
    cleaned = text.lower().strip(" .,!?:;")
    return cleaned in EXIT_COMMANDS

def main():

    print("\n==============================================")
    print("       Fozle Assistant - Offline Mode")
    print("==============================================")
    print(" STT    : Faster-Whisper base.en")
    print(" LLM    : Ollama Llama 3.2 1B")
    print(" Memory : Local text file")
    print(" TTS    : Piper")
    print(" Mic    : Sandberg USB Webcam Pro")
    print("==============================================")
    print(" Press Ctrl + C to exit")
    print("==============================================\n")

    # Professional startup pre-warm:
    # avoids a 15-25 second cold model load on the first question.
    # Jetson 8 GB memory policy:
    # Do not preload the LLM at startup.
    #
    # Safety-critical vision (face + fall) must reserve its
    # TensorRT/CUDA memory first. Ollama will load the local
    # model automatically when a general question actually
    # needs LLM reasoning.
    print("[LLM] Lazy loading enabled. Model will load on first general question.")

    personal_keywords = [
        "medicine",
        "pill",
        "doctor",
        "health",
        "routine",
        "schedule",
        "my info",
        "memory",
        "my data",
        "about me",
        "who am i",
        "my project",
        "my thesis",
        "thesis project",
        "my research",
        "my research question",
        "fozle project"
    ]

    # RAM-only general conversation history.
    # Stores at most 3 user/assistant pairs and is lost when Fozle exits.
    conversation_history = deque(maxlen=6)

    # RAM-only topic state.
    # Used so short follow-ups such as "Why is this important?"
    # can stay on the private thesis route without using Ollama.
    last_private_topic = None

    # Wake-word session state.
    # False = sleeping and waiting for "Hello Fozle".
    # True  = normal conversation mode.
    assistant_active = False

    # Start camera/face recognition only when enabled.
    if ENABLE_FACE:
        start_face_worker()
    else:
        print("[Vision] Face recognition disabled for Voice V2 testing.")


    # Start local medication / appointment reminders.
    start_reminder_worker()
    while True:

        try:

            # Handle camera events only at a safe point
            # between normal voice-assistant turns.
            handle_face_events()
            handle_reminder_events()

            print("\nListening... Speak naturally.")

            if not record_audio(
                MAIN_AUDIO_FILE,
                seconds=6
            ):
                print("Could not record microphone.")
                continue

            print("Transcribing locally...")

            turn_start = time.time()

            stt_start = time.time()
            user_text = transcribe_audio(
                MAIN_AUDIO_FILE
            )
            stt_seconds = time.time() - stt_start

            if not user_text:
                print(
                    "No speech detected, "
                    "listening again..."
                )
                continue

            print(f"\nYou said: {user_text}")

            # Process face events that arrived while the user
            # was speaking/transcribing. This gives identity
            # questions the freshest available camera result.
            handle_face_events()
            handle_reminder_events()

            lower_text = user_text.lower()

            # =================================================
            # FALL SAFETY RESPONSE
            # =================================================
            # A confirmed fall is safety-critical.
            # The user may answer "I'm okay" or "I need help"
            # without first saying the wake phrase.
            if handle_fall_voice_response(user_text):
                continue

            # =================================================
            # WAKE / SLEEP SESSION CONTROLLER
            # =================================================

            # Complete program shutdown is intentionally separate
            # from the normal "stop" sleep command.
            if is_exit_command(user_text):

                speak("Goodbye.")
                break

            # -------------------------------------------------
            # SLEEPING STATE
            # -------------------------------------------------
            if not assistant_active:

                wake_command = extract_wake_command(user_text)

                if wake_command is None:
                    print(
                        "[Sleeping] Wake word not detected."
                    )
                    continue

                assistant_active = True

                print("[Wake] Fozle Assistant is active.")

                # User said only the wake word.
                if not wake_command:

                    speak("Yes?")
                    continue

                # Example:
                # Only "Hello Fozle" wakes the assistant.
                # Wake and process the command in the same turn.
                user_text = wake_command
                lower_text = user_text.lower()

                print(
                    f"[Wake] Processing command: {user_text}"
                )

            # -------------------------------------------------
            # ACTIVE STATE
            # -------------------------------------------------
            else:

                if is_sleep_command(user_text):

                    speak("Okay.")
                    assistant_active = False

                    # A new wake session should start cleanly.
                    conversation_history.clear()

                    print(
                        "[Sleeping] Say 'Hello Fozle' to wake me."
                    )
                    continue

            # -------------------------------------------------
            # MULTI-USER SELF REGISTRATION
            # -------------------------------------------------

            (
                registration_handled,
                registration_reply
            ) = handle_user_registration(
                user_text
            )

            if registration_handled:

                print(
                    "Answering from local user "
                    "registration flow."
                )

                if registration_reply:

                    print(
                        f"\nAssistant: "
                        f"{registration_reply}"
                    )

                    speak(
                        registration_reply
                    )

                continue


            # -------------------------------------------------
            # REMINDER CREATE FAST PATH
            # Voice-created medication and appointment schedules
            # are parsed and stored locally without Ollama.
            # -------------------------------------------------

            reminder_command_text = re.sub(
                r"\bremainders?\b",
                lambda m: "reminders" if m.group(0).lower().endswith("s")
                else "reminder",
                user_text,
                flags=re.IGNORECASE
            )

            enhanced_reply = answer_enhanced_reminder(reminder_command_text)

            # Start the existing general reminder dialogue.
            if re.match(
                r"^\s*(?:please\s+)?(?:create|add|set|make)\s+"
                r"(?:a|one)\s+test\s+reminder\b",
                reminder_command_text,
                flags=re.IGNORECASE
            ):
                reminder_command_text = "create a general reminder"

            reminder_create_reply = (
                enhanced_reply
                if enhanced_reply is not None
                else answer_extended_reminder_command(
                    reminder_command_text
                )
            )

            if reminder_create_reply is None:

                reminder_create_reply = (
                    answer_reminder_create_command(
                        reminder_command_text
                    )
                )

            if reminder_create_reply is not None:

                print(
                    "Answering from local reminder creator."
                )

                tts_start = time.time()

                speak(
                    reminder_create_reply
                )

                tts_seconds = (
                    time.time()
                    -
                    tts_start
                )

                total_seconds = (
                    time.time()
                    -
                    turn_start
                )

                log_performance(
                    "reminder_create_local",
                    stt_seconds,
                    0.0,
                    tts_seconds,
                    total_seconds
                )

                continue


            # -------------------------------------------------
            # REMINDER QUERY FAST PATH
            # Medication / appointment information comes
            # directly from the local SQLite database.
            # Ollama is never used for this.
            # -------------------------------------------------

            reminder_reply = answer_reminder_query(
                reminder_command_text
            )

            if reminder_reply is not None:

                print(
                    "Answering from local reminder database."
                )

                tts_start = time.time()

                speak(
                    reminder_reply
                )

                tts_seconds = (
                    time.time()
                    -
                    tts_start
                )

                total_seconds = (
                    time.time()
                    -
                    turn_start
                )

                log_performance(
                    "reminder_local",
                    stt_seconds,
                    0.0,
                    tts_seconds,
                    total_seconds
                )

                continue


            # -------------------------------------------------
            # FACE IDENTITY FAST PATH
            # Name/identity questions are answered directly from
            # camera recognition. Ollama is not used here.
            # -------------------------------------------------

            identity_reply = answer_face_identity_question(
                user_text
            )

            if identity_reply is not None:

                print(
                    "Answering from local "
                    "face identity."
                )

                tts_start = time.time()
                speak(identity_reply)
                tts_seconds = time.time() - tts_start

                total_seconds = (
                    time.time() - turn_start
                )

                print(
                    f"\n[Performance] "
                    f"STT {stt_seconds:.2f}s | "
                    f"LLM 0.00s | "
                    f"TTS {tts_seconds:.2f}s | "
                    f"Total {total_seconds:.2f}s"
                )

                continue

            # -------------------------------------------------
            # LOCAL FAST CONVERSATION
            # Simple social phrases do not need Ollama.
            # -------------------------------------------------

            fast_reply = get_fast_local_response(
                user_text
            )

            if fast_reply is not None:

                print(
                    "Answering from local "
                    "fast conversation."
                )

                tts_start = time.time()
                speak(fast_reply)
                tts_seconds = time.time() - tts_start

                total_seconds = (
                    time.time() - turn_start
                )

                print(
                    f"\n[Performance] "
                    f"STT {stt_seconds:.2f}s | "
                    f"LLM 0.00s | "
                    f"TTS {tts_seconds:.2f}s | "
                    f"Total {total_seconds:.2f}s"
                )

                continue

            clean_lower_text = lower_text.translate(
                str.maketrans("", "", "?!.,")
            ).strip()

            thesis_followup_phrases = {
                "why is this important",
                "why this is important",
                "why is it important",
                "why is this project important",
                "why is the project important",
                "why does this matter",
                "why it matters"
            }

            is_thesis_followup = (
                last_private_topic == "thesis"
                and
                clean_lower_text
                in thesis_followup_phrases
            )

            is_personal = (
                is_thesis_followup
                or
                any(
                    keyword in lower_text
                    for keyword in personal_keywords
                )
            )

            if is_personal:

                print(
                    "Personal information request detected."
                )

                if verify_user():

                    print(
                        "Thinking "
                        "(Authenticated with Memory File)..."
                    )

                    memory_data = load_memory()

                    thesis_reply = (
                        answer_thesis_memory_question(
                            user_text,
                            memory_data,
                            allow_followup=is_thesis_followup
                        )
                    )

                    if thesis_reply is not None:

                        last_private_topic = "thesis"

                        print(
                            "Answering from local "
                            "authenticated thesis memory."
                        )

                        tts_start = time.time()

                        speak(thesis_reply)

                        tts_seconds = (
                            time.time()
                            - tts_start
                        )

                        total_seconds = (
                            time.time()
                            - turn_start
                        )

                        log_performance(
                            "personal_local",
                            stt_seconds,
                            0.0,
                            tts_seconds,
                            total_seconds,
                            success=True
                        )

                        print(
                            f"[Performance] "
                            f"STT {stt_seconds:.2f}s | "
                            f"LLM 0.00s | "
                            f"TTS {tts_seconds:.2f}s | "
                            f"Total {total_seconds:.2f}s"
                        )

                        continue

                    last_private_topic = None

                    llm_start = time.time()
                    reply = ask_llama(
                        user_text,
                        memory_context=memory_data
                    )
                    llm_seconds = time.time() - llm_start

                    tts_start = time.time()
                    speak(reply)
                    tts_seconds = time.time() - tts_start

                    total_seconds = time.time() - turn_start

                    log_performance(
                        "personal",
                        stt_seconds,
                        llm_seconds,
                        tts_seconds,
                        total_seconds,
                        success=True
                    )

                    print(
                        f"[Performance] STT {stt_seconds:.2f}s | "
                        f"LLM {llm_seconds:.2f}s | "
                        f"TTS {tts_seconds:.2f}s | "
                        f"Total {total_seconds:.2f}s"
                    )

            else:

                last_private_topic = None

                print(
                    "Thinking "
                    "(General Question via Ollama)..."
                )

                conversation_context = "\n".join(
                    f"{role}: {message}"
                    for role, message in conversation_history
                )

                math_reply = calculate_voice_math(user_text)

                if math_reply is not None:
                    print("Answering from local math calculator.")

                    reply = math_reply
                    llm_seconds = 0.0

                    tts_start = time.time()
                    speak(reply)
                    tts_seconds = time.time() - tts_start

                else:
                    llm_start = time.time()
                    reply = ask_llama(
                        user_text,
                        memory_context=None,
                        conversation_context=conversation_context,
                        stream_to_tts=True
                    )

                    if LAST_STREAM_METRICS.get("llm_complete_seconds") is not None:
                        llm_seconds = LAST_STREAM_METRICS["llm_complete_seconds"]
                    else:
                        llm_seconds = time.time() - llm_start

                    # Streaming Piper playback is handled by ask_llama().
                    tts_seconds = 0.0

                total_seconds = time.time() - turn_start

                log_performance(
                    "general",
                    stt_seconds,
                    llm_seconds,
                    tts_seconds,
                    total_seconds,
                    success=True
                )

                print(
                    f"[Performance] STT {stt_seconds:.2f}s | "
                    f"LLM {llm_seconds:.2f}s | "
                    f"TTS {tts_seconds:.2f}s | "
                    f"Total {total_seconds:.2f}s"
                )

                # Store general conversation only after a response.
                # Personal/private requests are never added here.
                conversation_history.append(
                    ("User", user_text)
                )
                conversation_history.append(
                    ("Assistant", reply)
                )

        except KeyboardInterrupt:

            print(
                "\nStopping Fozle Assistant. Goodbye!"
            )

            sys.exit(0)

        except Exception as e:

            print(
                f"Unexpected assistant error: {e}"
            )


if __name__ == "__main__":
    main()
