# Fozle Assistant 🤖

**A privacy-focused Edge AI voice assistant robot for elderly care, running on the NVIDIA Jetson Orin Nano.**

Fozle Assistant is a prototype voice assistant that helps older adults with simple everyday tasks: answering questions, doing basic calculations and managing personal reminders. The main AI functions (speech recognition, language model and text-to-speech) run **locally on the device** to reduce dependence on cloud services and to keep personal information private. Face recognition is used to identify registered users before personal reminder information is shown.

> This project was developed as a Bachelor's thesis in the Degree Programme in Internet of Things at Savonia University of Applied Sciences (2026).
>
> ⚠️ Fozle Assistant is an **experimental student prototype**. It is **not a medical device** and is not intended to replace caregivers or healthcare professionals.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎙️ **Wake and sleep** | Activate with *"Hello Fozle"*, send back to sleep with *"Stop"*. Normal questions are ignored while sleeping. |
| 🗣️ **Speech recognition** | Local speech-to-text with [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) (`base.en` model). |
| 🧠 **General questions** | Local language model: **Llama 3.2 1B** through [Ollama](https://ollama.com/). |
| 🔊 **Voice output** | Local text-to-speech with [Piper](https://github.com/OHF-Voice/piper1-gpl), with streaming so speech starts before the full answer is ready. |
| ➗ **Local calculator** | Addition, subtraction, multiplication and division (including division-by-zero handling) without using the LLM. |
| 👤 **Face recognition** | Face detection with **YuNet** and recognition with **SFace** (OpenCV), using cosine similarity against stored face profiles. |
| ⏰ **Personal reminders** | Create, save, list, deliver and cancel reminders by voice, with confirmation. Stored in a local database. |
| 🔒 **Privacy control** | Personal reminders are only shown to a recognized registered user. Unknown users are refused. |

---

## 🛠️ Hardware

| Component | Used in this project |
|---|---|
| Main computer | NVIDIA Jetson Orin Nano Developer Kit |
| Camera + microphone | Sandberg USB Webcam Pro |
| Speaker | USB speaker |
| Body | Custom 3D-printed robot body (webcam mounted in the head) |

---

## 🧩 System architecture

```
 User voice ──► Microphone ──► Faster-Whisper (STT) ──► Command routing
                                                           │
                    ┌──────────────────────┬───────────────┼────────────────────┐
                    ▼                      ▼               ▼                    ▼
            Local calculator      Reminder system    Ollama + Llama 3.2 1B   Identity check
             (Python)              (local DB)         (general questions)     (YuNet + SFace)
                    └──────────────────────┴───────────────┬────────────────────┘
                                                           ▼
                                                   Piper TTS ──► USB speaker

 Camera ──► Face detection & recognition ──► user ID (owner / registered / unknown)
```

| Stage | Input | Processing | Output |
|---|---|---|---|
| 1 | User voice | Microphone records speech | Audio |
| 2 | Recorded audio | Faster-Whisper | Text |
| 3 | Text request | Command routing | Selected function |
| 4A | Calculation or reminder | Local Python functions | Answer or saved action |
| 4B | General question | Ollama with Llama 3.2 1B | Generated answer |
| 5 | Text answer | Piper TTS | Audio response |
| 6 | Audio | USB speaker | Spoken answer |

The camera system runs alongside the voice pipeline and provides the identity of the person in front of the robot when a private request is made.

---

## 🚀 Getting started

### Prerequisites
- NVIDIA Jetson Orin Nano with JetPack (Ubuntu-based) installed
- Python 3
- USB webcam with microphone, and a USB speaker
- [Ollama](https://ollama.com/download) installed on the Jetson

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/fozle-assistant.git
cd fozle-assistant
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the models
```bash
# Local language model
ollama pull llama3.2:1b
```
- **Faster-Whisper** `base.en` is downloaded automatically the first time it runs.
- **Piper**: download an English voice model (`.onnx` + `.json`). See the [Piper voices list](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md).
- **YuNet** and **SFace**: download the ONNX models from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models).

### 4. Register users
Register face profiles for the owner and any other users before first use, so the robot can recognize them.

### 5. Run
```bash
python3 -u fozle_integrated_stage4.py
```
At startup the application loads the Piper voice, initializes Faster-Whisper, starts the camera and starts the local reminder service.

---

## 💬 Example commands

| Say | What happens |
|---|---|
| *"Hello Fozle"* | Wakes the assistant. It answers *"Yes?"* |
| *"Stop"* | Puts the assistant back to sleep |
| *"What is the capital of Finland?"* | Answered by the local LLM |
| *"What is 25 multiplied by 4?"* | Answered by the local calculator |
| *"Who am I?"* | Face recognition: *"You're Fozle."* or *"I can see you, but I don't recognize you."* |
| *"Remind me to drink water in 10 minutes"* | Creates a reminder after you confirm with *"Yes"* |
| *"Cancel water reminder"* | Cancels the reminder after confirmation |
| *"What is my medication reminder?"* | Shown only to a recognized registered user |

---

## 📊 Test results

The final functional tests were carried out on **16 October 2026**. **Eight of nine** test groups passed, and one was marked as partial.

| ID | Test | Result |
|---|---|---|
| T01 | Wake and sleep | ✅ PASS |
| T02 | General AI questions | ✅ PASS |
| T03 | Mathematical calculations | ✅ PASS |
| T04 | Registered face recognition | ✅ PASS |
| T05 | Unknown face recognition | ⚠️ PARTIAL (correct answer, but the recognition state changed during the sequence) |
| T06 | Reminder creation | ✅ PASS |
| T07 | Reminder notification | ✅ PASS |
| T08 | Reminder cancellation | ✅ PASS |
| T09 | Privacy and user separation | ✅ PASS |

**Selected response times** (from the start of transcription to the end of audio playback):

| Request | Total time |
|---|---|
| 25 × 4 (local calculator) | 4.25 s |
| 10 + 10 (local calculator) | 3.94 s |
| "Who am I?" (registered user) | 3.18–3.39 s |
| "What is photosynthesis?" (local LLM, streamed) | 17.47 s |

**Hardware monitoring** (about 15 minutes): RAM about 5.9–6.1 GB, GPU temperature 48.5–51.9 °C, input power about 8.1–8.3 W.

> These are selected measurements from prototype testing, not averages or accuracy figures.

---

## ⚠️ Known limitations

- Speech recognition sometimes transcribes words incorrectly (for example, *"Hello Fozle"* → *"Hello, cuddly"*).
- The first LLM answer is slow because the model has to be loaded, and the small model can give wrong answers.
- Command routing sometimes sends a request to the wrong function.
- Face recognition state can change briefly. A future version should require a stable result over several frames before showing personal data.
- The personal memory function has a known routing issue and was not covered by the functional tests.
- No controlled test with the internet disconnected has been done yet, so offline operation of all functions is not confirmed.
- Not tested with older adults or in real care environments.

---

## 🔐 Privacy note

Face templates are **biometric data** under the GDPR (Article 4(14)) and belong to the special categories of personal data (Article 9). If you use this project with real people:
- get their **explicit consent** before registering their face,
- keep face profiles, reminders and memory files **protected on the device**,
- **don't commit** face data, reminder databases or personal logs to Git. Add them to `.gitignore`.

---

## 🗺️ Future work

- More reliable speech recognition for different speakers
- More natural reminder commands
- Faster and more accurate local language model responses
- More stable face recognition and a second way to verify identity
- Controlled offline (no-internet) testing
- User testing with older adults
---

## 🙏 Acknowledgements

- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN
- [Ollama](https://ollama.com/) and [Llama 3.2](https://github.com/meta-llama/llama-models) by Meta
- [Piper](https://github.com/OHF-Voice/piper1-gpl) by the Open Home Foundation
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) for the YuNet and SFace models
- Savonia University of Applied Sciences, for supervision and 3D-printing facilities

---
