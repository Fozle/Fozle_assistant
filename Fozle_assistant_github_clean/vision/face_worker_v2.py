import cv2
import numpy as np
import os
import json
import sys
import time
import statistics
from collections import deque

BASE = os.path.expanduser("~/fozle_project/vision")

YUNET_MODEL = os.path.join(
    BASE,
    "models_v2",
    "face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL = os.path.join(
    BASE,
    "models_v2",
    "face_recognition_sface_2021dec.onnx"
)

PROFILE_FILE = os.path.join(
    BASE,
    "profiles_v2",
    "owner_001.npz"
)

META_FILE = os.path.join(
    BASE,
    "profiles_v2",
    "owner_001.json"
)

# ---------------------------------------------------------
# Recognition thresholds
# Calibrated from owner's genuine score distribution.
# Security threshold will be calibrated separately later.
# ---------------------------------------------------------

KNOWN_ENTER = 0.65
KNOWN_HOLD = 0.55

HISTORY_SIZE = 7
MIN_HISTORY = 5

KNOWN_STABLE_SECONDS = 0.6
UNKNOWN_STABLE_SECONDS = 1.2
KNOWN_LOST_SECONDS = 1.2
CLEAR_AFTER_SECONDS = 1.2

KNOWN_HEARTBEAT_SECONDS = 3.0

# ---------------------------------------------------------
# Frame quality
# ---------------------------------------------------------

MIN_FACE_SIZE = 95
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 225
MIN_BLUR = 45.0
MIN_DETECTION_SCORE = 0.80

# Low-light processing.
# Normal recognition remains unchanged in good lighting.
LOW_LIGHT_TRIGGER = 85.0
LOW_LIGHT_MIN_BRIGHTNESS = 18.0

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def enhance_low_light(frame):
    """
    Improve luminance only, while preserving color information.
    Used as a second recognition path in dim conditions.
    """

    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    l = clahe.apply(l)

    enhanced = cv2.merge(
        (l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    # Mild gamma lift for dark regions.
    gamma = 0.75

    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(
        enhanced,
        table
    )


def send(message):
    print(message, flush=True)


# ---------------------------------------------------------
# Load profile
# ---------------------------------------------------------

try:
    profile = np.load(PROFILE_FILE)

    enrolled = (
        profile["embeddings"]
        .astype(np.float32)
    )

    enrolled /= (
        np.linalg.norm(
            enrolled,
            axis=1,
            keepdims=True
        ) + 1e-8
    )

except Exception as e:
    send(f"ERROR|profile|{e}")
    sys.exit(1)


try:
    with open(
        META_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        meta = json.load(f)

    USER_ID = str(
        meta.get(
            "user_id",
            "owner_001"
        )
    )

    USER_NAME = str(
        meta.get(
            "name",
            "Fozle"
        )
    )

    USER_ROLE = str(
        meta.get(
            "role",
            "owner"
        )
    )

except Exception as e:
    send(f"ERROR|metadata|{e}")
    sys.exit(1)


# ---------------------------------------------------------
# Load YuNet + SFace
# ---------------------------------------------------------

try:
    detector = cv2.FaceDetectorYN_create(
        YUNET_MODEL,
        "",
        (320, 320),
        0.6,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF_create(
        SFACE_MODEL,
        ""
    )

except Exception as e:
    send(f"ERROR|models|{e}")
    sys.exit(1)


# ---------------------------------------------------------
# Camera
# ---------------------------------------------------------

camera = cv2.VideoCapture(
    0,
    cv2.CAP_V4L2
)

# Use MJPG so the USB webcam can deliver higher resolution
# at full frame rate without the bandwidth penalty of YUYV.
camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    960
)

camera.set(
    cv2.CAP_PROP_FPS,
    30
)

camera.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1
)

if not camera.isOpened():
    send("ERROR|camera|cannot open /dev/video0")
    sys.exit(1)

actual_width = int(
    camera.get(cv2.CAP_PROP_FRAME_WIDTH)
)

actual_height = int(
    camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

actual_fps = float(
    camera.get(cv2.CAP_PROP_FPS)
)

send(
    f"CAMERA|{actual_width}x{actual_height}|"
    f"{actual_fps:.1f}fps"
)


score_history = deque(
    maxlen=HISTORY_SIZE
)

current_state = "CLEAR"

candidate_state = None
candidate_started = None

no_face_since = None
known_lost_since = None

last_known_report = 0.0


def set_candidate(state, now):
    global candidate_state
    global candidate_started

    if candidate_state != state:
        candidate_state = state
        candidate_started = now


def clear_candidate():
    global candidate_state
    global candidate_started

    candidate_state = None
    candidate_started = None


def switch_known(now):
    global current_state
    global last_known_report
    global known_lost_since

    current_state = "KNOWN"
    known_lost_since = None
    clear_candidate()

    send(
        f"KNOWN|{USER_ID}|"
        f"{USER_NAME}|{USER_ROLE}"
    )

    last_known_report = now


def switch_unknown():
    global current_state
    global known_lost_since

    current_state = "UNKNOWN"
    known_lost_since = None
    clear_candidate()

    send("UNKNOWN")


def switch_clear():
    global current_state
    global no_face_since
    global known_lost_since

    current_state = "CLEAR"

    score_history.clear()

    no_face_since = None
    known_lost_since = None

    clear_candidate()

    send("CLEAR")


send("READY")


try:

    while True:

        ok, frame = camera.read()

        if not ok:
            time.sleep(0.03)
            continue

        now = time.time()

        height, width = frame.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        # -----------------------------------------------------
        # Primary YuNet detection on the original image.
        # -----------------------------------------------------

        _, faces = detector.detect(
            frame
        )

        # -----------------------------------------------------
        # Low-light YuNet fallback.
        #
        # If the original dark frame does not produce a face,
        # enhance the whole image and run YuNet one more time.
        # This improves detection without lowering the
        # recognition/security threshold.
        # -----------------------------------------------------

        if faces is None or len(faces) == 0:

            scene_gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            scene_brightness = float(
                scene_gray.mean()
            )

            if scene_brightness < LOW_LIGHT_TRIGGER:

                detection_enhanced_frame = (
                    enhance_low_light(
                        frame
                    )
                )

                _, enhanced_faces = detector.detect(
                    detection_enhanced_frame
                )

                if (
                    enhanced_faces is not None
                    and len(enhanced_faces) > 0
                ):
                    faces = enhanced_faces

        # =====================================================
        # NO FACE
        # =====================================================

        if faces is None or len(faces) == 0:

            clear_candidate()
            known_lost_since = None

            if no_face_since is None:
                no_face_since = now

            if (
                current_state != "CLEAR"
                and
                now - no_face_since
                >= CLEAR_AFTER_SECONDS
            ):
                switch_clear()

            time.sleep(0.02)
            continue

        no_face_since = None

        # =====================================================
        # MULTIPLE PEOPLE
        # Privacy-first behaviour:
        # never authenticate owner when multiple faces present.
        # =====================================================

        if len(faces) > 1:

            score_history.clear()

            if current_state == "KNOWN":

                if known_lost_since is None:
                    known_lost_since = now

                elif (
                    now - known_lost_since
                    >= KNOWN_LOST_SECONDS
                ):
                    switch_unknown()

            elif current_state != "UNKNOWN":

                set_candidate(
                    "UNKNOWN",
                    now
                )

                if (
                    candidate_started is not None
                    and
                    now - candidate_started
                    >= UNKNOWN_STABLE_SECONDS
                ):
                    switch_unknown()

            time.sleep(0.02)
            continue

        # =====================================================
        # SINGLE FACE
        # =====================================================

        face = faces[0]

        x, y, fw, fh = (
            face[:4]
            .astype(int)
        )

        detection_score = float(
            face[-1]
        )

        x = max(
            0,
            x
        )

        y = max(
            0,
            y
        )

        fw = min(
            fw,
            width - x
        )

        fh = min(
            fh,
            height - y
        )

        if fw <= 0 or fh <= 0:
            continue

        crop = frame[
            y:y + fh,
            x:x + fw
        ]

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        brightness = float(
            gray.mean()
        )

        blur = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        low_light = (
            brightness < LOW_LIGHT_TRIGGER
        )

        quality_ok = (
            fw >= MIN_FACE_SIZE
            and
            fh >= MIN_FACE_SIZE
            and
            (
                LOW_LIGHT_MIN_BRIGHTNESS
                if low_light
                else MIN_BRIGHTNESS
            )
            <= brightness
            <= MAX_BRIGHTNESS
            and
            blur >= MIN_BLUR
            and
            detection_score
            >= MIN_DETECTION_SCORE
        )

        # Poor frame does NOT immediately remove
        # an already verified identity.
        if not quality_ok:
            time.sleep(0.02)
            continue

        # =====================================================
        # SFace embedding
        # =====================================================

        try:

            # ------------------------------
            # Normal image embedding
            # ------------------------------

            aligned = recognizer.alignCrop(
                frame,
                face
            )

            feature = (
                recognizer.feature(
                    aligned
                )
                .flatten()
                .astype(np.float32)
            )

            norm = np.linalg.norm(
                feature
            )

            if norm <= 0:
                continue

            feature /= norm

            normal_scores = (
                enrolled @ feature
            )

            normal_top3 = float(
                np.mean(
                    np.sort(
                        normal_scores
                    )[-3:]
                )
            )

            top3_score = normal_top3

            # ------------------------------
            # Low-light second path
            # ------------------------------

            if low_light:

                enhanced_frame = (
                    enhance_low_light(
                        frame
                    )
                )

                enhanced_aligned = (
                    recognizer.alignCrop(
                        enhanced_frame,
                        face
                    )
                )

                enhanced_feature = (
                    recognizer.feature(
                        enhanced_aligned
                    )
                    .flatten()
                    .astype(np.float32)
                )

                enhanced_norm = np.linalg.norm(
                    enhanced_feature
                )

                if enhanced_norm > 0:

                    enhanced_feature /= (
                        enhanced_norm
                    )

                    enhanced_scores = (
                        enrolled
                        @ enhanced_feature
                    )

                    enhanced_top3 = float(
                        np.mean(
                            np.sort(
                                enhanced_scores
                            )[-3:]
                        )
                    )

                    # Never make the good-light/original
                    # result worse. Use enhancement only
                    # when it actually improves similarity.
                    top3_score = max(
                        normal_top3,
                        enhanced_top3
                    )

        except Exception:
            continue

        score_history.append(
            top3_score
        )

        if len(score_history) < MIN_HISTORY:
            continue

        stable_score = float(
            statistics.median(
                score_history
            )
        )

        # =====================================================
        # CURRENTLY KNOWN
        #
        # Hysteresis:
        # entering requires 0.65,
        # remaining known only requires 0.55.
        # =====================================================

        if current_state == "KNOWN":

            if stable_score >= KNOWN_HOLD:

                known_lost_since = None

                if (
                    now - last_known_report
                    >= KNOWN_HEARTBEAT_SECONDS
                ):
                    send(
                        f"KNOWN|{USER_ID}|"
                        f"{USER_NAME}|{USER_ROLE}"
                    )

                    last_known_report = now

            else:

                if known_lost_since is None:
                    known_lost_since = now

                elif (
                    now - known_lost_since
                    >= KNOWN_LOST_SECONDS
                ):
                    switch_unknown()

            continue

        # =====================================================
        # NOT CURRENTLY KNOWN
        # =====================================================

        if stable_score >= KNOWN_ENTER:

            set_candidate(
                "KNOWN",
                now
            )

            if (
                candidate_started is not None
                and
                now - candidate_started
                >= KNOWN_STABLE_SECONDS
            ):
                switch_known(now)

        else:

            set_candidate(
                "UNKNOWN",
                now
            )

            if (
                candidate_started is not None
                and
                now - candidate_started
                >= UNKNOWN_STABLE_SECONDS
            ):
                switch_unknown()

        time.sleep(0.02)


except KeyboardInterrupt:
    pass

finally:

    camera.release()

    send("STOPPED")
