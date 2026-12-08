import cv2
import numpy as np
import os
import json
import sys
import time
import statistics
from collections import deque
import ctypes
import csv
import tensorrt as trt
from datetime import datetime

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

PROFILE_DIR = os.path.join(
    BASE,
    "profiles_v2"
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
# Load all local SFace profiles
# ---------------------------------------------------------

def load_registered_profiles():

    profiles = []

    if not os.path.isdir(PROFILE_DIR):
        send("ERROR|profile_directory_missing")
        return profiles

    for filename in sorted(
        os.listdir(PROFILE_DIR)
    ):

        if not filename.endswith(".json"):
            continue

        stem = filename[:-5]

        json_path = os.path.join(
            PROFILE_DIR,
            filename
        )

        npz_path = os.path.join(
            PROFILE_DIR,
            stem + ".npz"
        )

        if not os.path.isfile(npz_path):
            continue

        try:

            with open(
                json_path,
                "r",
                encoding="utf-8"
            ) as f:

                meta = json.load(f)

            profile = np.load(npz_path)

            embeddings = (
                profile["embeddings"]
                .astype(np.float32)
            )

            if embeddings.ndim == 1:

                embeddings = embeddings.reshape(
                    1,
                    -1
                )

            norms = np.linalg.norm(
                embeddings,
                axis=1,
                keepdims=True
            )

            embeddings = (
                embeddings
                /
                (norms + 1e-8)
            )

            user_id = str(
                meta.get(
                    "user_id",
                    stem
                )
            )

            profiles.append({
                "user_id": user_id,
                "name": str(
                    meta.get(
                        "name",
                        user_id
                    )
                ),
                "role": str(
                    meta.get(
                        "role",
                        "user"
                    )
                ),
                "embeddings": embeddings
            })

        except Exception as e:

            send(
                f"ERROR|profile_load|"
                f"{stem}|{e}"
            )

    return profiles


REGISTERED_PROFILES = (
    load_registered_profiles()
)

if not REGISTERED_PROFILES:

    send("ERROR|profile|no_valid_profiles")
    sys.exit(1)


PROFILE_BY_ID = {
    profile["user_id"]: profile
    for profile in REGISTERED_PROFILES
}


def best_profile_match(feature):
    """
    Compare one normalized SFace feature against every
    registered local profile and return the best identity.
    """

    best_profile = None
    best_score = -1.0

    for profile in REGISTERED_PROFILES:

        scores = (
            profile["embeddings"]
            @ feature
        )

        if scores.size == 0:
            continue

        sample_count = min(
            3,
            scores.size
        )

        score = float(
            np.mean(
                np.sort(scores)[
                    -sample_count:
                ]
            )
        )

        if score > best_score:

            best_score = score
            best_profile = profile

    return (
        best_profile,
        best_score
    )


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



# ============================================================
# TENSORRT FALL DETECTION
#
# Same camera frame is reused by:
#   1. YuNet + SFace identity
#   2. YOLO11n-Pose TensorRT fall detector
#
# No second process opens /dev/video0.
# No raw video is stored.
# ============================================================

FALL_ENGINE_PATH = os.path.expanduser(
    "~/fozle_project/fall_detection/"
    "yolo11n-pose_fp16.engine"
)

FALL_LOG_FILE = os.path.expanduser(
    "~/fozle_project/fall_detection/"
    "outputs/fall_events_unified_v1.csv"
)

FALL_INPUT_SIZE = 416

FALL_FRAME_WIDTH = 640
FALL_FRAME_HEIGHT = 480

FALL_CONF_THRESHOLD = 0.30
FALL_KEYPOINT_THRESHOLD = 0.40
FALL_NMS_THRESHOLD = 0.45


# ------------------------------------------------------------
# Temporal fall thresholds
# ------------------------------------------------------------

FALL_UPRIGHT_ANGLE = 60.0

FALL_HORIZONTAL_ANGLE = 35.0

# Once a fall candidate has started, allow some
# pose-angle jitter while confirming the posture.
FALL_HORIZONTAL_HOLD_ANGLE = 45.0

# Candidate-only bounding-box hysteresis.
#
# This is intentionally lower than the NORMAL-state fallback.
# It is used only AFTER a strong dynamic fall candidate has
# already been detected.
FALL_HORIZONTAL_HOLD_BOX_RATIO = 1.55

FALL_HORIZONTAL_BOX_RATIO = 1.80

FALL_RAPID_ANGLE_DROP = 35.0

FALL_RAPID_WINDOW = 1.0

FALL_VERTICAL_DROP_THRESHOLD = 0.12

FALL_HORIZONTAL_CONFIRM_SECONDS = 2.0

FALL_STILLNESS_SECONDS = 1.5

# Fall branch works on 640x480,
# therefore this stays calibrated
# to the tested V5.1 value.
FALL_STILLNESS_PIXELS = 35.0

FALL_CANDIDATE_TIMEOUT = 5.0

FALL_RECOVERY_ANGLE = 65.0

FALL_RECOVERY_SECONDS = 2.0

FALL_HISTORY_SECONDS = 4.0


fall_angle_history = deque()
fall_center_history = deque()
fall_box_y_history = deque()

fall_state = "NORMAL"

fall_candidate_started = None
fall_horizontal_since = None
fall_recovery_since = None

fall_last_person_seen = 0.0


# ============================================================
# CUDA RUNTIME
# ============================================================

def fall_load_cudart():

    errors = []

    for name in (
        "libcudart.so.12",
        "libcudart.so"
    ):

        try:
            return ctypes.CDLL(name)

        except OSError as e:
            errors.append(
                f"{name}: {e}"
            )

    raise RuntimeError(
        "CUDA runtime unavailable: "
        + " | ".join(errors)
    )


fall_cudart = fall_load_cudart()


fall_cudart.cudaMalloc.argtypes = [
    ctypes.POINTER(
        ctypes.c_void_p
    ),
    ctypes.c_size_t
]

fall_cudart.cudaMalloc.restype = (
    ctypes.c_int
)


fall_cudart.cudaFree.argtypes = [
    ctypes.c_void_p
]

fall_cudart.cudaFree.restype = (
    ctypes.c_int
)


fall_cudart.cudaMemcpyAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_void_p
]

fall_cudart.cudaMemcpyAsync.restype = (
    ctypes.c_int
)


fall_cudart.cudaStreamCreate.argtypes = [
    ctypes.POINTER(
        ctypes.c_void_p
    )
]

fall_cudart.cudaStreamCreate.restype = (
    ctypes.c_int
)


fall_cudart.cudaStreamSynchronize.argtypes = [
    ctypes.c_void_p
]

fall_cudart.cudaStreamSynchronize.restype = (
    ctypes.c_int
)


fall_cudart.cudaStreamDestroy.argtypes = [
    ctypes.c_void_p
]

fall_cudart.cudaStreamDestroy.restype = (
    ctypes.c_int
)


FALL_MEMCPY_H2D = 1
FALL_MEMCPY_D2H = 2


def fall_cuda_check(
    code,
    operation
):

    if code != 0:

        raise RuntimeError(
            f"{operation} failed "
            f"with CUDA code {code}"
        )


# ============================================================
# TENSORRT RUNTIME
# ============================================================

class FallTensorRTPose:

    def __init__(
        self,
        engine_path
    ):

        logger = trt.Logger(
            trt.Logger.WARNING
        )

        with open(
            engine_path,
            "rb"
        ) as f:

            engine_bytes = f.read()

        self.runtime = trt.Runtime(
            logger
        )

        self.engine = (
            self.runtime
            .deserialize_cuda_engine(
                engine_bytes
            )
        )

        if self.engine is None:

            raise RuntimeError(
                "Could not load fall "
                "TensorRT engine"
            )

        self.context = (
            self.engine
            .create_execution_context()
        )

        if self.context is None:

            raise RuntimeError(
                "Could not create fall "
                "TensorRT context"
            )

        self.input_name = "images"
        self.output_name = "output0"

        self.input_shape = tuple(
            self.engine.get_tensor_shape(
                self.input_name
            )
        )

        self.output_shape = tuple(
            self.engine.get_tensor_shape(
                self.output_name
            )
        )

        expected_input = (
            1,
            3,
            416,
            416
        )

        expected_output = (
            1,
            56,
            3549
        )

        if (
            self.input_shape
            != expected_input
        ):

            raise RuntimeError(
                "Unexpected fall input: "
                f"{self.input_shape}"
            )

        if (
            self.output_shape
            != expected_output
        ):

            raise RuntimeError(
                "Unexpected fall output: "
                f"{self.output_shape}"
            )

        self.host_input = np.empty(
            self.input_shape,
            dtype=np.float32
        )

        self.host_output = np.empty(
            self.output_shape,
            dtype=np.float32
        )

        self.device_input = (
            ctypes.c_void_p()
        )

        self.device_output = (
            ctypes.c_void_p()
        )

        self.stream = (
            ctypes.c_void_p()
        )

        fall_cuda_check(
            fall_cudart.cudaMalloc(
                ctypes.byref(
                    self.device_input
                ),
                self.host_input.nbytes
            ),
            "cudaMalloc(input)"
        )

        fall_cuda_check(
            fall_cudart.cudaMalloc(
                ctypes.byref(
                    self.device_output
                ),
                self.host_output.nbytes
            ),
            "cudaMalloc(output)"
        )

        fall_cuda_check(
            fall_cudart.cudaStreamCreate(
                ctypes.byref(
                    self.stream
                )
            ),
            "cudaStreamCreate"
        )

        ok = (
            self.context
            .set_tensor_address(
                self.input_name,
                int(
                    self.device_input.value
                )
            )
        )

        if not ok:

            raise RuntimeError(
                "Could not bind fall input"
            )

        ok = (
            self.context
            .set_tensor_address(
                self.output_name,
                int(
                    self.device_output.value
                )
            )
        )

        if not ok:

            raise RuntimeError(
                "Could not bind fall output"
            )


    def infer(
        self,
        tensor
    ):

        np.copyto(
            self.host_input,
            tensor
        )

        fall_cuda_check(
            fall_cudart.cudaMemcpyAsync(
                self.device_input,
                ctypes.c_void_p(
                    self.host_input.ctypes.data
                ),
                self.host_input.nbytes,
                FALL_MEMCPY_H2D,
                self.stream
            ),
            "fall H2D"
        )

        ok = (
            self.context
            .execute_async_v3(
                self.stream.value
            )
        )

        if not ok:

            raise RuntimeError(
                "Fall TensorRT inference failed"
            )

        fall_cuda_check(
            fall_cudart.cudaMemcpyAsync(
                ctypes.c_void_p(
                    self.host_output.ctypes.data
                ),
                self.device_output,
                self.host_output.nbytes,
                FALL_MEMCPY_D2H,
                self.stream
            ),
            "fall D2H"
        )

        fall_cuda_check(
            fall_cudart.cudaStreamSynchronize(
                self.stream
            ),
            "fall stream sync"
        )

        return self.host_output.copy()


    def close(self):

        if self.device_input.value:

            fall_cudart.cudaFree(
                self.device_input
            )

            self.device_input = (
                ctypes.c_void_p()
            )

        if self.device_output.value:

            fall_cudart.cudaFree(
                self.device_output
            )

            self.device_output = (
                ctypes.c_void_p()
            )

        if self.stream.value:

            fall_cudart.cudaStreamDestroy(
                self.stream
            )

            self.stream = (
                ctypes.c_void_p()
            )


# ============================================================
# FALL PREPROCESSING
# ============================================================

def fall_letterbox(frame):

    h, w = frame.shape[:2]

    scale = min(
        FALL_INPUT_SIZE / w,
        FALL_INPUT_SIZE / h
    )

    new_w = int(
        round(
            w * scale
        )
    )

    new_h = int(
        round(
            h * scale
        )
    )

    resized = cv2.resize(
        frame,
        (
            new_w,
            new_h
        ),
        interpolation=cv2.INTER_LINEAR
    )

    pad_x = (
        FALL_INPUT_SIZE
        -
        new_w
    ) / 2.0

    pad_y = (
        FALL_INPUT_SIZE
        -
        new_h
    ) / 2.0

    left = int(
        round(
            pad_x - 0.1
        )
    )

    right = int(
        round(
            pad_x + 0.1
        )
    )

    top = int(
        round(
            pad_y - 0.1
        )
    )

    bottom = int(
        round(
            pad_y + 0.1
        )
    )

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(
            114,
            114,
            114
        )
    )

    rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    tensor = (
        rgb.astype(
            np.float32
        )
        /
        255.0
    )

    tensor = tensor.transpose(
        2,
        0,
        1
    )

    tensor = np.expand_dims(
        tensor,
        0
    )

    tensor = np.ascontiguousarray(
        tensor,
        dtype=np.float32
    )

    return (
        tensor,
        scale,
        left,
        top
    )


# ============================================================
# FALL NMS
# ============================================================

def fall_nms(
    boxes,
    scores,
    iou_threshold
):

    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (
        np.maximum(
            0.0,
            x2 - x1
        )
        *
        np.maximum(
            0.0,
            y2 - y1
        )
    )

    order = (
        scores.argsort()[::-1]
    )

    keep = []

    while order.size > 0:

        i = int(
            order[0]
        )

        keep.append(i)

        if order.size == 1:
            break

        rest = order[1:]

        xx1 = np.maximum(
            x1[i],
            x1[rest]
        )

        yy1 = np.maximum(
            y1[i],
            y1[rest]
        )

        xx2 = np.minimum(
            x2[i],
            x2[rest]
        )

        yy2 = np.minimum(
            y2[i],
            y2[rest]
        )

        iw = np.maximum(
            0.0,
            xx2 - xx1
        )

        ih = np.maximum(
            0.0,
            yy2 - yy1
        )

        intersection = (
            iw * ih
        )

        union = (
            areas[i]
            +
            areas[rest]
            -
            intersection
        )

        iou = (
            intersection
            /
            np.maximum(
                union,
                1e-6
            )
        )

        order = rest[
            iou
            <=
            iou_threshold
        ]

    return keep


# ============================================================
# FALL POSE DECODER
# ============================================================

def fall_decode_pose(
    output,
    scale,
    pad_x,
    pad_y,
    frame_width,
    frame_height
):

    prediction = (
        output[0].T
    )

    scores = (
        prediction[:, 4]
    )

    mask = (
        scores
        >=
        FALL_CONF_THRESHOLD
    )

    prediction = (
        prediction[mask]
    )

    scores = (
        scores[mask]
    )

    if len(prediction) == 0:
        return []

    if len(scores) > 300:

        indexes = np.argsort(
            scores
        )[-300:]

        prediction = (
            prediction[indexes]
        )

        scores = (
            scores[indexes]
        )

    xywh = (
        prediction[:, 0:4]
    )

    cx = xywh[:, 0]
    cy = xywh[:, 1]
    bw = xywh[:, 2]
    bh = xywh[:, 3]

    boxes = np.column_stack(
        [
            cx - bw / 2.0,
            cy - bh / 2.0,
            cx + bw / 2.0,
            cy + bh / 2.0
        ]
    )

    keep = fall_nms(
        boxes,
        scores,
        FALL_NMS_THRESHOLD
    )

    detections = []

    for i in keep:

        box = boxes[i].copy()

        box[[0, 2]] = (
            box[[0, 2]]
            -
            pad_x
        ) / scale

        box[[1, 3]] = (
            box[[1, 3]]
            -
            pad_y
        ) / scale

        box[0] = np.clip(
            box[0],
            0,
            frame_width - 1
        )

        box[1] = np.clip(
            box[1],
            0,
            frame_height - 1
        )

        box[2] = np.clip(
            box[2],
            0,
            frame_width - 1
        )

        box[3] = np.clip(
            box[3],
            0,
            frame_height - 1
        )

        keypoints = (
            prediction[
                i,
                5:56
            ]
            .reshape(
                17,
                3
            )
            .copy()
        )

        keypoints[:, 0] = (
            keypoints[:, 0]
            -
            pad_x
        ) / scale

        keypoints[:, 1] = (
            keypoints[:, 1]
            -
            pad_y
        ) / scale

        keypoints[:, 0] = np.clip(
            keypoints[:, 0],
            0,
            frame_width - 1
        )

        keypoints[:, 1] = np.clip(
            keypoints[:, 1],
            0,
            frame_height - 1
        )

        detections.append(
            {
                "box": box,
                "score": float(
                    scores[i]
                ),
                "keypoints": keypoints
            }
        )

    return detections


# ============================================================
# FALL GEOMETRY
# ============================================================

def fall_midpoint(
    keypoints,
    indexes
):

    points = []

    for idx in indexes:

        x, y, conf = (
            keypoints[idx]
        )

        if (
            conf
            >=
            FALL_KEYPOINT_THRESHOLD
        ):

            points.append(
                (
                    x,
                    y
                )
            )

    if not points:
        return None

    return np.mean(
        np.asarray(
            points,
            dtype=np.float32
        ),
        axis=0
    )


def fall_body_angle(
    keypoints
):

    shoulder = fall_midpoint(
        keypoints,
        [
            5,
            6
        ]
    )

    hip = fall_midpoint(
        keypoints,
        [
            11,
            12
        ]
    )

    if (
        shoulder is None
        or
        hip is None
    ):

        return None

    dx = abs(
        float(
            hip[0]
            -
            shoulder[0]
        )
    )

    dy = abs(
        float(
            hip[1]
            -
            shoulder[1]
        )
    )

    return float(
        np.degrees(
            np.arctan2(
                dy,
                max(
                    dx,
                    0.001
                )
            )
        )
    )


def fall_motion_centroid(
    keypoints,
    box
):

    shoulder = fall_midpoint(
        keypoints,
        [
            5,
            6
        ]
    )

    hip = fall_midpoint(
        keypoints,
        [
            11,
            12
        ]
    )

    if (
        shoulder is not None
        and
        hip is not None
    ):

        return (
            float(
                (
                    shoulder[0]
                    +
                    hip[0]
                )
                /
                2.0
            ),
            float(
                (
                    shoulder[1]
                    +
                    hip[1]
                )
                /
                2.0
            )
        )

    x1, y1, x2, y2 = box

    return (
        float(
            (
                x1 + x2
            )
            /
            2.0
        ),
        float(
            (
                y1 + y2
            )
            /
            2.0
        )
    )


def fall_is_horizontal(
    angle,
    box_ratio
):
    """
    Pose-priority horizontal decision.

    If reliable pose geometry is available,
    use body angle as the primary decision.

    Bounding-box ratio is only a fallback
    when pose angle is unavailable.
    """

    if angle is not None:

        return (
            angle
            <=
            FALL_HORIZONTAL_ANGLE
        )

    return (
        box_ratio
        >=
        FALL_HORIZONTAL_BOX_RATIO
    )



def fall_is_horizontal_hold(
    angle,
    box_ratio
):
    """
    Candidate-state horizontal hysteresis.

    NORMAL-state entry remains strict and pose-priority.

    Once a strong dynamic fall candidate already exists,
    confirmation may continue using either:

      1. a horizontal pose angle, or
      2. a strongly horizontal bounding box.

    The box fallback cannot create a fall candidate by itself.
    Final confirmation still requires continuous hold time
    plus stillness.
    """

    pose_hold = (
        angle is not None
        and
        angle
        <=
        FALL_HORIZONTAL_HOLD_ANGLE
    )

    box_hold = (
        box_ratio
        >=
        FALL_HORIZONTAL_HOLD_BOX_RATIO
    )

    return (
        pose_hold
        or
        box_hold
    )

def fall_prune_history(now):

    while (
        fall_angle_history
        and
        now
        -
        fall_angle_history[0][0]
        >
        FALL_HISTORY_SECONDS
    ):

        fall_angle_history.popleft()

    while (
        fall_center_history
        and
        now
        -
        fall_center_history[0][0]
        >
        FALL_HISTORY_SECONDS
    ):

        fall_center_history.popleft()

    while (
        fall_box_y_history
        and
        now
        -
        fall_box_y_history[0][0]
        >
        FALL_HISTORY_SECONDS
    ):

        fall_box_y_history.popleft()


def fall_stillness(now):

    recent = [
        item
        for item
        in fall_center_history
        if (
            now - item[0]
            <=
            FALL_STILLNESS_SECONDS
        )
    ]

    if len(recent) < 4:

        return (
            False,
            None
        )

    coverage = (
        recent[-1][0]
        -
        recent[0][0]
    )

    if (
        coverage
        <
        FALL_STILLNESS_SECONDS
        *
        0.75
    ):

        return (
            False,
            None
        )

    xs = [
        item[1]
        for item in recent
    ]

    ys = [
        item[2]
        for item in recent
    ]

    spread = float(
        np.hypot(
            max(xs) - min(xs),
            max(ys) - min(ys)
        )
    )

    return (
        spread
        <=
        FALL_STILLNESS_PIXELS,
        spread
    )


# ============================================================
# V5.1 CONSERVATIVE DYNAMIC TRIGGER
# ============================================================

def fall_dynamic_event(
    now,
    angle,
    center_y_normalized,
    horizontal
):

    recent_angles = [
        old_angle
        for (
            timestamp,
            old_angle
        )
        in fall_angle_history
        if (
            now - timestamp
            <=
            FALL_RAPID_WINDOW
        )
    ]

    angle_drop = 0.0
    angular_collapse = False

    if (
        angle is not None
        and
        recent_angles
    ):

        previous_max = max(
            recent_angles
        )

        angle_drop = (
            previous_max
            -
            angle
        )

        angular_collapse = (
            previous_max
            >=
            FALL_UPRIGHT_ANGLE
            and
            angle <= 30.0
            and
            angle_drop
            >=
            FALL_RAPID_ANGLE_DROP
        )

    recent_y = [
        old_y
        for (
            timestamp,
            old_y
        )
        in fall_box_y_history
        if (
            now - timestamp
            <=
            FALL_RAPID_WINDOW
        )
    ]

    vertical_drop = 0.0

    if recent_y:

        vertical_drop = (
            center_y_normalized
            -
            min(recent_y)
        )

    moderate_downward = (
        vertical_drop
        >=
        0.08
    )

    strong_downward = (
        vertical_drop
        >=
        FALL_VERTICAL_DROP_THRESHOLD
    )

    trigger = (
        (
            angular_collapse
            and
            (
                horizontal
                or
                moderate_downward
            )
        )
        or
        (
            strong_downward
            and
            horizontal
        )
    )

    return (
        trigger,
        angle_drop,
        vertical_drop
    )


# ============================================================
# FALL EVENT LOG
# ============================================================

def fall_ensure_log():

    directory = os.path.dirname(
        FALL_LOG_FILE
    )

    os.makedirs(
        directory,
        exist_ok=True
    )

    if os.path.exists(
        FALL_LOG_FILE
    ):
        return

    with open(
        FALL_LOG_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "timestamp",
                "event",
                "angle",
                "box_ratio",
                "confidence"
            ]
        )


def fall_log_confirmed(
    angle,
    box_ratio,
    confidence
):

    fall_ensure_log()

    with open(
        FALL_LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                "FALL_CONFIRMED",
                (
                    f"{angle:.1f}"
                    if angle is not None
                    else "NA"
                ),
                f"{box_ratio:.2f}",
                f"{confidence:.3f}"
            ]
        )


# ============================================================
# FALL STATE MACHINE
# ============================================================

def fall_reset_normal():

    global fall_state
    global fall_candidate_started
    global fall_horizontal_since
    global fall_recovery_since

    fall_state = "NORMAL"

    fall_candidate_started = None
    fall_horizontal_since = None
    fall_recovery_since = None


def fall_update_state(
    now,
    angle,
    centroid,
    box,
    frame_height,
    confidence
):

    global fall_state
    global fall_candidate_started
    global fall_horizontal_since
    global fall_recovery_since

    x1, y1, x2, y2 = box

    box_width = max(
        float(
            x2 - x1
        ),
        1.0
    )

    box_height = max(
        float(
            y2 - y1
        ),
        1.0
    )

    box_ratio = (
        box_width
        /
        box_height
    )

    center_y_normalized = (
        (
            y1 + y2
        )
        /
        2.0
        /
        max(
            frame_height,
            1
        )
    )

    horizontal = (
        fall_is_horizontal(
            angle,
            box_ratio
        )
    )

    (
        dynamic,
        angle_drop,
        vertical_drop
    ) = fall_dynamic_event(
        now,
        angle,
        center_y_normalized,
        horizontal
    )

    if angle is not None:

        fall_angle_history.append(
            (
                now,
                angle
            )
        )

    fall_center_history.append(
        (
            now,
            centroid[0],
            centroid[1]
        )
    )

    fall_box_y_history.append(
        (
            now,
            center_y_normalized
        )
    )

    fall_prune_history(now)

    (
        still,
        spread
    ) = fall_stillness(now)


    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    if fall_state == "NORMAL":

        if dynamic:

            fall_state = (
                "POSSIBLE FALL"
            )

            fall_candidate_started = now

            fall_horizontal_since = (
                now
                if horizontal
                else None
            )

            angle_text = (
                f"{angle:.1f}"
                if angle is not None
                else "NA"
            )

            send(
                "FALL_POSSIBLE|"
                f"{angle_text}|"
                f"{box_ratio:.2f}|"
                f"{confidence:.2f}|"
                f"{angle_drop:.1f}|"
                f"{vertical_drop:.2f}"
            )


    # --------------------------------------------------------
    # POSSIBLE FALL
    # --------------------------------------------------------

    elif (
        fall_state
        ==
        "POSSIBLE FALL"
    ):

        recovered_upright = (
            angle is not None
            and
            angle
            >=
            FALL_RECOVERY_ANGLE
            and
            box_ratio < 1.0
        )

        if recovered_upright:

            fall_reset_normal()

            send(
                "FALL_CANCELLED|recovered"
            )

        else:

            # Candidate entry is strict, but once the
            # candidate exists use a relaxed hold angle.
            # This prevents normal pose-estimation jitter
            # from resetting the confirmation timer.
            hold_horizontal = (
                fall_is_horizontal_hold(
                    angle,
                    box_ratio
                )
            )

            if hold_horizontal:

                if (
                    fall_horizontal_since
                    is None
                ):

                    fall_horizontal_since = now

            else:

                fall_horizontal_since = None

            horizontal_duration = (
                now
                -
                fall_horizontal_since
                if (
                    fall_horizontal_since
                    is not None
                )
                else 0.0
            )

            if (
                horizontal_duration
                >=
                FALL_HORIZONTAL_CONFIRM_SECONDS
                and
                still
            ):

                fall_state = (
                    "FALL CONFIRMED"
                )

                fall_recovery_since = None

                angle_text = (
                    f"{angle:.1f}"
                    if angle is not None
                    else "NA"
                )

                timestamp = (
                    datetime.now()
                    .isoformat(
                        timespec="seconds"
                    )
                )

                fall_log_confirmed(
                    angle,
                    box_ratio,
                    confidence
                )

                send(
                    "FALL_CONFIRMED|"
                    f"{timestamp}|"
                    f"{angle_text}|"
                    f"{box_ratio:.2f}|"
                    f"{confidence:.2f}"
                )

            elif (
                fall_candidate_started
                is not None
                and
                now
                -
                fall_candidate_started
                >=
                FALL_CANDIDATE_TIMEOUT
            ):

                fall_reset_normal()

                angle_text = (
                    f"{angle:.1f}"
                    if angle is not None
                    else "NA"
                )

                spread_text = (
                    f"{spread:.1f}"
                    if spread is not None
                    else "NA"
                )

                send(
                    "FALL_CANCELLED|timeout|"
                    f"angle={angle_text}|"
                    f"box={box_ratio:.2f}|"
                    f"hold={int(bool(hold_horizontal))}|"
                    f"horizontal_s={horizontal_duration:.2f}|"
                    f"still={int(bool(still))}|"
                    f"spread={spread_text}"
                )


    # --------------------------------------------------------
    # FALL CONFIRMED
    # --------------------------------------------------------

    elif (
        fall_state
        ==
        "FALL CONFIRMED"
    ):

        recovered = (
            angle is not None
            and
            angle
            >=
            FALL_RECOVERY_ANGLE
            and
            box_ratio < 1.0
        )

        if recovered:

            if (
                fall_recovery_since
                is None
            ):

                fall_recovery_since = now

            elif (
                now
                -
                fall_recovery_since
                >=
                FALL_RECOVERY_SECONDS
            ):

                fall_reset_normal()

                fall_angle_history.clear()
                fall_center_history.clear()
                fall_box_y_history.clear()

                send(
                    "FALL_RECOVERED"
                )

        else:

            fall_recovery_since = None


# ============================================================
# PERSON LOSS
# ============================================================

def fall_handle_missing_person(
    now
):

    global fall_last_person_seen

    if (
        fall_state == "NORMAL"
        and
        fall_last_person_seen > 0
        and
        now
        -
        fall_last_person_seen
        >
        2.0
    ):

        fall_angle_history.clear()
        fall_center_history.clear()
        fall_box_y_history.clear()

    elif (
        fall_state
        ==
        "POSSIBLE FALL"
        and
        fall_candidate_started
        is not None
        and
        now
        -
        fall_candidate_started
        >=
        FALL_CANDIDATE_TIMEOUT
    ):

        fall_reset_normal()

        send(
            "FALL_CANCELLED|pose_lost"
        )


# ============================================================
# PROCESS ONE SHARED CAMERA FRAME
# ============================================================

def process_fall_frame(
    shared_frame,
    now
):

    global fall_last_person_seen

    if fall_detector is None:
        return

    # Preserve face recognition at 1280x960,
    # but run the already calibrated fall
    # pipeline on a 640x480 branch.
    frame = cv2.resize(
        shared_frame,
        (
            FALL_FRAME_WIDTH,
            FALL_FRAME_HEIGHT
        ),
        interpolation=cv2.INTER_AREA
    )

    h, w = frame.shape[:2]

    (
        tensor,
        scale,
        pad_x,
        pad_y
    ) = fall_letterbox(
        frame
    )

    output = fall_detector.infer(
        tensor
    )

    detections = fall_decode_pose(
        output,
        scale,
        pad_x,
        pad_y,
        w,
        h
    )

    if not detections:

        fall_handle_missing_person(
            now
        )

        return

    # Elderly-care demo currently monitors
    # one primary subject.
    person = max(
        detections,
        key=lambda d: (
            max(
                0.0,
                d["box"][2]
                -
                d["box"][0]
            )
            *
            max(
                0.0,
                d["box"][3]
                -
                d["box"][1]
            )
        )
    )

    fall_last_person_seen = now

    box = person["box"]

    keypoints = person[
        "keypoints"
    ]

    confidence = person[
        "score"
    ]

    angle = fall_body_angle(
        keypoints
    )

    centroid = (
        fall_motion_centroid(
            keypoints,
            box
        )
    )

    fall_update_state(
        now,
        angle,
        centroid,
        box,
        h,
        confidence
    )


# ============================================================
# LOAD FALL ENGINE
# ============================================================

fall_detector = None

fall_runtime_error_reported = False

try:

    fall_detector = (
        FallTensorRTPose(
            FALL_ENGINE_PATH
        )
    )

    fall_ensure_log()

except Exception as e:

    send(
        f"ERROR|fall|{e}"
    )

    fall_detector = None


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

identity_history = deque(
    maxlen=HISTORY_SIZE
)

current_known_user_id = None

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


def switch_known(now, user_id):
    global current_state
    global last_known_report
    global known_lost_since
    global current_known_user_id

    profile = PROFILE_BY_ID.get(
        user_id
    )

    if profile is None:
        return

    current_known_user_id = user_id

    current_state = "KNOWN"
    known_lost_since = None
    clear_candidate()

    send(
        f"KNOWN|{profile['user_id']}|"
        f"{profile['name']}|"
        f"{profile['role']}"
    )

    last_known_report = now


def switch_unknown():
    global current_state
    global known_lost_since
    global current_known_user_id

    current_state = "UNKNOWN"
    current_known_user_id = None
    known_lost_since = None
    clear_candidate()

    send("UNKNOWN")


def switch_clear():
    global current_state
    global no_face_since
    global known_lost_since
    global current_known_user_id

    current_state = "CLEAR"
    current_known_user_id = None

    score_history.clear()
    identity_history.clear()

    no_face_since = None
    known_lost_since = None

    clear_candidate()

    send("CLEAR")


if fall_detector is not None:
    send("FALL_READY")

send("READY")


try:

    while True:

        ok, frame = camera.read()

        if not ok:
            time.sleep(0.03)
            continue

        now = time.time()

        # -----------------------------------------------------
        # Shared-frame fall processing.
        # This runs BEFORE face-specific continue statements,
        # therefore every camera frame remains available to
        # the safety pipeline.
        # -----------------------------------------------------

        if fall_detector is not None:

            try:

                process_fall_frame(
                    frame,
                    now
                )

            except Exception as e:

                if not fall_runtime_error_reported:

                    send(
                        f"ERROR|fall_runtime|{e}"
                    )

                    fall_runtime_error_reported = True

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

            (
                matched_profile,
                normal_top3
            ) = best_profile_match(
                feature
            )

            if matched_profile is None:
                continue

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

                    (
                        enhanced_profile,
                        enhanced_top3
                    ) = best_profile_match(
                        enhanced_feature
                    )

                    # Never make the good-light/original
                    # result worse. Use enhancement only
                    # when it actually improves similarity.
                    if (
                        enhanced_profile is not None
                        and
                        enhanced_top3 > top3_score
                    ):

                        top3_score = enhanced_top3
                        matched_profile = (
                            enhanced_profile
                        )

        except Exception:
            continue

        matched_user_id = (
            matched_profile["user_id"]
        )

        score_history.append(
            top3_score
        )

        identity_history.append(
            matched_user_id
        )

        if len(score_history) < MIN_HISTORY:
            continue

        stable_user_id = max(
            identity_history,
            key=lambda user_id:
                identity_history.count(
                    user_id
                )
        )

        stable_scores = [
            score
            for score, user_id
            in zip(
                score_history,
                identity_history
            )
            if user_id == stable_user_id
        ]

        # Require the same identity to dominate at least
        # MIN_HISTORY observations. This prevents scores from
        # different registered people being mixed together.
        if len(stable_scores) < MIN_HISTORY:
            continue

        stable_score = float(
            statistics.median(
                stable_scores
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

            if (
                stable_user_id
                ==
                current_known_user_id
                and
                stable_score
                >=
                KNOWN_HOLD
            ):

                known_lost_since = None

                if (
                    now - last_known_report
                    >= KNOWN_HEARTBEAT_SECONDS
                ):

                    profile = PROFILE_BY_ID.get(
                        current_known_user_id
                    )

                    if profile is not None:

                        send(
                            f"KNOWN|"
                            f"{profile['user_id']}|"
                            f"{profile['name']}|"
                            f"{profile['role']}"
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
                (
                    "KNOWN",
                    stable_user_id
                ),
                now
            )

            if (
                candidate_started is not None
                and
                now - candidate_started
                >= KNOWN_STABLE_SECONDS
            ):
                switch_known(
                    now,
                    stable_user_id
                )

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

    if fall_detector is not None:

        try:
            fall_detector.close()

        except Exception:
            pass

    send("STOPPED")
