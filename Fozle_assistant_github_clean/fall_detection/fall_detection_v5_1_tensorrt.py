import ctypes
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt


# ============================================================
# CONFIG
# ============================================================

BASE = Path(__file__).resolve().parent

ENGINE_PATH = BASE / "yolo11n-pose_fp16.engine"

INPUT_SIZE = 416
CONF_THRESHOLD = 0.30
KEYPOINT_THRESHOLD = 0.40
NMS_THRESHOLD = 0.45

CAMERA_INDEX = 0


# ============================================================
# CUDA RUNTIME THROUGH CTYPES
# No pycuda / cuda-python required.
# ============================================================

def load_cudart():

    errors = []

    for name in [
        "libcudart.so.12",
        "libcudart.so"
    ]:

        try:
            return ctypes.CDLL(name)

        except OSError as e:
            errors.append(
                f"{name}: {e}"
            )

    raise RuntimeError(
        "Could not load CUDA runtime:\n"
        + "\n".join(errors)
    )


cudart = load_cudart()


cudart.cudaMalloc.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t
]

cudart.cudaMalloc.restype = ctypes.c_int


cudart.cudaFree.argtypes = [
    ctypes.c_void_p
]

cudart.cudaFree.restype = ctypes.c_int


cudart.cudaMemcpyAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_void_p
]

cudart.cudaMemcpyAsync.restype = ctypes.c_int


cudart.cudaStreamCreate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p)
]

cudart.cudaStreamCreate.restype = ctypes.c_int


cudart.cudaStreamSynchronize.argtypes = [
    ctypes.c_void_p
]

cudart.cudaStreamSynchronize.restype = ctypes.c_int


cudart.cudaStreamDestroy.argtypes = [
    ctypes.c_void_p
]

cudart.cudaStreamDestroy.restype = ctypes.c_int


CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2


def cuda_check(code, name):

    if code != 0:
        raise RuntimeError(
            f"{name} failed with CUDA code {code}"
        )


# ============================================================
# LETTERBOX
# ============================================================

def letterbox(frame):

    h, w = frame.shape[:2]

    scale = min(
        INPUT_SIZE / w,
        INPUT_SIZE / h
    )

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    pad_x = (
        INPUT_SIZE - new_w
    ) / 2.0

    pad_y = (
        INPUT_SIZE - new_h
    ) / 2.0

    left = int(round(pad_x - 0.1))
    right = int(round(pad_x + 0.1))

    top = int(round(pad_y - 0.1))
    bottom = int(round(pad_y + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    tensor = (
        rgb.astype(np.float32)
        / 255.0
    )

    tensor = tensor.transpose(
        2, 0, 1
    )

    tensor = np.expand_dims(
        tensor,
        axis=0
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
# NUMPY NMS
# ============================================================

def nms_xyxy(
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

    order = scores.argsort()[::-1]

    keep = []

    while order.size > 0:

        i = int(order[0])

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

        inter_w = np.maximum(
            0.0,
            xx2 - xx1
        )

        inter_h = np.maximum(
            0.0,
            yy2 - yy1
        )

        intersection = (
            inter_w * inter_h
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
            iou <= iou_threshold
        ]

    return keep


# ============================================================
# TENSORRT RUNTIME
# ============================================================

class TensorRTPose:

    def __init__(self, engine_path):

        logger = trt.Logger(
            trt.Logger.WARNING
        )

        with open(
            engine_path,
            "rb"
        ) as f:
            engine_data = f.read()

        self.runtime = trt.Runtime(
            logger
        )

        self.engine = (
            self.runtime
            .deserialize_cuda_engine(
                engine_data
            )
        )

        if self.engine is None:
            raise RuntimeError(
                "TensorRT engine load failed."
            )

        self.context = (
            self.engine
            .create_execution_context()
        )

        if self.context is None:
            raise RuntimeError(
                "TensorRT execution context failed."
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

        print(
            "TensorRT input :",
            self.input_shape
        )

        print(
            "TensorRT output:",
            self.output_shape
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

        cuda_check(
            cudart.cudaMalloc(
                ctypes.byref(
                    self.device_input
                ),
                self.host_input.nbytes
            ),
            "cudaMalloc input"
        )

        cuda_check(
            cudart.cudaMalloc(
                ctypes.byref(
                    self.device_output
                ),
                self.host_output.nbytes
            ),
            "cudaMalloc output"
        )

        cuda_check(
            cudart.cudaStreamCreate(
                ctypes.byref(
                    self.stream
                )
            ),
            "cudaStreamCreate"
        )

        if not self.context.set_tensor_address(
            self.input_name,
            int(self.device_input.value)
        ):
            raise RuntimeError(
                "Could not bind input tensor."
            )

        if not self.context.set_tensor_address(
            self.output_name,
            int(self.device_output.value)
        ):
            raise RuntimeError(
                "Could not bind output tensor."
            )

    def infer(self, tensor):

        np.copyto(
            self.host_input,
            tensor
        )

        start = time.perf_counter()

        cuda_check(
            cudart.cudaMemcpyAsync(
                self.device_input,
                ctypes.c_void_p(
                    self.host_input.ctypes.data
                ),
                self.host_input.nbytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                self.stream
            ),
            "H2D"
        )

        ok = self.context.execute_async_v3(
            self.stream.value
        )

        if not ok:
            raise RuntimeError(
                "TensorRT inference failed."
            )

        cuda_check(
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(
                    self.host_output.ctypes.data
                ),
                self.device_output,
                self.host_output.nbytes,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream
            ),
            "D2H"
        )

        cuda_check(
            cudart.cudaStreamSynchronize(
                self.stream
            ),
            "cudaStreamSynchronize"
        )

        elapsed_ms = (
            time.perf_counter()
            -
            start
        ) * 1000.0

        return (
            self.host_output.copy(),
            elapsed_ms
        )

    def close(self):

        if self.device_input.value:
            cudart.cudaFree(
                self.device_input
            )

        if self.device_output.value:
            cudart.cudaFree(
                self.device_output
            )

        if self.stream.value:
            cudart.cudaStreamDestroy(
                self.stream
            )


# ============================================================
# YOLO11 POSE DECODE
# output = [1, 56, 3549]
#
# 0:4   = cx, cy, width, height
# 4     = person confidence
# 5:56  = 17 * (x, y, confidence)
# ============================================================

def decode_pose(
    output,
    scale,
    pad_x,
    pad_y,
    frame_width,
    frame_height
):

    prediction = output[0].T

    scores = prediction[:, 4]

    mask = (
        scores >= CONF_THRESHOLD
    )

    prediction = prediction[mask]
    scores = scores[mask]

    if len(prediction) == 0:
        return []

    # Limit NMS workload to strongest candidates.
    if len(scores) > 300:

        indexes = np.argsort(
            scores
        )[-300:]

        prediction = prediction[
            indexes
        ]

        scores = scores[
            indexes
        ]

    xywh = prediction[:, 0:4]

    cx = xywh[:, 0]
    cy = xywh[:, 1]
    bw = xywh[:, 2]
    bh = xywh[:, 3]

    boxes = np.column_stack([
        cx - bw / 2.0,
        cy - bh / 2.0,
        cx + bw / 2.0,
        cy + bh / 2.0
    ])

    keep = nms_xyxy(
        boxes,
        scores,
        NMS_THRESHOLD
    )

    detections = []

    for i in keep:

        box = boxes[i].copy()

        # Undo letterbox.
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
            prediction[i, 5:56]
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

        detections.append({
            "box": box,
            "score": float(
                scores[i]
            ),
            "keypoints": keypoints
        })

    return detections


# ============================================================
# BODY ANGLE
# ============================================================

def midpoint(
    keypoints,
    indices
):

    points = []

    for idx in indices:

        x, y, conf = keypoints[idx]

        if conf >= KEYPOINT_THRESHOLD:
            points.append(
                (x, y)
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


def get_body_angle(keypoints):

    shoulder = midpoint(
        keypoints,
        [5, 6]
    )

    hip = midpoint(
        keypoints,
        [11, 12]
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

    # 90 degrees = upright
    # 0 degrees = horizontal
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



# ============================================================
# PROFESSIONAL TEMPORAL FALL STATE MACHINE
#
# Dynamic event first:
#   rapid angular collapse OR rapid downward movement
#
# Then confirmation:
#   horizontal posture + sustained duration + stillness
#
# This prevents ordinary sitting, bending or lying down
# from immediately becoming a fall event.
# ============================================================

import csv
from collections import deque
from datetime import datetime


UPRIGHT_ANGLE = 60.0
HORIZONTAL_ANGLE = 35.0

HORIZONTAL_BOX_RATIO = 1.15

RAPID_ANGLE_DROP = 35.0
RAPID_WINDOW = 1.0

VERTICAL_DROP_THRESHOLD = 0.12

HORIZONTAL_CONFIRM_SECONDS = 2.0

STILLNESS_SECONDS = 1.5
STILLNESS_PIXELS = 35.0

CANDIDATE_TIMEOUT = 5.0

RECOVERY_ANGLE = 65.0
RECOVERY_SECONDS = 2.0

HISTORY_SECONDS = 4.0


angle_history = deque()
center_history = deque()
box_y_history = deque()

fall_state = "NORMAL"

candidate_started = None
horizontal_since = None
recovery_since = None

last_person_seen = 0.0
last_status_print = 0.0


OUTPUT_DIR = BASE / "outputs"
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVENT_LOG = (
    OUTPUT_DIR
    /
    "fall_events_v5.csv"
)


def ensure_event_log():

    if EVENT_LOG.exists():
        return

    with open(
        EVENT_LOG,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "timestamp",
            "event",
            "angle",
            "box_ratio",
            "confidence"
        ])


def log_confirmed_fall(
    angle,
    box_ratio,
    confidence
):

    ensure_event_log()

    with open(
        EVENT_LOG,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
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
        ])


def prune_history(now):

    while (
        angle_history
        and
        now - angle_history[0][0]
        > HISTORY_SECONDS
    ):
        angle_history.popleft()

    while (
        center_history
        and
        now - center_history[0][0]
        > HISTORY_SECONDS
    ):
        center_history.popleft()

    while (
        box_y_history
        and
        now - box_y_history[0][0]
        > HISTORY_SECONDS
    ):
        box_y_history.popleft()


def motion_centroid(
    keypoints,
    box
):

    shoulder = midpoint(
        keypoints,
        [5, 6]
    )

    hip = midpoint(
        keypoints,
        [11, 12]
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
                / 2.0
            ),
            float(
                (
                    shoulder[1]
                    +
                    hip[1]
                )
                / 2.0
            )
        )

    # Safe fallback if pose keypoints disappear.
    x1, y1, x2, y2 = box

    return (
        float(
            (x1 + x2) / 2.0
        ),
        float(
            (y1 + y2) / 2.0
        )
    )


def is_horizontal(
    angle,
    box_ratio
):

    angle_horizontal = (
        angle is not None
        and
        angle <= HORIZONTAL_ANGLE
    )

    box_horizontal = (
        box_ratio
        >= HORIZONTAL_BOX_RATIO
    )

    return (
        angle_horizontal
        or
        box_horizontal
    )


def get_stillness(now):

    recent = [
        item
        for item in center_history
        if (
            now - item[0]
            <= STILLNESS_SECONDS
        )
    ]

    if len(recent) < 4:
        return False, None

    coverage = (
        recent[-1][0]
        -
        recent[0][0]
    )

    if coverage < (
        STILLNESS_SECONDS
        * 0.75
    ):
        return False, None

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
        spread <= STILLNESS_PIXELS,
        spread
    )


def detect_dynamic_event(
    now,
    angle,
    center_y_normalized,
    horizontal
):

    """
    Conservative multi-cue fall trigger.

    A normal bend, sit or sideways movement should
    not create a fall candidate from a single cue.

    Candidate requires either:

    1. rapid torso collapse + supporting evidence
       from horizontal posture or downward movement

    OR

    2. strong downward movement while already
       horizontal.
    """

    recent_angles = [
        old_angle
        for timestamp, old_angle
        in angle_history
        if (
            now - timestamp
            <= RAPID_WINDOW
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
            >= UPRIGHT_ANGLE
            and
            angle
            <= 30.0
            and
            angle_drop
            >= RAPID_ANGLE_DROP
        )

    recent_y = [
        old_y
        for timestamp, old_y
        in box_y_history
        if (
            now - timestamp
            <= RAPID_WINDOW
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
        >= 0.08
    )

    strong_downward = (
        vertical_drop
        >= VERTICAL_DROP_THRESHOLD
    )

    # Multi-signal fusion.
    #
    # A rapid torso collapse by itself is not enough.
    # A downward motion by itself is also not enough.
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


def reset_to_normal():

    global fall_state
    global candidate_started
    global horizontal_since
    global recovery_since

    fall_state = "NORMAL"

    candidate_started = None
    horizontal_since = None
    recovery_since = None


def update_fall_state(
    now,
    angle,
    centroid,
    box,
    frame_height,
    confidence
):

    global fall_state
    global candidate_started
    global horizontal_since
    global recovery_since

    x1, y1, x2, y2 = box

    box_width = max(
        float(x2 - x1),
        1.0
    )

    box_height = max(
        float(y2 - y1),
        1.0
    )

    box_ratio = (
        box_width
        /
        box_height
    )

    box_center_y = (
        (y1 + y2)
        /
        2.0
    )

    center_y_normalized = (
        box_center_y
        /
        max(
            frame_height,
            1
        )
    )

    horizontal = is_horizontal(
        angle,
        box_ratio
    )

    dynamic, angle_drop, vertical_drop = \
        detect_dynamic_event(
            now,
            angle,
            center_y_normalized,
            horizontal
        )

    # Add current sample AFTER dynamic comparison.
    if angle is not None:

        angle_history.append(
            (
                now,
                angle
            )
        )

    center_history.append(
        (
            now,
            centroid[0],
            centroid[1]
        )
    )

    box_y_history.append(
        (
            now,
            center_y_normalized
        )
    )

    prune_history(now)

    still, spread = get_stillness(
        now
    )

    # ======================================
    # NORMAL
    # ======================================

    if fall_state == "NORMAL":

        if dynamic:

            fall_state = "POSSIBLE FALL"

            candidate_started = now

            horizontal_since = (
                now
                if horizontal
                else None
            )

            print("")
            print(
                "[FallV5] POSSIBLE FALL"
            )
            print(
                f" angle_drop={angle_drop:.1f}"
                f" | vertical_drop={vertical_drop:.2f}"
                f" | ratio={box_ratio:.2f}"
            )

    # ======================================
    # POSSIBLE FALL
    # ======================================

    elif fall_state == "POSSIBLE FALL":

        recovered_upright = (
            angle is not None
            and
            angle >= RECOVERY_ANGLE
            and
            box_ratio < 1.0
        )

        if recovered_upright:

            print(
                "[FallV5] Candidate cancelled - "
                "person recovered upright."
            )

            reset_to_normal()

        else:

            if horizontal:

                if horizontal_since is None:
                    horizontal_since = now

            else:

                horizontal_since = None

            horizontal_duration = (
                now - horizontal_since
                if horizontal_since is not None
                else 0.0
            )

            if (
                horizontal_duration
                >= HORIZONTAL_CONFIRM_SECONDS
                and
                still
            ):

                fall_state = "FALL CONFIRMED"

                recovery_since = None

                print("\a", end="")

                print("")
                print(
                    "===================================="
                )
                print(
                    " FALL CONFIRMED"
                )
                print(
                    "===================================="
                )

                print(
                    "Angle:",
                    (
                        f"{angle:.1f} deg"
                        if angle is not None
                        else "NA"
                    )
                )

                print(
                    f"Box ratio: {box_ratio:.2f}"
                )

                print(
                    "Stillness:",
                    (
                        f"{spread:.1f} px"
                        if spread is not None
                        else "NA"
                    )
                )

                print(
                    f"Confidence: {confidence:.2f}"
                )

                print(
                    "===================================="
                )
                print("")

                log_confirmed_fall(
                    angle,
                    box_ratio,
                    confidence
                )

            elif (
                candidate_started is not None
                and
                now - candidate_started
                >= CANDIDATE_TIMEOUT
            ):

                print(
                    "[FallV5] Candidate timed out."
                )

                reset_to_normal()

    # ======================================
    # FALL CONFIRMED
    #
    # Do NOT automatically re-arm while the
    # person remains on the floor.
    # ======================================

    elif fall_state == "FALL CONFIRMED":

        recovered = (
            angle is not None
            and
            angle >= RECOVERY_ANGLE
            and
            box_ratio < 1.0
        )

        if recovered:

            if recovery_since is None:
                recovery_since = now

            elif (
                now - recovery_since
                >= RECOVERY_SECONDS
            ):

                print(
                    "[FallV5] Recovery confirmed. "
                    "System re-armed."
                )

                reset_to_normal()

                angle_history.clear()
                center_history.clear()
                box_y_history.clear()

        else:

            recovery_since = None

    return {
        "state": fall_state,
        "horizontal": horizontal,
        "box_ratio": box_ratio,
        "still": still,
        "spread": spread,
        "angle_drop": angle_drop,
        "vertical_drop": vertical_drop
    }


def handle_missing_person(now):

    global last_person_seen

    if (
        fall_state == "NORMAL"
        and
        last_person_seen > 0
        and
        now - last_person_seen
        > 2.0
    ):

        angle_history.clear()
        center_history.clear()
        box_y_history.clear()

    elif (
        fall_state == "POSSIBLE FALL"
        and
        candidate_started is not None
        and
        now - candidate_started
        >= CANDIDATE_TIMEOUT
    ):

        print(
            "[FallV5] Candidate timed out "
            "during pose loss."
        )

        reset_to_normal()


# ============================================================
# MAIN
# ============================================================

if not ENGINE_PATH.exists():

    raise FileNotFoundError(
        ENGINE_PATH
    )


ensure_event_log()


print(
    "Loading Fozle TensorRT fall detector..."
)

pose = TensorRTPose(
    ENGINE_PATH
)


cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_V4L2
)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(
        *"MJPG"
    )
)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)

cap.set(
    cv2.CAP_PROP_FPS,
    30
)

cap.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1
)


if not cap.isOpened():

    pose.close()

    raise RuntimeError(
        "Could not open webcam."
    )


print("")
print("==========================================")
print(" Fozle Fall Detection V5 - TensorRT")
print("==========================================")
print("Pose      : YOLO11n-Pose")
print("Runtime   : TensorRT FP16")
print("Torch     : NOT USED")
print("Processing: Local only")
print("")
print("State machine:")
print(
    " NORMAL -> POSSIBLE FALL -> FALL CONFIRMED"
)
print("")
print(
    "Do NOT intentionally fall for testing."
)
print("Press Q to exit.")
print("==========================================")
print("")


previous_time = time.time()


try:

    while True:

        ok, frame = cap.read()

        if not ok:
            continue

        now = time.time()

        h, w = frame.shape[:2]

        tensor, scale, pad_x, pad_y = \
            letterbox(
                frame
            )

        output, inference_ms = \
            pose.infer(
                tensor
            )

        detections = decode_pose(
            output,
            scale,
            pad_x,
            pad_y,
            w,
            h
        )

        angle = None
        confidence = 0.0
        ratio = None
        spread = None
        still = False

        if detections:

            # Single monitored subject:
            # select largest visible person.
            person = max(
                detections,
                key=lambda d: (
                    max(
                        0,
                        d["box"][2]
                        -
                        d["box"][0]
                    )
                    *
                    max(
                        0,
                        d["box"][3]
                        -
                        d["box"][1]
                    )
                )
            )

            last_person_seen = now

            box = person["box"]

            confidence = person["score"]

            keypoints = person[
                "keypoints"
            ]

            angle = get_body_angle(
                keypoints
            )

            centroid = motion_centroid(
                keypoints,
                box
            )

            status = update_fall_state(
                now,
                angle,
                centroid,
                box,
                h,
                confidence
            )

            ratio = status[
                "box_ratio"
            ]

            still = status[
                "still"
            ]

            spread = status[
                "spread"
            ]

            x1, y1, x2, y2 = (
                box.astype(int)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2
            )

            for x, y, kconf in keypoints:

                if (
                    kconf
                    >= KEYPOINT_THRESHOLD
                ):

                    cv2.circle(
                        frame,
                        (
                            int(x),
                            int(y)
                        ),
                        3,
                        (255, 255, 255),
                        -1
                    )

        else:

            handle_missing_person(
                now
            )

        dt = (
            now - previous_time
        )

        previous_time = now

        fps = (
            1.0 / dt
            if dt > 0
            else 0.0
        )

        angle_text = (
            f"{angle:.1f}"
            if angle is not None
            else "NA"
        )

        ratio_text = (
            f"{ratio:.2f}"
            if ratio is not None
            else "NA"
        )

        spread_text = (
            f"{spread:.1f}"
            if spread is not None
            else "NA"
        )

        cv2.putText(
            frame,
            f"STATE: {fall_state}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Angle: {angle_text}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Box ratio: {ratio_text}",
            (10, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Still: {still} ({spread_text}px)",
            (10, 109),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"TRT: {inference_ms:.1f}ms",
            (10, 136),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 163),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255,255,255),
            2
        )

        if (
            now - last_status_print
            >= 1.0
        ):

            print(
                "[FallV5] "
                f"state={fall_state} | "
                f"angle={angle_text} | "
                f"ratio={ratio_text} | "
                f"still={still} | "
                f"conf={confidence:.2f} | "
                f"infer={inference_ms:.1f}ms | "
                f"fps={fps:.1f}"
            )

            last_status_print = now

        cv2.imshow(
            "Fozle Fall Detection V5",
            frame
        )

        key = (
            cv2.waitKey(1)
            &
            0xFF
        )

        if key == ord("q"):
            break


except KeyboardInterrupt:
    pass


finally:

    cap.release()

    cv2.destroyAllWindows()

    pose.close()


print("")
print(
    "Fall Detection V5 stopped safely."
)
print(
    f"Event log: {EVENT_LOG}"
)
