#!/usr/bin/env python3

import cv2
import json
import numpy as np
import os
import re
import sys
import time


BASE = os.path.expanduser(
    "~/fozle_project/vision"
)

PROFILE_DIR = os.path.join(
    BASE,
    "profiles_v2"
)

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


# Match the current working recognition quality policy.
MIN_FACE_SIZE = 95
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 225
MIN_BLUR = 45.0
MIN_DETECTION_SCORE = 0.80

TARGET_SAMPLES = 7
CAPTURE_INTERVAL = 0.60
ENROLL_TIMEOUT = 90.0


def send(message):
    print(
        message,
        flush=True
    )


def safe_name(name):

    name = re.sub(
        r"\s+",
        " ",
        str(name)
    ).strip()

    name = name.replace(
        "|",
        " "
    )

    return name[:60]


def existing_profiles():

    result = []

    if not os.path.isdir(
        PROFILE_DIR
    ):
        return result

    for filename in sorted(
        os.listdir(
            PROFILE_DIR
        )
    ):

        if not filename.endswith(
            ".json"
        ):
            continue

        path = os.path.join(
            PROFILE_DIR,
            filename
        )

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as f:

                meta = json.load(f)

            result.append(
                meta
            )

        except Exception:
            continue

    return result


def next_user_id():

    highest = 1

    for meta in existing_profiles():

        user_id = str(
            meta.get(
                "user_id",
                ""
            )
        )

        match = re.search(
            r"(\d+)$",
            user_id
        )

        if match:

            highest = max(
                highest,
                int(
                    match.group(1)
                )
            )

    return (
        f"user_{highest + 1:03d}"
    )


def name_already_exists(name):

    target = name.casefold()

    for meta in existing_profiles():

        if (
            str(
                meta.get(
                    "name",
                    ""
                )
            ).casefold()
            ==
            target
        ):

            return meta

    return None


def main():

    if len(sys.argv) < 2:

        send(
            "ERROR|missing_name"
        )

        return 2


    name = safe_name(
        sys.argv[1]
    )

    if not name:

        send(
            "ERROR|invalid_name"
        )

        return 2


    dry_run = (
        "--dry-run"
        in
        sys.argv[2:]
    )


    # Real enrollment protects against duplicate names.
    # Dry-run intentionally skips this check because no
    # permanent biometric profile will be created.
    if not dry_run:

        existing = (
            name_already_exists(
                name
            )
        )

        if existing:

            send(
                "ALREADY_EXISTS|"
                f"{existing.get('user_id', '')}|"
                f"{existing.get('name', name)}|"
                f"{existing.get('role', 'user')}"
            )

            return 3


    os.makedirs(
        PROFILE_DIR,
        exist_ok=True
    )


    user_id = (
        "dryrun_test"
        if dry_run
        else next_user_id()
    )

    role = "user"


    try:

        detector = (
            cv2.FaceDetectorYN_create(
                YUNET_MODEL,
                "",
                (320, 320),
                0.6,
                0.3,
                5000
            )
        )

        recognizer = (
            cv2.FaceRecognizerSF_create(
                SFACE_MODEL,
                ""
            )
        )

    except Exception as e:

        send(
            f"ERROR|models|{e}"
        )

        return 4


    camera = cv2.VideoCapture(
        0,
        cv2.CAP_V4L2
    )

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(
            *"MJPG"
        )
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

        send(
            "ERROR|camera_open_failed"
        )

        return 5


    send(
        f"STARTED|{user_id}|{name}"
    )

    send(
        "INSTRUCTION|Look straight at me."
    )


    samples = []
    started = time.time()
    last_capture = 0.0
    last_instruction_stage = -1


    try:

        while (
            len(samples)
            <
            TARGET_SAMPLES
        ):

            now = time.time()

            if (
                now - started
                >
                ENROLL_TIMEOUT
            ):

                send(
                    "ERROR|enrollment_timeout"
                )

                return 6


            ok, frame = camera.read()

            if (
                not ok
                or
                frame is None
            ):

                continue


            height, width = (
                frame.shape[:2]
            )

            detector.setInputSize(
                (width, height)
            )

            _, faces = (
                detector.detect(
                    frame
                )
            )

            if (
                faces is None
                or
                len(faces) != 1
            ):

                time.sleep(
                    0.03
                )

                continue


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


            if (
                fw <= 0
                or
                fh <= 0
            ):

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


            quality_ok = (
                fw >= MIN_FACE_SIZE
                and
                fh >= MIN_FACE_SIZE
                and
                MIN_BRIGHTNESS
                <= brightness
                <= MAX_BRIGHTNESS
                and
                blur
                >= MIN_BLUR
                and
                detection_score
                >= MIN_DETECTION_SCORE
            )


            if not quality_ok:

                time.sleep(
                    0.03
                )

                continue


            if (
                now - last_capture
                <
                CAPTURE_INTERVAL
            ):

                continue


            try:

                aligned = (
                    recognizer.alignCrop(
                        frame,
                        face
                    )
                )

                feature = (
                    recognizer.feature(
                        aligned
                    )
                    .flatten()
                    .astype(
                        np.float32
                    )
                )

                norm = float(
                    np.linalg.norm(
                        feature
                    )
                )

                if norm <= 0:
                    continue

                feature /= norm

            except Exception:

                continue


            samples.append(
                feature
            )

            last_capture = now


            count = len(
                samples
            )

            send(
                f"CAPTURED|{count}|"
                f"{TARGET_SAMPLES}"
            )


            # Small pose variation improves robustness.
            if count == 2:
                stage = 1

                if (
                    stage
                    !=
                    last_instruction_stage
                ):

                    send(
                        "INSTRUCTION|Turn your head slightly to the left."
                    )

                    last_instruction_stage = stage


            elif count == 4:
                stage = 2

                if (
                    stage
                    !=
                    last_instruction_stage
                ):

                    send(
                        "INSTRUCTION|Turn your head slightly to the right."
                    )

                    last_instruction_stage = stage


            elif count == 6:
                stage = 3

                if (
                    stage
                    !=
                    last_instruction_stage
                ):

                    send(
                        "INSTRUCTION|Look straight at me again."
                    )

                    last_instruction_stage = stage


        embeddings = np.stack(
            samples,
            axis=0
        ).astype(
            np.float32
        )

        mean_embedding = (
            embeddings.mean(
                axis=0
            )
        )

        mean_norm = float(
            np.linalg.norm(
                mean_embedding
            )
        )

        if mean_norm > 0:

            mean_embedding /= (
                mean_norm
            )


        # -------------------------------------------------
        # BIOMETRIC DRY-RUN
        # -------------------------------------------------
        # Camera capture, YuNet detection and SFace embedding
        # extraction have all completed successfully.
        # Do not write any permanent biometric profile.
        if dry_run:

            send(
                "TEST_DONE|"
                f"{user_id}|"
                f"{name}|"
                f"{role}|"
                f"{embeddings.shape[0]}"
            )

            return 0


        npz_path = os.path.join(
            PROFILE_DIR,
            f"{user_id}.npz"
        )

        json_path = os.path.join(
            PROFILE_DIR,
            f"{user_id}.json"
        )


        # Write atomically.
        temp_npz = (
            npz_path + ".tmp.npz"
        )

        np.savez(
            temp_npz,
            embeddings=embeddings,
            mean_embedding=mean_embedding.astype(
                np.float32
            )
        )

        os.replace(
            temp_npz,
            npz_path
        )


        metadata = {
            "user_id": user_id,
            "name": name,
            "role": role,
            "samples": int(
                embeddings.shape[0]
            ),
            "recognition_model": "OpenCV SFace",
            "detection_model": "OpenCV YuNet",
            "raw_images_saved": False,
            "created_at": time.strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
        }


        temp_json = (
            json_path + ".tmp"
        )

        with open(
            temp_json,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2
            )

        os.replace(
            temp_json,
            json_path
        )


        send(
            "DONE|"
            f"{user_id}|"
            f"{name}|"
            f"{role}"
        )

        return 0


    finally:

        camera.release()


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
