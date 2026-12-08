#!/usr/bin/env python3

import json
import re
import sys
from datetime import datetime

from ovos_date_parser import extract_datetime


WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def normalize_asr(text):

    s = str(text).lower().strip()

    # Normalize AM / PM variants.
    s = re.sub(
        r"\ba\s*\.?\s*m\s*\.?",
        "am",
        s
    )

    s = re.sub(
        r"\bp\s*\.?\s*m\s*\.?",
        "pm",
        s
    )

    # 10.30 pm / 10,30 pm -> 10:30 pm
    s = re.sub(
        r"\b(\d{1,2})[.,](\d{2})\s*(am|pm)\b",
        r"\1:\2 \3",
        s
    )

    # Common Whisper-style:
    # "to the 10th, 30 pm"
    # -> "at 10:30 pm"
    s = re.sub(
        r"\b(?:to\s+the|at\s+the)\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?"
        r"[\s,]+(\d{2})\s*(am|pm)\b",
        r"at \1:\2 \3",
        s
    )

    s = re.sub(
        r"\s+",
        " ",
        s
    ).strip()

    return s


def detect_recurrence(text):

    clean = text.lower()

    if re.search(
        r"\b(every day|everyday|daily)\b",
        clean
    ):

        return {
            "weekdays": "0,1,2,3,4,5,6",
            "spoken": "every day",
            "matched": True
        }

    if re.search(
        r"\bevery weekdays?\b",
        clean
    ):

        return {
            "weekdays": "0,1,2,3,4",
            "spoken": "every weekday",
            "matched": True
        }

    if re.search(
        r"\bevery weekends?\b",
        clean
    ):

        return {
            "weekdays": "5,6",
            "spoken": "every weekend",
            "matched": True
        }

    if "every " in clean:

        found = []

        for name, number in WEEKDAYS.items():

            if re.search(
                rf"\b{name}\b",
                clean
            ):

                found.append(
                    (
                        number,
                        name
                    )
                )

        if found:

            found = sorted(
                set(found)
            )

            weekday_string = ",".join(
                str(number)
                for number, _
                in found
            )

            names = [
                name.capitalize()
                for _, name
                in found
            ]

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

            return {
                "weekdays": weekday_string,
                "spoken": spoken,
                "matched": True
            }

    return {
        "weekdays": None,
        "spoken": None,
        "matched": False
    }


def has_explicit_date(text):

    return bool(
        re.search(
            r"\b("
            r"today|tomorrow|"
            r"monday|tuesday|wednesday|"
            r"thursday|friday|saturday|sunday|"
            r"next\s+\w+|"
            r"\d{4}-\d{2}-\d{2}"
            r")\b",
            text,
            flags=re.IGNORECASE
        )
    )


def has_explicit_time(text):

    clean = text.lower()

    if re.search(
        r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b",
        clean
    ):
        return True

    if re.search(
        r"\b\d{1,2}\s*(?:am|pm)\b",
        clean
    ):
        return True

    if (
        "noon" in clean
        or
        "midnight" in clean
    ):
        return True

    return False


def remove_recurrence_from_leftover(
    leftover
):

    s = leftover

    s = re.sub(
        r"\b(every day|everyday|daily)\b",
        "",
        s,
        flags=re.IGNORECASE
    )

    s = re.sub(
        r"\bevery weekdays?\b",
        "",
        s,
        flags=re.IGNORECASE
    )

    s = re.sub(
        r"\bevery weekends?\b",
        "",
        s,
        flags=re.IGNORECASE
    )

    # Remove "every Monday and Wednesday" style phrase.
    s = re.sub(
        r"\bevery\s+"
        r"(?:monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday)"
        r"(?:\s*(?:,|and)\s*"
        r"(?:monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday))*",
        "",
        s,
        flags=re.IGNORECASE
    )

    s = re.sub(
        r"\s+",
        " ",
        s
    )

    return s.strip(
        " ,.!?:;"
    )


def main():

    try:

        payload = json.load(
            sys.stdin
        )

        raw_text = payload.get(
            "text",
            ""
        )

        anchor_text = payload.get(
            "anchor"
        )

        if anchor_text:

            anchor = datetime.fromisoformat(
                anchor_text
            )

        else:

            anchor = datetime.now()

        normalized = normalize_asr(
            raw_text
        )

        recurrence = (
            detect_recurrence(
                normalized
            )
        )

        result = extract_datetime(
            normalized,
            "en",
            anchorDate=anchor
        )

        parsed_datetime = None
        leftover = normalized

        if result:

            parsed_datetime = result[0]
            leftover = result[1]

        leftover = (
            remove_recurrence_from_leftover(
                leftover
            )
        )

        # Clean harmless conversational words.
        leftover = re.sub(
            r"^(only\s+)",
            "",
            leftover,
            flags=re.IGNORECASE
        )

        leftover = re.sub(
            r"\s+please$",
            "",
            leftover,
            flags=re.IGNORECASE
        )

        leftover = leftover.strip(
            " ,.!?:;"
        )

        output = {
            "ok": True,
            "normalized": normalized,
            "datetime": (
                parsed_datetime.isoformat(
                    timespec="minutes"
                )
                if parsed_datetime
                else None
            ),
            "leftover": leftover,
            "has_date": has_explicit_date(
                normalized
            ),
            "has_time": has_explicit_time(
                normalized
            ),
            "recurrence": recurrence,
        }

        print(
            json.dumps(
                output
            )
        )

    except Exception as e:

        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"{type(e).__name__}: {e}"
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
