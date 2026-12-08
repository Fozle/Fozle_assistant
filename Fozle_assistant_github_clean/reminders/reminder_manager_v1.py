#!/usr/bin/env python3

import argparse
import os
import sqlite3
import time
from datetime import datetime, timedelta


BASE_DIR = os.path.expanduser(
    "~/fozle_project/reminders"
)

DB_FILE = os.path.join(
    BASE_DIR,
    "reminders.db"
)

MEDICATION_GRACE_MINUTES = 15


# ============================================================
# DATABASE
# ============================================================

def connect_db():

    os.makedirs(
        BASE_DIR,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_FILE
    )

    conn.row_factory = sqlite3.Row

    return conn


def init_db():

    conn = connect_db()

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS medications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            instruction TEXT DEFAULT '',
            time_hhmm TEXT NOT NULL,
            weekdays TEXT NOT NULL DEFAULT '0,1,2,3,4,5,6',
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
        """
    )

    # One-time medication reminders are stored
    # separately so they never accidentally repeat
    # every week.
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
            created_at TEXT NOT NULL
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS general_reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL,
            scheduled_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fired_events (
            event_key TEXT PRIMARY KEY,
            fired_at TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()
def clean_text(text):

    return (
        str(text)
        .replace("|", "/")
        .replace("\n", " ")
        .strip()
    )


def parse_weekdays(value):

    value = value.lower().strip()

    if value in (
        "daily",
        "everyday",
        "all"
    ):

        return "0,1,2,3,4,5,6"

    result = []

    for item in value.split(","):

        item = item.strip()

        if item not in DAY_MAP:

            raise ValueError(
                f"Unknown weekday: {item}"
            )

        result.append(
            str(
                DAY_MAP[item]
            )
        )

    return ",".join(
        sorted(
            set(result)
        )
    )


def validate_time_hhmm(value):

    datetime.strptime(
        value,
        "%H:%M"
    )

    return value


def event_already_fired(
    conn,
    event_key
):

    row = conn.execute(
        """
        SELECT event_key
        FROM fired_events
        WHERE event_key = ?
        """,
        (
            event_key,
        )
    ).fetchone()

    return row is not None


def mark_fired(
    conn,
    event_key
):

    conn.execute(
        """
        INSERT OR IGNORE INTO fired_events (
            event_key,
            fired_at
        )
        VALUES (?, ?)
        """,
        (
            event_key,
            datetime.now().isoformat(
                timespec="seconds"
            )
        )
    )

    conn.commit()


# ============================================================
# ADD MEDICATION
# ============================================================

def add_medication(
    name,
    time_hhmm,
    instruction,
    days
):

    init_db()

    time_hhmm = validate_time_hhmm(
        time_hhmm
    )

    weekdays = parse_weekdays(
        days
    )

    conn = connect_db()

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
            clean_text(name),
            clean_text(instruction),
            time_hhmm,
            weekdays,
            datetime.now().isoformat(
                timespec="seconds"
            )
        )
    )

    med_id = cursor.lastrowid

    conn.commit()
    conn.close()

    print(
        f"MEDICATION_ADDED|{med_id}|"
        f"{clean_text(name)}|{time_hhmm}",
        flush=True
    )


# ============================================================
# ADD APPOINTMENT
# ============================================================

def add_appointment(
    title,
    start_at,
    location,
    notes,
    before
):

    init_db()

    appointment_dt = datetime.strptime(
        start_at,
        "%Y-%m-%d %H:%M"
    )

    conn = connect_db()

    cursor = conn.execute(
        """
        INSERT INTO appointments (
            title,
            start_at,
            location,
            notes,
            remind_before_min,
            active,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, 1, ?)
        """,
        (
            clean_text(title),
            appointment_dt.isoformat(
                timespec="minutes"
            ),
            clean_text(location),
            clean_text(notes),
            int(before),
            datetime.now().isoformat(
                timespec="seconds"
            )
        )
    )

    appointment_id = (
        cursor.lastrowid
    )

    conn.commit()
    conn.close()

    print(
        "APPOINTMENT_ADDED|"
        f"{appointment_id}|"
        f"{clean_text(title)}|"
        f"{appointment_dt.isoformat(timespec='minutes')}",
        flush=True
    )


# ============================================================
# CHECK DUE REMINDERS
# ============================================================

def check_due_reminders():

    init_db()

    now = datetime.now()

    conn = connect_db()

    # ========================================================
    # RECURRING MEDICATIONS
    # ========================================================

    medications = conn.execute(
        """
        SELECT *
        FROM medications
        WHERE active = 1
        """
    ).fetchall()

    for med in medications:

        allowed_days = {
            int(x)
            for x
            in med["weekdays"].split(",")
            if x.strip()
        }

        if (
            now.weekday()
            not in allowed_days
        ):
            continue

        hour, minute = map(
            int,
            med["time_hhmm"].split(":")
        )

        scheduled = now.replace(
            hour=hour,
            minute=minute,
            second=0,
            microsecond=0
        )

        seconds_late = (
            now - scheduled
        ).total_seconds()

        if not (
            0
            <= seconds_late
            <=
            MEDICATION_GRACE_MINUTES
            * 60
        ):
            continue

        event_key = (
            f"MED:{med['id']}:"
            f"{now.date().isoformat()}:"
            f"{med['time_hhmm']}"
        )

        if event_already_fired(
            conn,
            event_key
        ):
            continue

        mark_fired(
            conn,
            event_key
        )

        print(
            "REMINDER|MEDICATION|"
            f"{med['id']}|"
            f"{scheduled.isoformat(timespec='minutes')}|"
            f"{clean_text(med['name'])}|"
            f"{clean_text(med['instruction'])}",
            flush=True
        )


    # ========================================================
    # ONE-TIME MEDICATIONS
    # ========================================================

    one_time_meds = conn.execute(
        """
        SELECT *
        FROM one_time_medications
        WHERE active = 1
        ORDER BY scheduled_at
        """
    ).fetchall()

    for med in one_time_meds:

        try:

            scheduled = datetime.fromisoformat(
                med["scheduled_at"]
            )

        except Exception:
            continue

        seconds_late = (
            now - scheduled
        ).total_seconds()

        if not (
            0
            <= seconds_late
            <=
            MEDICATION_GRACE_MINUTES
            * 60
        ):
            continue

        event_key = (
            f"MEDONCE:{med['id']}:"
            f"{med['scheduled_at']}"
        )

        if event_already_fired(
            conn,
            event_key
        ):
            continue

        mark_fired(
            conn,
            event_key
        )

        print(
            "REMINDER|MEDICATION|"
            f"once-{med['id']}|"
            f"{scheduled.isoformat(timespec='minutes')}|"
            f"{clean_text(med['name'])}|"
            f"{clean_text(med['instruction'])}",
            flush=True
        )

        # One-time means exactly one delivery.
        conn.execute(
            """
            UPDATE one_time_medications
            SET active = 0
            WHERE id = ?
            """,
            (
                med["id"],
            )
        )

        conn.commit()


    # ========================================================
    # GENERAL ONE-TIME REMINDERS
    # ========================================================

    general_reminders = conn.execute(
        """
        SELECT *
        FROM general_reminders
        WHERE active = 1
        ORDER BY scheduled_at
        """
    ).fetchall()

    for reminder in general_reminders:

        try:

            scheduled = datetime.fromisoformat(
                reminder["scheduled_at"]
            )

        except Exception:
            continue

        seconds_late = (
            now - scheduled
        ).total_seconds()

        if not (
            0
            <= seconds_late
            <=
            MEDICATION_GRACE_MINUTES
            * 60
        ):
            continue

        event_key = (
            f"GENERAL:{reminder['id']}:"
            f"{reminder['scheduled_at']}"
        )

        if event_already_fired(
            conn,
            event_key
        ):
            continue

        mark_fired(
            conn,
            event_key
        )

        print(
            "REMINDER|GENERAL|"
            f"{reminder['id']}|"
            f"{scheduled.isoformat(timespec='minutes')}|"
            f"{clean_text(reminder['subject'])}",
            flush=True
        )

        # General reminders are one-time reminders.
        conn.execute(
            """
            UPDATE general_reminders
            SET active = 0
            WHERE id = ?
            """,
            (
                reminder["id"],
            )
        )

        conn.commit()


    # ========================================================
    # APPOINTMENTS
    # ========================================================

    appointments = conn.execute(
        """
        SELECT *
        FROM appointments
        WHERE active = 1
        """
    ).fetchall()

    for appointment in appointments:

        start_at = datetime.fromisoformat(
            appointment["start_at"]
        )

        remind_at = (
            start_at
            -
            timedelta(
                minutes=int(
                    appointment[
                        "remind_before_min"
                    ]
                )
            )
        )

        if now < remind_at:
            continue

        if (
            now
            >
            start_at
            +
            timedelta(
                minutes=5
            )
        ):
            continue

        event_key = (
            f"APPT:{appointment['id']}:"
            f"{appointment['remind_before_min']}"
        )

        if event_already_fired(
            conn,
            event_key
        ):
            continue

        mark_fired(
            conn,
            event_key
        )

        print(
            "REMINDER|APPOINTMENT|"
            f"{appointment['id']}|"
            f"{start_at.isoformat(timespec='minutes')}|"
            f"{clean_text(appointment['title'])}|"
            f"{clean_text(appointment['location'])}|"
            f"{appointment['remind_before_min']}",
            flush=True
        )

    conn.close()
def list_reminders():

    init_db()

    conn = connect_db()

    medications = conn.execute(
        """
        SELECT *
        FROM medications
        ORDER BY time_hhmm
        """
    ).fetchall()

    one_time_meds = conn.execute(
        """
        SELECT *
        FROM one_time_medications
        ORDER BY scheduled_at
        """
    ).fetchall()

    appointments = conn.execute(
        """
        SELECT *
        FROM appointments
        ORDER BY start_at
        """
    ).fetchall()

    print("")
    print("===== RECURRING MEDICATION REMINDERS =====")

    if not medications:
        print("No recurring medication reminders.")

    for med in medications:

        print(
            f"ID {med['id']} | "
            f"{med['name']} | "
            f"{med['time_hhmm']} | "
            f"days={med['weekdays']} | "
            f"active={med['active']} | "
            f"{med['instruction']}"
        )

    print("")
    print("===== ONE-TIME MEDICATION REMINDERS =====")

    if not one_time_meds:
        print("No one-time medication reminders.")

    for med in one_time_meds:

        print(
            f"ID {med['id']} | "
            f"{med['name']} | "
            f"{med['scheduled_at']} | "
            f"active={med['active']} | "
            f"{med['instruction']}"
        )

    print("")
    print("===== APPOINTMENTS =====")

    if not appointments:
        print("No appointments.")

    for appointment in appointments:

        print(
            f"ID {appointment['id']} | "
            f"{appointment['title']} | "
            f"{appointment['start_at']} | "
            f"remind={appointment['remind_before_min']}min | "
            f"location={appointment['location']} | "
            f"active={appointment['active']}"
        )

    print("")

    conn.close()
def delete_medication(
    reminder_id
):

    conn = connect_db()

    conn.execute(
        """
        DELETE FROM medications
        WHERE id = ?
        """,
        (
            reminder_id,
        )
    )

    conn.commit()
    conn.close()

    print(
        f"MEDICATION_DELETED|{reminder_id}"
    )


def delete_appointment(
    reminder_id
):

    conn = connect_db()

    conn.execute(
        """
        DELETE FROM appointments
        WHERE id = ?
        """,
        (
            reminder_id,
        )
    )

    conn.commit()
    conn.close()

    print(
        f"APPOINTMENT_DELETED|{reminder_id}"
    )


# ============================================================
# DEMO DATA
# ============================================================

def create_demo():

    now = datetime.now()

    demo_time = (
        now
        +
        timedelta(
            minutes=1
        )
    )

    add_medication(
        name="Demo medicine",
        time_hhmm=demo_time.strftime(
            "%H:%M"
        ),
        instruction="Test reminder only",
        days="daily"
    )

    appointment_start = (
        now
        +
        timedelta(
            minutes=3
        )
    )

    add_appointment(
        title="Demo appointment",
        start_at=appointment_start.strftime(
            "%Y-%m-%d %H:%M"
        ),
        location="Demo location",
        notes="Test appointment only",
        before=2
    )

    print("")
    print(
        "Demo reminders will become due "
        "in about one minute."
    )


# ============================================================
# WATCH MODE
# ============================================================

def watch(
    interval
):

    init_db()

    print(
        f"REMINDER_READY|{DB_FILE}",
        flush=True
    )

    try:

        while True:

            check_due_reminders()

            time.sleep(
                interval
            )

    except KeyboardInterrupt:

        print(
            "REMINDER_STOPPED",
            flush=True
        )


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Fozle local medication and "
            "appointment reminder manager"
        )
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )


    sub.add_parser(
        "init"
    )


    med = sub.add_parser(
        "add-med"
    )

    med.add_argument(
        "--name",
        required=True
    )

    med.add_argument(
        "--time",
        required=True,
        help="HH:MM"
    )

    med.add_argument(
        "--instruction",
        default=""
    )

    med.add_argument(
        "--days",
        default="daily",
        help=(
            "daily or "
            "mon,tue,wed..."
        )
    )


    appointment = sub.add_parser(
        "add-appointment"
    )

    appointment.add_argument(
        "--title",
        required=True
    )

    appointment.add_argument(
        "--at",
        required=True,
        help="YYYY-MM-DD HH:MM"
    )

    appointment.add_argument(
        "--location",
        default=""
    )

    appointment.add_argument(
        "--notes",
        default=""
    )

    appointment.add_argument(
        "--before",
        type=int,
        default=60,
        help=(
            "Reminder minutes before "
            "appointment"
        )
    )


    sub.add_parser(
        "list"
    )

    sub.add_parser(
        "check"
    )

    sub.add_parser(
        "demo"
    )


    watch_parser = sub.add_parser(
        "watch"
    )

    watch_parser.add_argument(
        "--interval",
        type=int,
        default=10
    )


    delete_med = sub.add_parser(
        "delete-med"
    )

    delete_med.add_argument(
        "id",
        type=int
    )


    delete_appt = sub.add_parser(
        "delete-appointment"
    )

    delete_appt.add_argument(
        "id",
        type=int
    )


    args = parser.parse_args()


    if args.command == "init":

        init_db()

        print(
            f"REMINDER_DATABASE_READY|{DB_FILE}"
        )


    elif args.command == "add-med":

        add_medication(
            args.name,
            args.time,
            args.instruction,
            args.days
        )


    elif args.command == "add-appointment":

        add_appointment(
            args.title,
            args.at,
            args.location,
            args.notes,
            args.before
        )


    elif args.command == "list":

        list_reminders()


    elif args.command == "check":

        check_due_reminders()


    elif args.command == "demo":

        create_demo()


    elif args.command == "watch":

        watch(
            args.interval
        )


    elif args.command == "delete-med":

        delete_medication(
            args.id
        )


    elif args.command == "delete-appointment":

        delete_appointment(
            args.id
        )


if __name__ == "__main__":
    main()
