"""Safe offline arithmetic for Fozle Assistant."""

import re
from decimal import Decimal, InvalidOperation

UNITS = dict(zip(
    "zero one two three four five six seven eight nine "
    "ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split(),
    range(20)
))

TENS = dict(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(),
    range(20, 100, 10)
))


def parse_number(text):
    text = text.lower().strip()
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)

    negative = False
    for prefix in ("negative ", "minus "):
        if text.startswith(prefix):
            negative = True
            text = text[len(prefix):]
            break

    try:
        number = Decimal(text)
        if not number.is_finite():
            return None
        return -number if negative else number
    except InvalidOperation:
        pass

    def words_to_integer(words):
        if not words:
            return None

        total = 0
        group = 0
        seen = False

        for word in words:
            if word == "and":
                continue
            if word in UNITS:
                group += UNITS[word]
            elif word in TENS:
                group += TENS[word]
            elif word == "hundred":
                group = max(group, 1) * 100
            elif word == "thousand":
                total += max(group, 1) * 1000
                group = 0
            else:
                return None
            seen = True

        return total + group if seen else None

    parts = text.split(" point ")
    if len(parts) > 2:
        return None

    whole = words_to_integer(parts[0].split())

    if whole is None:
        return None

    value = Decimal(whole)

    if len(parts) == 2:
        digits = parts[1].split()

        if not digits or any(
            word not in UNITS or UNITS[word] > 9
            for word in digits
        ):
            return None

        decimal_digits = "".join(
            str(UNITS[word]) for word in digits
        )

        value += Decimal("0." + decimal_digits)

    return -value if negative else value


def calculate_voice_math(question):
    text = str(question).lower().strip().rstrip("?.! ")

    text = re.sub(
        r"\s+", " ", text.replace(",", " ")
    ).strip()

    text = re.sub(
        r"^(?:what is|what's|calculate|compute|"
        r"how much is|please calculate)\s+",
        "",
        text
    )

    pattern = (
        r"(.+?)\s+"
        r"(multiplied by|times|divided by|divide by|"
        r"plus|minus|added to|over|x)"
        r"\s+(.+)"
    )

    match = re.fullmatch(pattern, text)

    if not match:
        return None

    left, operator, right = match.groups()

    a = parse_number(left)
    b = parse_number(right)

    if a is None or b is None:
        return None

    if operator in ("plus", "added to"):
        result = a + b

    elif operator == "minus":
        result = a - b

    elif operator in ("times", "multiplied by", "x"):
        result = a * b

    else:
        if b == 0:
            return "I cannot divide by zero."
        result = a / b

    rounded = round(result, 4)

    prefix = (
        "The answer is approximately "
        if rounded != result
        else "The answer is "
    )

    output = format(rounded, "f")

    if "." in output:
        output = output.rstrip("0").rstrip(".")

    return prefix + output + "."
