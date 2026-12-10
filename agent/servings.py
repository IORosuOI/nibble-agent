"""Scales recipe amounts in code: a 4B model drops or garbles ingredients when asked to scale them itself."""
import re
from fractions import Fraction

UNICODE_FRACTIONS = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_NUM = r"(?:\d+(?:\.\d+)?(?:\s+\d+/\d+)?|\d+/\d+)"
_QTY = re.compile(rf"^\s*({_NUM})(?:\s*(?:-|to)\s*({_NUM}))?(?=\s|$)")


def _value(text):
    return sum(Fraction(part) for part in text.split())


def _fmt(x):
    """Kitchen-friendly: quarters below 10, whole numbers above; never 0."""
    if x >= 10:
        return str(round(x))
    q = max(Fraction(round(x * 4), 4), Fraction(1, 4))
    whole, rest = divmod(q, 1)
    if not rest:
        return str(whole)
    return f"{whole} {rest}" if whole else str(rest)


def scale_ingredient(line, factor):
    """'1 ½ cups rice', 0.5 -> '3/4 cups rice'. Lines without a leading amount ('salt to taste') are unchanged."""
    for u, f in UNICODE_FRACTIONS.items():
        line = re.sub(rf"(\d)\s*{u}", rf"\1 {f}", line).replace(u, f)
    m = _QTY.match(line)
    if not m:
        return line
    low = _fmt(_value(m.group(1)) * Fraction(factor))
    amount = low if not m.group(2) else f"{low}-{_fmt(_value(m.group(2)) * Fraction(factor))}"
    return amount + line[m.end():]
