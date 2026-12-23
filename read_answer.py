"""Read the final answer from a forecast without spending a model request.

Strict on purpose: it only accepts the exact ending the forecaster was asked for.
Anything else returns None and the normal model-based reader handles it.
"""
import re

from forecasting_tools import BinaryPrediction, Percentile, PredictedOptionList

NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
WANTED = [10, 20, 40, 60, 80, 90]


def _lines(text):
    cleaned = (re.sub(r'[*`"]', "", line).strip().lstrip("-• ").strip() for line in text.splitlines())
    return [line for line in cleaned if line]


def _binary(lines):
    m = re.fullmatch(r"(?:final )?probability:\s*(\d+(?:\.\d+)?)\s*%\.?", lines[-1], re.I)
    if not m or float(m[1]) > 100:
        return None
    return BinaryPrediction(prediction_in_decimal=float(m[1]) / 100)


def _numeric(lines, instructions):
    bounds = re.search(r'verbatim "([^"]+)" and "([^"]+)"', instructions)
    if not bounds or len(lines) < 6:
        return None
    try:
        low, high = float(bounds[1]), float(bounds[2])
    except ValueError:
        return None
    values = []
    for wanted, line in zip(WANTED, lines[-6:]):
        m = re.fullmatch(rf"percentile {wanted}:\s*({NUMBER})(?:\s*\((?:lowest|highest) number value\))?", line, re.I)
        if not m:
            return None
        values.append(float(m[1].replace(",", "")))
    span = high - low
    if any(a >= b for a, b in zip(values, values[1:])):
        return None
    # A unit mix-up (dollars vs billions) lands far outside the range: let the model reader sort it out.
    if values[0] < low - span or values[-1] > high + span or not all(low <= v <= high for v in values[2:4]):
        return None
    return [Percentile(percentile=w / 100, value=v) for w, v in zip(WANTED, values)]


def _options(lines, instructions):
    listed = re.search(r"one of the following:\s*\n\s*(\[.*\])", instructions)
    if not listed:
        return None
    import ast
    try:
        names = [str(n) for n in ast.literal_eval(listed[1])]
    except (ValueError, SyntaxError):
        return None
    if len(lines) < len(names):
        return None
    found = {}
    for line in lines[-len(names):]:
        name, sep, number = line.rpartition(":")
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%\.?", number)
        if not sep or not m:
            return None
        name = name.strip()
        if name not in names:
            name = re.sub(r"^option[ _]", "", name, flags=re.I)
        if name not in names or name in found:
            return None
        found[name] = float(m[1]) / 100
    if not 0.99 <= sum(found.values()) <= 1.01:
        return None
    return PredictedOptionList(predicted_options=[{"option_name": n, "probability": found[n]} for n in names])


def read_answer(text, output_type, instructions=""):
    lines = _lines(text or "")
    if not lines:
        return None
    if output_type is BinaryPrediction:
        return _binary(lines)
    if output_type == list[Percentile]:
        return _numeric(lines, instructions)
    if output_type is PredictedOptionList:
        return _options(lines, instructions)
    return None
