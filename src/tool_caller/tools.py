"""The two tools: specs (shown to the model), argument validation, and implementations."""

from __future__ import annotations

import ast
import json
import math
import operator
import urllib.parse
import urllib.request
from typing import Any

NONE = "none"  # "no tool fits": the model must be able to decline

TOOLS: dict[str, dict[str, Any]] = {
    "calculator": {
        "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {
            "expression": {"type": "string", "required": True,
                           "description": "Python-style arithmetic using numbers, + - * / ** ( ), sqrt()"},
        },
    },
    "get_weather": {
        "description": "Get the current weather or forecast for a city.",
        "parameters": {
            "location": {"type": "string", "required": True, "description": "City name"},
            "date": {"type": "string", "required": False,
                     "description": "today, tomorrow, a weekday, or 'this weekend' (default: today)"},
            "unit": {"type": "string", "required": False, "enum": ["celsius", "fahrenheit"]},
        },
    },
}


def render_tool(name: str) -> str:
    if name == NONE:
        return "none: no tool is needed, or no tool fits the request"
    spec = TOOLS[name]
    params = []
    for p, d in spec["parameters"].items():
        typ = "|".join(f'"{e}"' for e in d["enum"]) if "enum" in d else d["type"]
        params.append(f"{p}{'' if d['required'] else '?'}: {typ}")
    return f"{name}({', '.join(params)}): {spec['description']}"


def validate_args(tool: str, args: Any) -> list[str]:
    """Problems with `args` for `tool` (empty list means valid)."""
    if tool == NONE:
        return [] if args in (None, {}) else ["'none' takes no arguments"]
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    spec = TOOLS[tool]["parameters"]
    errs = [f"missing required '{k}'" for k, d in spec.items() if d["required"] and k not in args]
    errs += [f"unknown argument '{k}'" for k in args if k not in spec]
    for k, v in args.items():
        if k in spec:
            if not isinstance(v, str) or not v.strip():
                errs.append(f"'{k}' must be a non-empty string")
            elif "enum" in spec[k] and v not in spec[k]["enum"]:
                errs.append(f"'{k}' must be one of {spec[k]['enum']}")
    if tool == "calculator" and not errs:
        try:
            safe_eval(args["expression"])
        except Exception as e:  # noqa: BLE001 - report any parse/eval failure as invalid
            errs.append(f"expression does not evaluate: {e}")
    return errs


# ---- calculator: safe arithmetic evaluation (no eval()) -------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log, "exp": math.exp,
          "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x))}


def safe_eval(expression: str) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported syntax: {ast.dump(node)[:60]}")

    if len(expression) > 200:
        raise ValueError("expression too long")
    return float(ev(ast.parse(expression.replace("^", "**").replace(",", ""), mode="eval")))


# ---- weather: Open-Meteo (free, no API key). Only called when execution is requested. -------------

def get_weather(location: str, date: str = "today", unit: str = "celsius", timeout: float = 10) -> dict:
    geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": location, "count": 1})
    with urllib.request.urlopen(geo_url, timeout=timeout) as r:
        hits = json.load(r).get("results") or []
    if not hits:
        return {"error": f"unknown location: {location}"}
    place = hits[0]
    q = {"latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto", "forecast_days": 7,
         "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
         "temperature_unit": unit}
    with urllib.request.urlopen("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q),
                                timeout=timeout) as r:
        daily = json.load(r)["daily"]
    day = {"today": 0, "tomorrow": 1}.get(date.lower(), 0)  # other dates: report today, keep it simple
    sym = "°F" if unit == "fahrenheit" else "°C"
    return {"location": f"{place['name']}, {place.get('country', '')}".strip(", "), "date": daily["time"][day],
            "high": f"{daily['temperature_2m_max'][day]}{sym}", "low": f"{daily['temperature_2m_min'][day]}{sym}",
            "precipitation_chance": f"{daily['precipitation_probability_max'][day]}%"}


def execute(tool: str, args: dict) -> Any:
    if tool == "calculator":
        return {"result": safe_eval(args["expression"])}
    if tool == "get_weather":
        return get_weather(**args)
    raise ValueError(f"nothing to execute for {tool!r}")
