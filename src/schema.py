"""Tool specs in one normalized form, for the built-in tools and for any JSON-schema function (e.g. BFCL).

A normalized tool:

    {"name": "get_weather", "description": "...", "describe_params": False,
     "parameters": {"location": {"kind": "string", "type": "string", "required": True, "description": "..."},
                    "unit": {"kind": "enum", "type": "string", "required": False, "enum": ["celsius", "fahrenheit"]},
                    ...}}

`kind` decides how a value is written in the JSON and decoded:

    string   "..."        quoted; the model generates until it writes a token starting with a quote
    enum     "a" | 3      one of the allowed values, scored (never free text)
    boolean  true|false   scored over the two literals
    number   12.5         unquoted; generated until a `,` or `}` outside brackets
    json     [1, 2] {..}  arrays, objects, anything else: unquoted, generated until the value closes
"""

from __future__ import annotations

import json
from typing import Any

from .tools import NONE, TOOLS

NONE_TOOL = {"name": NONE, "description": "no tool is needed, or no tool fits the request", "parameters": {}}

# BFCL also uses Java / JavaScript type names (long, HashMap, ArrayList, ...)
_NUMBER = {"integer", "int", "float", "number", "double", "long", "short", "byte"}
_JSON = {"array", "dict", "object", "tuple", "any", "list", "hashmap", "map", "arraylist", "set"}


def kind_of(d: dict) -> str:
    if "enum" in d:
        return "enum"
    t = str(d.get("type", "string")).lower()
    if t in ("boolean", "bool"):
        return "boolean"
    if t in _NUMBER:
        return "number"
    if t in _JSON:
        return "json"
    return "string"


def is_quoted(d: dict) -> bool:
    """Is the value written between quotes? (strings, and enums whose values are strings)"""
    return d["kind"] == "string" or (d["kind"] == "enum" and all(isinstance(v, str) for v in d["enum"]))


def from_builtin(name: str) -> dict:
    if name == NONE:
        return NONE_TOOL
    spec = TOOLS[name]
    params = {p: {**d, "kind": kind_of(d)} for p, d in spec["parameters"].items()}
    return {"name": name, "description": spec["description"], "parameters": params, "describe_params": False}


def from_json_schema(fn: dict) -> dict:
    """An OpenAI / BFCL style function: {"name", "description", "parameters": {"properties", "required"}}."""
    schema = fn.get("parameters") or {}
    required = set(schema.get("required", []))
    params = {}
    for p, d in (schema.get("properties") or {}).items():
        t = d.get("type", "string")
        if t in ("array", "tuple") and isinstance(d.get("items"), dict) and "type" in d["items"]:
            t = f"array of {d['items']['type']}"
        params[p] = {"type": t, "required": p in required, "description": d.get("description", ""),
                     "kind": kind_of(d), **({"enum": d["enum"]} if "enum" in d else {})}
        if "default" in d:
            params[p]["default"] = d["default"]
    return {"name": fn["name"], "description": fn.get("description", ""), "parameters": params,
            "describe_params": True}


def normalize(tool: str | dict) -> dict:
    if isinstance(tool, str):
        return from_builtin(tool)
    if "parameters" in tool and all(isinstance(d, dict) and "kind" in d for d in tool["parameters"].values()):
        return tool  # already normalized
    return from_json_schema(tool)


def normalize_all(tools: list[str | dict]) -> list[dict]:
    return [normalize(t) for t in tools]


def render(tool: dict) -> str:
    """One line in the prompt's tool list (plus one line per parameter for external functions)."""
    if tool["name"] == NONE:
        return f"{NONE}: {tool['description']}"
    params = []
    for p, d in tool["parameters"].items():
        typ = "|".join(json.dumps(e) for e in d["enum"]) if d["kind"] == "enum" else d["type"]
        params.append(f"{p}{'' if d['required'] else '?'}: {typ}")
    line = f"{tool['name']}({', '.join(params)}): {tool['description']}"
    if tool.get("describe_params"):
        for p, d in tool["parameters"].items():
            if d.get("description"):
                line += f"\n   - {p}: {d['description']}"
    return line


def brief(tool: dict) -> str:
    """Decision prompt: one short line per function, name and description only (no parameters)."""
    return f"{tool['name']}: {tool['description']}"


def params_json(tool: dict) -> str:
    """The chosen function's parameters, given to the model for value prediction only: one entry per parameter,
    keyed by its name (so the arguments object has the same top-level keys)."""
    out = {}
    for p, d in tool["parameters"].items():
        out[p] = {"type": d["type"], "required": d["required"]}
        for k in ("description", "enum", "default"):
            if d.get(k) not in (None, ""):
                out[p][k] = d[k]
    return json.dumps(out, ensure_ascii=False)


def key(tools: list[dict]) -> str:
    """Identity of a tool set (for caching the prompt prefix)."""
    return json.dumps(tools, sort_keys=True)


def value_text(d: dict, value: Any) -> str:
    """How a value appears in the JSON between the code-written boundaries (no surrounding quotes)."""
    return str(value) if is_quoted(d) else json.dumps(value)


def parse_value(d: dict, text: str) -> tuple[Any, str | None]:
    """Model text for a value -> (Python value, error or None)."""
    if is_quoted(d):  # the text between the quotes, with JSON escapes decoded (backslash-quote, \\n, \\u00e9)
        try:
            return json.loads('"' + text + '"'), None
        except json.JSONDecodeError:
            return text, None
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        return text, f"not valid JSON: {text!r}"


def validate(tool: dict, args: Any) -> list[str]:
    """Problems with `args` for `tool` (empty list means valid)."""
    if tool["name"] == NONE:
        return [] if args in (None, {}) else ["'none' takes no arguments"]
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    spec = tool["parameters"]
    errs = [f"missing required '{k}'" for k, d in spec.items() if d["required"] and k not in args]
    errs += [f"unknown argument '{k}'" for k in args if k not in spec]
    for k, v in args.items():
        if k not in spec:
            continue
        kind = spec[k]["kind"]
        if kind == "enum" and v not in spec[k]["enum"]:
            errs.append(f"'{k}' must be one of {spec[k]['enum']}")
        elif kind == "string" and not isinstance(v, str):
            errs.append(f"'{k}' must be a string")
        elif kind == "number" and (isinstance(v, bool) or not isinstance(v, (int, float))):
            errs.append(f"'{k}' must be a number")
        elif kind == "boolean" and not isinstance(v, bool):
            errs.append(f"'{k}' must be true or false")
    return errs
