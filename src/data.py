"""Synthetic training data for the two-tool caller, with gold arguments.

Every example is (query, tool, arguments). Calculator examples are generated from random numbers, so
the gold expression is known exactly and evaluation can check the computed value. Weather examples
hold out some cities for eval, to test copying of unseen names. Every 5th template is eval-only.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .tools import NONE


@dataclass
class ToolExample:
    query: str
    tool: str  # function name, or none
    arguments: dict[str, Any] = field(default_factory=dict)
    kind: str = ""  # template family / source, for error analysis
    functions: list[dict] = field(default_factory=list)  # the request's own function schemas; empty = built-in tools

    @classmethod
    def from_dict(cls, d: dict) -> "ToolExample":
        return cls(d["query"], d["tool"], d.get("arguments") or {}, d.get("kind", ""), d.get("functions") or [])


def split(templates: list, which: str) -> list:
    held = [t for i, t in enumerate(templates) if i % 5 == 4]
    return held if which == "eval" else [t for i, t in enumerate(templates) if i % 5 != 4]


# ---- calculator ------------------------------------------------------------------------------------

def _num(rng: random.Random, kind: str = "any") -> float | int:
    r = rng.random()
    if kind == "int" or (kind == "any" and r < 0.6):
        return rng.choice([rng.randint(2, 99), rng.randint(100, 9999), rng.randint(10_000, 999_999)])
    return round(rng.uniform(1, 999), rng.choice([1, 2]))


def _say(x: float | int, rng: random.Random) -> str:
    """How a user might write the number (sometimes with thousands separators)."""
    if isinstance(x, int) and x >= 1000 and rng.random() < 0.5:
        return f"{x:,}"
    return str(x)


# (templates, expression builder). Placeholders: {a} {b} {c} {p} {n}
CALC = {
    "add": (["What is {a} plus {b}?", "{a} + {b}", "Add {a} and {b}", "What's the sum of {a} and {b}?",
             "calculate {a}+{b}", "Total of {a} and {b}?"], "{a} + {b}"),
    "sub": (["What is {a} minus {b}?", "{a} - {b} = ?", "Subtract {b} from {a}", "How much is {a} take away {b}?",
             "compute {a}-{b}", "Difference between {a} and {b}?"], "{a} - {b}"),
    "mul": (["What is {a} times {b}?", "{a} x {b}", "Multiply {a} by {b}", "{a} * {b} please",
             "What's the product of {a} and {b}?", "calc {a} multiplied by {b}"], "{a} * {b}"),
    "div": (["What is {a} divided by {b}?", "{a} / {b}", "Divide {a} by {b}", "How much is {a} over {b}?",
             "compute {a} ÷ {b}", "Split {a} into {b} equal parts, how much each?"], "{a} / {b}"),
    "pct": (["What is {p}% of {a}?", "{p} percent of {a}", "Calculate {p}% of {a}", "How much is {p}% of {a}?",
             "find {p} percent of {a}", "What's {p}% of {a}?"], "{a} * {p} / 100"),
    "tip": (["How much is a {p}% tip on ${a}?", "{p}% tip on a ${a} bill", "Tip of {p}% on ${a}?",
             "If dinner was ${a}, what's a {p}% tip?", "calculate a {p} percent tip for ${a}",
             "What should I tip at {p}% on ${a}?"], "{a} * {p} / 100"),
    "discount": (["What's ${a} after a {p}% discount?", "Price of ${a} with {p}% off?", "{a} minus {p}% discount",
                  "Sale: {p}% off ${a}, what do I pay?", "If something costs ${a} and is {p}% off, final price?",
                  "Apply a {p}% discount to {a}"], "{a} * (1 - {p} / 100)"),
    "pow": (["What is {a} to the power of {n}?", "{a}^{n}", "Raise {a} to the {n}th power", "{a} ** {n}",
             "compute {a} raised to {n}", "{a} to the {n}"], "{a} ** {n}"),
    "sqrt": (["What is the square root of {a}?", "sqrt of {a}", "Square root of {a}?", "Find the square root of {a}",
              "what's √{a}", "calculate sqrt({a})"], "sqrt({a})"),
    "avg": (["What's the average of {a}, {b} and {c}?", "Average of {a}, {b}, {c}", "Mean of {a}, {b} and {c}?",
             "Find the mean of {a}, {b}, {c}", "average these: {a} {b} {c}", "What is the mean of {a}, {b}, and {c}?"],
            "({a} + {b} + {c}) / 3"),
    "unit_cost": (["I bought {n} items at ${a} each, what's the total?", "{n} tickets at ${a} each, how much?",
                   "Cost of {n} units priced at {a} each?", "If one costs ${a}, how much do {n} cost?",
                   "{n} boxes at ${a} per box, total cost?", "What do {n} coffees at ${a} cost?"], "{n} * {a}"),
    "share": (["Split ${a} between {n} people", "Divide a ${a} bill among {n} friends", "${a} shared by {n}, each pays?",
               "How much each if {n} people split ${a}?", "{n} of us owe ${a} total, per person?",
               "Share {a} equally among {n}"], "{a} / {n}"),
    "combo": (["What is ({a} + {b}) * {n}?", "({a} - {b}) / {n}", "Compute {a} * {n} + {b}",
               "Evaluate ({a} + {b}) / {n}", "what's {a} + {b} * {n}", "calculate ({a} * {n}) - {b}"],
              None),  # expression is the template itself, with words removed
}


def calculator_example(rng: random.Random, which: str) -> ToolExample:
    kind = rng.choice(list(CALC))
    templates, expr_t = CALC[kind]
    t = rng.choice(split(templates, which))
    v = {"a": _num(rng), "b": _num(rng), "c": _num(rng), "p": rng.choice([5, 10, 12.5, 15, 18, 20, 25, 30, 33, 40, 75]),
         "n": rng.randint(2, 12)}
    if kind == "sqrt":
        v["a"] = rng.choice([rng.randint(2, 99) ** 2, rng.randint(2, 99999)])
    if kind == "pow":
        v["a"] = rng.randint(2, 30)
    query = t.format(**{k: _say(x, rng) for k, x in v.items()})
    if expr_t is None:  # combo: pull the math out of the template
        expr_t = t.split("?")[0]
        for w in ("What is ", "Compute ", "Evaluate ", "what's ", "calculate "):
            expr_t = expr_t.replace(w, "")
    expression = expr_t.format(**{k: str(x) for k, x in v.items()}).strip()
    return ToolExample(query, "calculator", {"expression": expression}, kind=f"calc_{kind}")


# ---- weather -----------------------------------------------------------------------------------------

CITIES = ["Paris", "Tokyo", "New York", "Mumbai", "Berlin", "São Paulo", "Toronto", "Sydney", "Cairo", "Seoul",
          "Bangalore", "London", "Mexico City", "Lagos", "Austin", "Chicago", "Delhi", "Madrid", "Rome", "Dubai",
          "Singapore", "Nairobi", "Lima", "Oslo", "Hanoi", "Jakarta", "Istanbul", "Vienna", "Boston", "Pune",
          "Cape Town", "Buenos Aires", "Kyoto", "Dublin", "Lisbon", "Manila", "Denver", "Zurich", "Hyderabad",
          "Seattle"]
EVAL_ONLY_CITIES = set(CITIES[4::5])  # never seen in training

DATES = [("today", "today"), ("tomorrow", "tomorrow"), ("this weekend", "this weekend"), ("on Monday", "monday"),
         ("on Friday", "friday"), ("on Saturday", "saturday"), ("Tuesday", "tuesday"), ("tonight", "today"),
         ("right now", "today")]

WEATHER = [
    "What's the weather in {city} {date}?", "Will it rain in {city} {date}?", "{city} forecast {date}",
    "Do I need an umbrella in {city} {date}?", "How hot is it in {city} {date}?", "Is it going to snow in {city} {date}?",
    "weather {city} {date}", "What should I wear in {city} {date}?", "Is it sunny in {city} {date}?",
    "Temperature in {city} {date}?", "Tell me the weather for {city} {date}", "How cold will it be in {city} {date}?",
    "Any storms expected in {city} {date}?", "Check the forecast for {city} {date}", "Is it windy in {city} {date}?",
]


def weather_example(rng: random.Random, which: str) -> ToolExample:
    seen = [c for c in CITIES if c not in EVAL_ONLY_CITIES]
    # train: seen cities only; eval: half seen, half never-seen cities
    pool = seen if which == "train" or rng.random() < 0.5 else sorted(EVAL_ONLY_CITIES)
    city = rng.choice(pool)
    args: dict[str, str] = {"location": city}
    if rng.random() < 0.75:
        said, canon = rng.choice(DATES)
        args["date"] = canon
    else:
        said = ""
    query = rng.choice(split(WEATHER, which)).format(city=city, date=said).replace(" ?", "?").strip()
    if rng.random() < 0.2:
        unit = rng.choice(["celsius", "fahrenheit"])
        query += rng.choice([f" in {unit}", f" ({unit} please)", f", in {unit.capitalize()}"])
        args["unit"] = unit
    if rng.random() < 0.3:
        query = query.lower()
    return ToolExample(query, "get_weather", args, kind="weather")


# ---- no tool -------------------------------------------------------------------------------------------

NO_TOOL = [
    "Hi there!", "Thanks, that's all", "Tell me a joke", "Write a haiku about rain", "What causes thunderstorms?",
    "Who invented the calculator?", "Explain what a prime number is", "Translate 'hello' into Spanish",
    "Send an email to Sam about the meeting", "Set a reminder for 5pm", "What's the capital of Japan?",
    "Why is the sky blue?", "Write a poem about the number seven", "How do weather satellites work?",
    "Recommend a good book", "What's your name?", "Book a flight to Paris", "Summarize the plot of Hamlet",
    "Is math discovered or invented?", "Give me tips for studying algebra", "Play some music",
    "How does a thermometer work?", "What is the history of the abacus?", "Draft a thank-you note",
    "What's the difference between weather and climate?", "Order a pizza", "How are you today?",
    "Explain the Pythagorean theorem", "Write a short story set in a rainy city", "What does 'percent' mean?",
]


def none_example(rng: random.Random, which: str) -> ToolExample:
    q = rng.choice(split(NO_TOOL, which))
    return ToolExample(q.lower() if rng.random() < 0.2 else q, NONE, {}, kind="none")


# ---- build -----------------------------------------------------------------------------------------------

MIX = [("calculator", 0.42), ("get_weather", 0.36), (NONE, 0.22)]
MAKERS = {"calculator": calculator_example, "get_weather": weather_example, NONE: none_example}


def generate(n: int, which: str, seed: int) -> list[ToolExample]:
    rng = random.Random(seed)
    names, weights = zip(*MIX)
    return [MAKERS[rng.choices(names, weights)[0]](rng, which) for _ in range(n)]


def save(examples: list[ToolExample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in examples:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def load(path: str | Path) -> list[ToolExample]:
    with open(path) as f:
        return [ToolExample.from_dict(json.loads(line)) for line in f if line.strip()]
