"""Tool caller on a small Qwen model (base model chosen in models.py; built-in tools: calculator, get_weather).

The first token chooses the tool (probability per tool). Then the tool's fixed parameters are filled
one by one: the code writes the JSON structure, and the model generates only the values.
"""


def __getattr__(name):  # lazy, so importing the package doesn't load torch
    if name in ("ToolCaller", "ToolCall"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
