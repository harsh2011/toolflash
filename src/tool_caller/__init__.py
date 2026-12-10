"""Two-tool caller on Qwen3.5-0.8B (calculator, get_weather).

The first token chooses the tool (probability per tool). Then the tool's fixed parameters are filled
one by one: the code writes the JSON structure, and the model generates only the values.
"""


def __getattr__(name):  # lazy, so importing the package doesn't load torch
    if name in ("ToolCaller", "ToolCall"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
