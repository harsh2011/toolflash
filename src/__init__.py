"""Function calling with small Qwen models (base model chosen in models.py; built-in demo tools: calculator, get_weather).

Decides which function to call (or none), then produces its arguments as JSON via schema-guided or speculative decoding.
"""


def __getattr__(name):  # lazy, so importing the package doesn't load torch
    if name in ("ToolCaller", "ToolCall"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
