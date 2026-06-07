# llm-prompt-builder

[![CI](https://github.com/MukundaKatta/llm-prompt-builder/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-prompt-builder/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A tiny, dependency-free fluent builder for assembling the multi-turn message
lists that chat-completion style LLM APIs expect, with safe variable
substitution baked in.

Most LLM SDKs (OpenAI, Anthropic, and many others) take a list of
`{"role": ..., "content": ...}` dictionaries. Hand-assembling that list — while
templating in dynamic values and stripping empty turns — is repetitive and
error-prone. `PromptBuilder` gives you a small, chainable API that produces
exactly that list and nothing more, so it drops straight into any client.

## Features

- **Fluent, chainable API** — `.system().user().assistant().build()`.
- **Safe variable substitution** — `{placeholders}` are filled from a dict;
  anything that can't be resolved (missing key, bad format spec, out-of-range
  index) is left verbatim instead of raising.
- **Empty-turn pruning** — empty or whitespace-only messages are dropped by
  default.
- **Composable** — `clone()` a base prompt, `append_builder()` to splice two
  together, or seed one from an existing list with `from_dict_list()`.
- **No runtime dependencies** and **fully type-hinted** (ships a `py.typed`
  marker).

## Install

```
pip install llm-prompt-builder
```

Requires Python 3.9 or newer.

## Quick start

```python
from llm_prompt_builder import PromptBuilder, system_user, chat_messages

messages = (
    PromptBuilder()
    .system("You are a helpful assistant named {name}.")
    .user("What is {topic}?")
    .assistant("I will explain {topic} clearly.")
    .user("Go deeper.")
    .build(variables={"name": "Alex", "topic": "Python"})
)
```

`messages` is now:

```python
[
    {"role": "system",    "content": "You are a helpful assistant named Alex."},
    {"role": "user",      "content": "What is Python?"},
    {"role": "assistant", "content": "I will explain Python clearly."},
    {"role": "user",      "content": "Go deeper."},
]
```

Pass it straight to your LLM client, for example:

```python
# OpenAI Python SDK
response = client.chat.completions.create(model="gpt-4o", messages=messages)
```

### Convenience helpers

```python
# A single system + user turn
msgs = system_user("Be brief.", "What is AI?")

# Build from (role, content) pairs with an optional leading system message
msgs = chat_messages(
    ("user", "Hi"),
    ("assistant", "Hello!"),
    system="Be helpful.",
)
```

### Clone and extend a base prompt

```python
base = PromptBuilder().system("Be helpful.")
variant = base.clone().user("What is {x}?")   # base is untouched
```

## Variable substitution

`build(variables=...)` formats every message's content with `str.format_map`,
so `{name}`-style placeholders are filled from the supplied dict. Substitution
is intentionally forgiving — it never raises on user-supplied templates:

```python
pb = PromptBuilder().user("Hi {name}, your score is {score}.")

pb.build(variables={"name": "Sam"})
# [{"role": "user", "content": "Hi Sam, your score is {score}."}]
#                                                      ^ unresolved, left as-is
```

Placeholders that can't be resolved — a missing key, a bad format spec like
`{x:d}` against a non-number, an out-of-range index like `{x[9]}`, or a missing
dict key like `{x[missing]}` — are all left in place rather than raising.

## API reference

### `class PromptBuilder`

| Method | Description |
| --- | --- |
| `add(role, content)` | Append a message with an arbitrary role. Returns `self`. |
| `system(content)` | Append a `system` message. Returns `self`. |
| `user(content)` | Append a `user` message. Returns `self`. |
| `assistant(content)` | Append an `assistant` message. Returns `self`. |
| `tool_result(content)` | Append a `tool` message. Returns `self`. |
| `build(variables=None, skip_empty=True)` | Render and return the `list[dict]`. Applies safe substitution when `variables` is given; drops empty turns when `skip_empty` is true. |
| `clone()` | Return an independent deep copy of the builder. |
| `clear()` | Remove all messages. Returns `self`. |
| `append_builder(other)` | Append all messages from another builder. Returns `self`. |
| `from_dict_list(messages)` *(staticmethod)* | Build from an existing list of `{"role", "content"}` dicts. |
| `len(pb)` | Number of messages currently held. |

### Module functions

| Function | Description |
| --- | --- |
| `system_user(system, user, **kwargs)` | Shortcut for a single system + user message. Extra kwargs are forwarded to `build()`. |
| `chat_messages(*pairs, system="")` | Build from `(role, content)` pairs with an optional leading system message. |

## Development

This project has no third-party dependencies. Run the test suite with the
standard library only:

```
python -m unittest discover -s tests
```

CI runs the same suite across Python 3.9–3.13 on every push and pull request.

## License

MIT
