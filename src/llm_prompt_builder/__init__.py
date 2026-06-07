"""
llm-prompt-builder: Fluent builder for assembling multi-turn LLM message lists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

# Matches a simple ``{identifier}`` placeholder. Anything more complex
# (attribute/index access, literal braces, JSON, format specs) is left untouched.
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class _Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}


class PromptBuilder:
    """
    Fluent builder for constructing LLM message lists.

    Usage::

        messages = (
            PromptBuilder()
            .system("You are a helpful assistant.")
            .user("What is {topic}?")
            .assistant("I'll explain {topic} clearly.")
            .user("Can you go deeper?")
            .build(variables={"topic": "Python"})
        )
        # [{"role": "system", ...}, {"role": "user", ...}, ...]
    """

    def __init__(self) -> None:
        self._messages: list[_Message] = []

    def add(self, role: str, content: str) -> "PromptBuilder":
        """Append a message with an arbitrary role."""
        self._messages.append(_Message(role=role, content=content))
        return self

    def system(self, content: str) -> "PromptBuilder":
        return self.add("system", content)

    def user(self, content: str) -> "PromptBuilder":
        return self.add("user", content)

    def assistant(self, content: str) -> "PromptBuilder":
        return self.add("assistant", content)

    def tool_result(self, content: str) -> "PromptBuilder":
        return self.add("tool", content)

    def build(
        self,
        variables: Optional[dict[str, Any]] = None,
        skip_empty: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Return the message list.

        Parameters
        ----------
        variables:
            If provided, format each content string with these values.
            Unresolved placeholders are left as-is (no KeyError).
        skip_empty:
            Drop messages whose content is empty after formatting.
        """
        out: list[dict[str, Any]] = []
        for msg in self._messages:
            content = msg.content
            if variables:
                content = _substitute(content, variables)
            if skip_empty and not content.strip():
                continue
            out.append({"role": msg.role, "content": content})
        return out

    def clone(self) -> "PromptBuilder":
        """Return a deep copy."""
        pb = PromptBuilder()
        pb._messages = [_Message(m.role, m.content) for m in self._messages]
        return pb

    def clear(self) -> "PromptBuilder":
        self._messages.clear()
        return self

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"PromptBuilder({len(self._messages)} messages)"

    # -- template helpers -----------------------------------------------------

    @staticmethod
    def from_dict_list(messages: list[dict[str, Any]]) -> "PromptBuilder":
        """Build from an existing message list."""
        pb = PromptBuilder()
        for m in messages:
            pb.add(m.get("role", "user"), m.get("content", ""))
        return pb

    def append_builder(self, other: "PromptBuilder") -> "PromptBuilder":
        """Append all messages from another builder."""
        self._messages.extend(other._messages)
        return self


def _substitute(content: str, variables: dict[str, Any]) -> str:
    """
    Replace simple ``{name}`` placeholders found in ``variables``.

    Only bare ``{identifier}`` placeholders are touched. Unknown placeholders,
    literal braces (including JSON like ``{"a": 1}``), and complex expressions
    such as ``{x.y}`` or ``{x[0]}`` are left exactly as-is, so substitution
    never corrupts content or raises.
    """

    def repl(match: "re.Match[str]") -> str:
        key = match.group(1)
        if key in variables:
            return str(variables[key])
        return match.group(0)

    return _PLACEHOLDER.sub(repl, content)


# -- convenience functions ------------------------------------------------


def system_user(system: str, user: str, **kwargs: Any) -> list[dict[str, Any]]:
    """Shortcut: single system + user message."""
    return PromptBuilder().system(system).user(user).build(**kwargs)


def chat_messages(*pairs: tuple[str, str], system: str = "") -> list[dict[str, Any]]:
    """
    Build from (role, content) pairs with an optional leading system message.

    Example::

        chat_messages(("user","Hi"), ("assistant","Hello!"), system="Be brief.")
    """
    pb = PromptBuilder()
    if system:
        pb.system(system)
    for role, content in pairs:
        pb.add(role, content)
    return pb.build()


__all__ = ["PromptBuilder", "system_user", "chat_messages"]
