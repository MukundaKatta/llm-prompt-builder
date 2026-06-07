"""
llm-prompt-builder: Fluent builder for assembling multi-turn LLM message lists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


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
        """Append a ``system`` role message and return ``self`` for chaining."""
        return self.add("system", content)

    def user(self, content: str) -> "PromptBuilder":
        """Append a ``user`` role message and return ``self`` for chaining."""
        return self.add("user", content)

    def assistant(self, content: str) -> "PromptBuilder":
        """Append an ``assistant`` role message and return ``self`` for chaining."""
        return self.add("assistant", content)

    def tool_result(self, content: str) -> "PromptBuilder":
        """Append a ``tool`` role message and return ``self`` for chaining."""
        return self.add("tool", content)

    def build(
        self,
        variables: Optional[dict[str, Any]] = None,
        skip_empty: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the assembled message list.

        Parameters
        ----------
        variables:
            If provided, format each content string with these values using
            :py:meth:`str.format_map`. Missing top-level placeholders are left
            verbatim (e.g. ``{name}`` stays ``{name}``) rather than raising a
            ``KeyError``. Malformed placeholders or expressions that cannot be
            resolved (bad format specs, out-of-range indexing such as
            ``{x[9]}``, missing dict keys such as ``{x[missing]}``, attribute
            access on incompatible types) are left as-is instead of raising.
        skip_empty:
            If ``True`` (default), drop messages whose content is empty or
            whitespace-only after formatting.

        Returns
        -------
        list of dict
            A list of ``{"role": str, "content": str}`` dictionaries, the shape
            expected by most chat-completion style LLM APIs.
        """
        out: list[dict[str, Any]] = []
        for msg in self._messages:
            content = msg.content
            if variables:
                # Subscript/attribute access in format strings ({x[0]}, {x.attr})
                # can raise IndexError, KeyError or TypeError in addition to the
                # ValueError/AttributeError that bad format specs raise. Catch
                # them all so substitution is genuinely "safe" and never escapes.
                try:
                    content = content.format_map(_SafeFormatMap(variables))
                except (ValueError, AttributeError, IndexError, KeyError, TypeError):
                    pass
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
        """Remove all messages and return ``self`` for chaining."""
        self._messages.clear()
        return self

    def __len__(self) -> int:
        """Return the number of messages currently held by the builder."""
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


class _SafeFormatMap(dict):
    """dict subclass that returns {key} for missing keys instead of raising."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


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
