# llm-prompt-builder

Fluent builder for assembling multi-turn LLM message lists with variable substitution.

## Install

```
pip install llm-prompt-builder
```

## Usage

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

# Convenience helpers
msgs = system_user("Be brief.", "What is AI?")
msgs = chat_messages(("user", "Hi"), ("assistant", "Hello!"), system="Be helpful.")

# Clone and extend
base = PromptBuilder().system("Be helpful.")
variant = base.clone().user("What is {x}?")
```
