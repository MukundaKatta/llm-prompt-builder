import pytest
from llm_prompt_builder import PromptBuilder, system_user, chat_messages


def test_basic_build():
    pb = PromptBuilder()
    pb.system("Be helpful.")
    pb.user("Hello")
    msgs = pb.build()
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": "Be helpful."}
    assert msgs[1] == {"role": "user", "content": "Hello"}


def test_assistant_message():
    pb = PromptBuilder()
    pb.user("Hi").assistant("Hello!").user("How are you?")
    msgs = pb.build()
    assert msgs[1]["role"] == "assistant"
    assert msgs[2]["role"] == "user"


def test_variable_substitution():
    pb = PromptBuilder()
    pb.user("Tell me about {topic}.")
    msgs = pb.build(variables={"topic": "Python"})
    assert msgs[0]["content"] == "Tell me about Python."


def test_missing_variable_left_as_is():
    pb = PromptBuilder()
    pb.user("Hello {name}!")
    msgs = pb.build(variables={})
    assert "{name}" in msgs[0]["content"]


def test_multiple_variables():
    pb = PromptBuilder()
    pb.system("You are {persona}.")
    pb.user("{greeting}, how are you?")
    msgs = pb.build(variables={"persona": "Alex", "greeting": "Hi"})
    assert "Alex" in msgs[0]["content"]
    assert "Hi" in msgs[1]["content"]


def test_skip_empty_true():
    pb = PromptBuilder()
    pb.user("")
    pb.user("real content")
    msgs = pb.build(skip_empty=True)
    assert len(msgs) == 1


def test_skip_empty_false():
    pb = PromptBuilder()
    pb.user("")
    pb.user("real")
    msgs = pb.build(skip_empty=False)
    assert len(msgs) == 2


def test_fluent_chain():
    pb = PromptBuilder()
    ret = pb.system("s").user("u").assistant("a")
    assert ret is pb
    assert len(pb) == 3


def test_clone():
    pb = PromptBuilder()
    pb.system("original")
    clone = pb.clone()
    clone.user("extra")
    assert len(pb) == 1
    assert len(clone) == 2


def test_clear():
    pb = PromptBuilder()
    pb.system("s").user("u")
    pb.clear()
    assert len(pb) == 0
    assert pb.build() == []


def test_len():
    pb = PromptBuilder()
    assert len(pb) == 0
    pb.user("hi")
    assert len(pb) == 1


def test_repr():
    pb = PromptBuilder()
    pb.user("hi")
    assert "1 messages" in repr(pb)


def test_add_custom_role():
    pb = PromptBuilder()
    pb.add("tool", "tool output here")
    msgs = pb.build()
    assert msgs[0]["role"] == "tool"


def test_from_dict_list():
    raw = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hi"},
    ]
    pb = PromptBuilder.from_dict_list(raw)
    assert len(pb) == 2
    assert pb.build() == raw


def test_append_builder():
    pb1 = PromptBuilder().system("s1")
    pb2 = PromptBuilder().user("u1")
    pb1.append_builder(pb2)
    assert len(pb1) == 2


def test_tool_result_role():
    pb = PromptBuilder()
    pb.tool_result("search returned 3 results")
    msgs = pb.build()
    assert msgs[0]["role"] == "tool"


def test_system_user_helper():
    msgs = system_user("Be brief.", "What is AI?")
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"


def test_chat_messages_helper():
    msgs = chat_messages(
        ("user", "Hi"), ("assistant", "Hello!"),
        system="Be helpful."
    )
    assert msgs[0]["role"] == "system"
    assert len(msgs) == 3


def test_chat_messages_no_system():
    msgs = chat_messages(("user", "Hi"))
    assert msgs[0]["role"] == "user"
    assert len(msgs) == 1


def test_empty_builder():
    pb = PromptBuilder()
    assert pb.build() == []
