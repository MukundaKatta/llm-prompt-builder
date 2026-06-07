"""Standard-library ``unittest`` suite for :mod:`llm_prompt_builder`.

Run with::

    python3 -m unittest discover -s tests

These tests import and exercise the real package code (no third-party
dependencies such as pytest are required).
"""
import os
import sys
import unittest

# Make ``src/`` importable when running the suite without an editable install.
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"),
)

from llm_prompt_builder import (  # noqa: E402
    PromptBuilder,
    chat_messages,
    system_user,
)


class BasicBuildTests(unittest.TestCase):
    def test_basic_build(self):
        pb = PromptBuilder()
        pb.system("Be helpful.")
        pb.user("Hello")
        msgs = pb.build()
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0], {"role": "system", "content": "Be helpful."})
        self.assertEqual(msgs[1], {"role": "user", "content": "Hello"})

    def test_assistant_message(self):
        pb = PromptBuilder()
        pb.user("Hi").assistant("Hello!").user("How are you?")
        msgs = pb.build()
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[2]["role"], "user")

    def test_empty_builder(self):
        pb = PromptBuilder()
        self.assertEqual(pb.build(), [])

    def test_build_returns_new_dicts(self):
        # Mutating one build result must not affect the builder or later builds.
        pb = PromptBuilder().user("hi")
        first = pb.build()
        first[0]["content"] = "tampered"
        second = pb.build()
        self.assertEqual(second[0]["content"], "hi")


class VariableSubstitutionTests(unittest.TestCase):
    def test_variable_substitution(self):
        pb = PromptBuilder().user("Tell me about {topic}.")
        msgs = pb.build(variables={"topic": "Python"})
        self.assertEqual(msgs[0]["content"], "Tell me about Python.")

    def test_missing_variable_left_as_is(self):
        pb = PromptBuilder().user("Hello {name}!")
        msgs = pb.build(variables={})
        self.assertIn("{name}", msgs[0]["content"])

    def test_missing_variable_with_other_present(self):
        pb = PromptBuilder().user("{greeting}, {name}!")
        msgs = pb.build(variables={"greeting": "Hi"})
        self.assertEqual(msgs[0]["content"], "Hi, {name}!")

    def test_multiple_variables(self):
        pb = PromptBuilder()
        pb.system("You are {persona}.")
        pb.user("{greeting}, how are you?")
        msgs = pb.build(variables={"persona": "Alex", "greeting": "Hi"})
        self.assertIn("Alex", msgs[0]["content"])
        self.assertIn("Hi", msgs[1]["content"])

    def test_no_variables_leaves_braces(self):
        pb = PromptBuilder().user("Keep {placeholder} intact.")
        self.assertEqual(pb.build()[0]["content"], "Keep {placeholder} intact.")

    def test_bad_format_spec_does_not_raise(self):
        # {x:d} against a string would raise ValueError inside format_map.
        pb = PromptBuilder().user("count: {x:d}")
        msgs = pb.build(variables={"x": "not-a-number"})
        self.assertEqual(msgs[0]["content"], "count: {x:d}")

    def test_index_expression_does_not_raise(self):
        # Regression: {x[9]} on a short string raises IndexError, which must
        # be swallowed so substitution stays "safe".
        pb = PromptBuilder().user("char: {x[9]}")
        msgs = pb.build(variables={"x": "hi"})
        self.assertEqual(msgs[0]["content"], "char: {x[9]}")

    def test_missing_dict_key_expression_does_not_raise(self):
        # Regression: {x[missing]} on a dict raises KeyError, must be swallowed.
        pb = PromptBuilder().user("val: {x[missing]}")
        msgs = pb.build(variables={"x": {"a": 1}})
        self.assertEqual(msgs[0]["content"], "val: {x[missing]}")

    def test_attribute_expression_does_not_raise(self):
        # {x.foo} on a str raises AttributeError, must be swallowed.
        pb = PromptBuilder().user("attr: {x.foo}")
        msgs = pb.build(variables={"x": "hello"})
        self.assertEqual(msgs[0]["content"], "attr: {x.foo}")

    def test_valid_index_expression_resolves(self):
        pb = PromptBuilder().user("first: {x[0]}")
        msgs = pb.build(variables={"x": "abc"})
        self.assertEqual(msgs[0]["content"], "first: a")

    def test_valid_dict_key_expression_resolves(self):
        pb = PromptBuilder().user("name: {user[name]}")
        msgs = pb.build(variables={"user": {"name": "Sam"}})
        self.assertEqual(msgs[0]["content"], "name: Sam")


class SkipEmptyTests(unittest.TestCase):
    def test_skip_empty_true(self):
        pb = PromptBuilder()
        pb.user("")
        pb.user("real content")
        msgs = pb.build(skip_empty=True)
        self.assertEqual(len(msgs), 1)

    def test_skip_empty_false(self):
        pb = PromptBuilder()
        pb.user("")
        pb.user("real")
        msgs = pb.build(skip_empty=False)
        self.assertEqual(len(msgs), 2)

    def test_whitespace_only_skipped(self):
        pb = PromptBuilder().user("   \n\t  ").user("kept")
        msgs = pb.build(skip_empty=True)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["content"], "kept")

    def test_empty_after_substitution_skipped(self):
        pb = PromptBuilder().user("{maybe}")
        msgs = pb.build(variables={"maybe": ""}, skip_empty=True)
        self.assertEqual(msgs, [])


class FluentAndStateTests(unittest.TestCase):
    def test_fluent_chain(self):
        pb = PromptBuilder()
        ret = pb.system("s").user("u").assistant("a")
        self.assertIs(ret, pb)
        self.assertEqual(len(pb), 3)

    def test_role_helpers_return_self(self):
        pb = PromptBuilder()
        self.assertIs(pb.system("s"), pb)
        self.assertIs(pb.user("u"), pb)
        self.assertIs(pb.assistant("a"), pb)
        self.assertIs(pb.tool_result("t"), pb)
        self.assertIs(pb.add("x", "y"), pb)
        self.assertIs(pb.clear(), pb)

    def test_clone(self):
        pb = PromptBuilder().system("original")
        clone = pb.clone()
        clone.user("extra")
        self.assertEqual(len(pb), 1)
        self.assertEqual(len(clone), 2)

    def test_clone_is_independent_copy(self):
        pb = PromptBuilder().user("a")
        clone = pb.clone()
        # Mutating original after clone must not affect the clone.
        pb.user("b")
        self.assertEqual(len(clone), 1)
        self.assertEqual(clone.build(), [{"role": "user", "content": "a"}])

    def test_clear(self):
        pb = PromptBuilder().system("s").user("u")
        pb.clear()
        self.assertEqual(len(pb), 0)
        self.assertEqual(pb.build(), [])

    def test_len(self):
        pb = PromptBuilder()
        self.assertEqual(len(pb), 0)
        pb.user("hi")
        self.assertEqual(len(pb), 1)

    def test_repr(self):
        pb = PromptBuilder().user("hi")
        self.assertIn("1 messages", repr(pb))


class RoleAndImportTests(unittest.TestCase):
    def test_add_custom_role(self):
        pb = PromptBuilder()
        pb.add("function", "tool output here")
        msgs = pb.build()
        self.assertEqual(msgs[0]["role"], "function")

    def test_tool_result_role(self):
        pb = PromptBuilder().tool_result("search returned 3 results")
        msgs = pb.build()
        self.assertEqual(msgs[0]["role"], "tool")

    def test_from_dict_list(self):
        raw = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi"},
        ]
        pb = PromptBuilder.from_dict_list(raw)
        self.assertEqual(len(pb), 2)
        self.assertEqual(pb.build(), raw)

    def test_from_dict_list_defaults(self):
        # Missing role defaults to "user", missing content to "".
        pb = PromptBuilder.from_dict_list([{}])
        msgs = pb.build(skip_empty=False)
        self.assertEqual(msgs, [{"role": "user", "content": ""}])

    def test_append_builder(self):
        pb1 = PromptBuilder().system("s1")
        pb2 = PromptBuilder().user("u1")
        pb1.append_builder(pb2)
        self.assertEqual(len(pb1), 2)
        self.assertEqual(
            pb1.build(),
            [
                {"role": "system", "content": "s1"},
                {"role": "user", "content": "u1"},
            ],
        )

    def test_append_builder_returns_self(self):
        pb1 = PromptBuilder().system("s1")
        self.assertIs(pb1.append_builder(PromptBuilder().user("u")), pb1)


class ConvenienceFunctionTests(unittest.TestCase):
    def test_system_user_helper(self):
        msgs = system_user("Be brief.", "What is AI?")
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")

    def test_system_user_passes_kwargs(self):
        msgs = system_user("Be {style}.", "Hi {who}", variables={"style": "brief", "who": "Sam"})
        self.assertEqual(msgs[0]["content"], "Be brief.")
        self.assertEqual(msgs[1]["content"], "Hi Sam")

    def test_chat_messages_helper(self):
        msgs = chat_messages(
            ("user", "Hi"),
            ("assistant", "Hello!"),
            system="Be helpful.",
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(len(msgs), 3)

    def test_chat_messages_no_system(self):
        msgs = chat_messages(("user", "Hi"))
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(len(msgs), 1)

    def test_chat_messages_empty(self):
        self.assertEqual(chat_messages(), [])


if __name__ == "__main__":
    unittest.main()
