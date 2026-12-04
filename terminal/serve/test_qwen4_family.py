"""serve/test_qwen4_family.py - Melc (Qwen4-35B-A3B, the shape q4_lite): the serve reads a Qwen4 chat template as its own family (no GPU).

The Qwen4 template (fixtures/qwen4-35b-a3b-chat_template.jinja: tokenizer-compat/chat_template.jinja of Qwen/Qwen4-35B-A3B at commit
849378c8db0d4537b7c6731738147378729d8920, Apache-2.0) takes the reasoning levels xhigh, high (its default), low and off, and
enable_thinking=false; Flash-Next's takes xhigh (default), medium and low.  Qwen4 refuses medium, so the serve maps the client's words onto
Qwen4's own levels when the template is Qwen4's (frontend.use_family("qwen4"); medium -> high, the manager's decision 12/04 16:55).
The tool-call form (<tool_call><function=NAME><parameter=P>VALUE</parameter></function></tool_call>) is the one Flash-Next has, so the same
output parser reads it; a tool result is its own "tool" turn in Qwen4 (the template renders it, nothing in the serve changes).

    python -m unittest serve.test_qwen4_family -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate, TemplateRequestError, parser_for_template  # noqa: E402

HERE = Path(__file__).resolve().parent
QWEN4 = HERE / "fixtures" / "qwen4-35b-a3b-chat_template.jinja"
FLASH = HERE / "chat_template.jinja"


class Qwen4Family(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q4 = ChatTemplate(QWEN4)
        cls.fn = ChatTemplate(FLASH)

    def tearDown(self):
        frontend.use_family(None)   # module state: leave the Qwen form for the other tests

    def test_the_qwen4_template_is_told_apart(self):
        self.assertTrue(self.q4._is_qwen4)
        self.assertFalse(self.fn._is_qwen4)
        self.assertFalse(self.q4._is_hy4 or self.q4._is_inkling2)

    def test_the_words_map_onto_qwen4_levels(self):
        frontend.use_family("qwen4")
        want = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}
        for word, level in want.items():
            self.assertEqual(frontend.effort_kwargs(word), {"reasoning_effort": level}, word)
        for word in ("none", "off", "minimal", "disabled", "false"):
            self.assertEqual(frontend.effort_kwargs(word), {"enable_thinking": False}, word)
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(frontend.effort_kwargs(None), {})
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("ultra")

    def test_every_mapped_level_renders_and_says_its_level(self):
        frontend.use_family("qwen4")
        msgs = [{"role": "user", "content": "hello"}]
        for word, said in (("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh"), ("none", "off")):
            text = self.q4.render(msgs, None, True, **frontend.effort_kwargs(word))
            self.assertIn("<|im_start|>system\nReasoning effort is set to %s." % said, text, word)
            self.assertTrue(text.endswith("<|im_start|>assistant\n<think>" + ("</think>" if said == "off" else "")), word)
        # nothing said: the template's own default, high
        self.assertIn("Reasoning effort is set to high.", self.q4.render(msgs, None, True))

    def test_the_flash_next_words_would_break_qwen4(self):
        frontend.use_family(None)   # the Qwen (Flash-Next) form: medium stays medium
        with self.assertRaises(TemplateRequestError):
            self.q4.render([{"role": "user", "content": "hi"}], None, True, **frontend.effort_kwargs("medium"))
        # and Flash-Next's own template is as it was
        self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.fn.render([{"role": "user", "content": "hi"}], None, True, **frontend.effort_kwargs("medium"))

    def test_the_readme_example(self):
        # README-tokenizer.md of the same commit: the decoded ids of this example, joined
        text = self.q4.render([{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], [],
                              True, reasoning_effort="high", preserve_thinking=True)
        self.assertEqual(text, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to "
                               "merge two sorted linked lists. <think><|im_end|>\n<|im_start|>assistant\n<think>")

    def test_tools_and_their_results(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        text = self.q4.render(msgs, tools, True)
        self.assertIn("<tools>\n" + '{"type": "function", "function": {"name": "get_weather"', text)
        self.assertIn("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call><|im_end|>", text)
        self.assertIn("<|im_start|>tool\nsunny\n<|im_end|>\n", text)
        self.assertNotIn("<tool_response>", text)

    def test_the_same_output_parser_reads_the_calls(self):
        self.assertIs(parser_for_template(self.q4.source), parser_for_template(self.fn.source))


if __name__ == "__main__":
    unittest.main()
