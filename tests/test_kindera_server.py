import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from kindera_server import (  # noqa: E402
    format_kindera_messages_to_bpe_prompt,
    parse_inline_tool_calls,
)


class TestKinderaServerFormatting(unittest.TestCase):
    def test_strips_system_markdown_and_uses_bare_quote_on_turn_zero(self) -> None:
        msgs = [
            {"role": "system", "content": "<!-- LAYER 1: RUNTIME -->\nYou are Lily (BigBabyCode)..."},
            {"role": "user", "content": "What is your name?"},
        ]
        prompt = format_kindera_messages_to_bpe_prompt(msgs, lambda s: list(s.encode("utf-8")), context_limit=1024)
        self.assertNotIn("LAYER 1", prompt)
        self.assertNotIn("Lily", prompt)  # Zero persona-name leak on Turn 0!
        self.assertEqual(prompt, '"What is your name?" asked James.\n"')

    def test_formats_multiturn_history_with_postquote_turn0_and_prequote_turn1(self) -> None:
        msgs = [
            {"role": "system", "content": "Runtime header"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hello! My name is Lily."},
            {"role": "user", "content": "Want to play tag?"},
        ]
        prompt = format_kindera_messages_to_bpe_prompt(msgs, lambda s: list(s.encode("utf-8")), context_limit=1024)
        self.assertEqual(
            prompt,
            '"Hello." said James.\n'
            '"Hello! My name is Lily." said Lily.\n'
            '"Want to play tag?" asked James.\n'
            'Lily said, "',
        )

    def test_parses_inline_tool_calls_cleanly(self) -> None:
        clean, calls = parse_inline_tool_calls("Let me check that file. @tool:read_file(src/tiny.sel)")
        self.assertEqual(clean, "Let me check that file.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertIn("src/tiny.sel", calls[0]["function"]["arguments"])


if __name__ == "__main__":
    unittest.main()
