"""
tests/test_tool_parser.py — Focused unit tests for fallback tool call parsing in llm_client.py
"""

import json
import unittest
from agent.llm_client import extract_tool_call_from_text


class TestToolParser(unittest.TestCase):
    def test_extract_tool_call_from_qwen_text(self):
        sample = '{"name": "list_dir", "arguments": {"path": "."}}'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        tc = res[0]
        self.assertEqual(tc.function.name, "list_dir")
        args = json.loads(tc.function.arguments)
        self.assertEqual(args, {"path": "."})

    def test_extract_tool_call_from_markdown_code_block(self):
        sample = '```json\n{"name": "read_file", "arguments": {"path": "package.json"}}\n```'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        tc = res[0]
        self.assertEqual(tc.function.name, "read_file")
        args = json.loads(tc.function.arguments)
        self.assertEqual(args, {"path": "package.json"})

    def test_extract_tool_call_with_surrounding_prose(self):
        sample = 'I will inspect the repository structure.\n{"name": "list_dir", "arguments": {"path": "."}}\nPlease provide the results.'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].function.name, "list_dir")

    def test_extract_tool_call_truncated_repair(self):
        sample = '{"name": "edit_file", "arguments": {"path": "app.js", "old_str": "foo", "new_str": "bar"'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        tc = res[0]
        self.assertEqual(tc.function.name, "edit_file")

    def test_extract_tool_call_from_xml_function_syntax(self):
        sample = '<function=list_dir{"path": "."}</function>'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        tc = res[0]
        self.assertEqual(tc.function.name, "list_dir")
        args = json.loads(tc.function.arguments)
        self.assertEqual(args, {"path": "."})

    def test_extract_tool_call_from_xml_with_space(self):
        sample = '<function=list_dir {"path": "."}</function>'
        res = extract_tool_call_from_text(sample)
        self.assertIsNotNone(res)
        self.assertEqual(len(res), 1)
        tc = res[0]
        self.assertEqual(tc.function.name, "list_dir")
        args = json.loads(tc.function.arguments)
        self.assertEqual(args, {"path": "."})

    def test_extract_tool_call_normal_text_returns_none(self):
        sample = 'Here is a high-level summary of the architecture and changes made.'
        res = extract_tool_call_from_text(sample)
        self.assertIsNone(res)


if __name__ == "__main__":
    unittest.main()
