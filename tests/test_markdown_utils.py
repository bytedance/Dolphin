"""
Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
SPDX-License-Identifier: MIT

Regression tests for utils/markdown_utils.py.

Run directly (no test framework required):

    python tests/test_markdown_utils.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.markdown_utils import extract_table_from_html  # noqa: E402


def test_malformed_table_does_not_hang():
    """A malformed <table> must not send the extraction regex into heavy backtracking."""
    malformed = "<table" + ">" * 60000 + "</table"
    start = time.time()
    result = extract_table_from_html(malformed)
    elapsed = time.time() - start
    assert result == "", "expected no table to be extracted, got %r" % result[:80]
    assert elapsed < 2.0, "extract_table_from_html took %.2fs on a %d-char malformed table" % (elapsed, len(malformed))


def test_extraction_is_unchanged():
    """Extraction results for valid / edge-case inputs must stay exactly the same."""
    cases = [
        ("", ""),
        ("no table here", ""),
        ("<table>unclosed", ""),
        ("<table><tr><td>a</td></tr></table>", "<table><tr><td>a</td></tr></table>"),
        ('<table border="1" class="t"><tr><td>a</td></tr></table>', "<table><tr><td>a</td></tr></table>"),
        ("x<table>a</table>y<table>b</table>z", "<table>a</table>\n<table>b</table>"),
        ("<table>\n<tr>\n<td>a</td>\n</tr>\n</table>", "<table>\n<tr>\n<td>a</td>\n</tr>\n</table>"),
        ('<table title="a>b"><tr><td>a</td></tr></table>', '<table>b"><tr><td>a</td></tr></table>'),
    ]
    for html, expected in cases:
        actual = extract_table_from_html(html)
        assert actual == expected, "input %r: expected %r, got %r" % (html, expected, actual)


if __name__ == "__main__":
    test_malformed_table_does_not_hang()
    test_extraction_is_unchanged()
    print("All tests passed.")
