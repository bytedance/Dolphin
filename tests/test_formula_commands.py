import unittest

from utils.markdown_utils import MarkdownConverter


class FormulaCommandsTest(unittest.TestCase):
    def test_longer_commands_survive_in_display_and_inline_math(self):
        expression = r"a_1+\cdots+a_n\leqslant b \qquad \multimap \pmod{n}"
        converter = MarkdownConverter()
        for label, source in (("equ", expression), ("para", "$" + expression + "$")):
            with self.subTest(label=label):
                output = converter.convert([{"label": label, "text": source}])
                self.assertIn(expression, output)

    def test_existing_spellings_still_normalize(self):
        expression = r"\bm{x}\cdot\upmu\leq\varmathbb{R}"
        converter = MarkdownConverter()
        for label in ("equ", "para"):
            with self.subTest(label=label):
                output = converter.convert([{"label": label, "text": expression}])
                self.assertIn(r"\mathbf {x}\cdot \mu \leq \mathbb {R}", output)

    def test_escaped_control_symbols_and_split_infinity(self):
        converter = MarkdownConverter()
        source = r"\\mu \in fty \in ftyfoo \upmufoo"
        expected = r"\\mu \infty \in ftyfoo \upmufoo"
        self.assertIn(expected, converter.convert([{"label": "para", "text": source}]))
