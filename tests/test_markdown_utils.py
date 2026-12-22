import unittest

from utils.markdown_utils import MarkdownConverter


class FormulaPostProcessingTest(unittest.TestCase):
    def test_preserve_parenthesized_math(self):
        converter = MarkdownConverter(post_process=True)
        for formula in (r"$$x=1\quad(x+y)^2=4$$", r"y=2\quad(x>0)", r"x\quad(2)+1"):
            with self.subTest(formula=formula):
                result = converter.convert([{"label": "equ", "text": formula}])
                self.assertEqual(result.strip(), formula)

    def test_strip_only_final_equation_number(self):
        converter = MarkdownConverter(post_process=True)
        for delimiter in ("", "$", "$$"):
            with self.subTest(delimiter=delimiter):
                formula = delimiter + r"a\quad(b+c)\quad(2.1)" + delimiter
                result = converter.convert([{"label": "equ", "text": formula}])
                self.assertEqual(result.strip(), delimiter + r"a\quad(b+c)" + delimiter)
