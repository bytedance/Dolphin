import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import demo_layout


class LayoutOutputsTest(unittest.TestCase):
    def run_layout(self, input_path, *options):
        with patch.object(demo_layout, "DOLPHIN") as model, patch.object(
            sys, "argv", ["demo_layout.py", "--input_path", str(input_path), *options]
        ):
            model.return_value.chat.return_value = "[0,0,56,56][para]"
            demo_layout.main()

    def assert_outputs(self, output_dir, stem):
        data = json.loads((output_dir / "output_json" / (stem + ".json")).read_text(encoding="utf8"))
        self.assertEqual(data[0]["label"], "para")
        with Image.open(output_dir / "layout_visualization" / (stem + "_layout.png")) as overlay:
            overlay.verify()
        self.assertTrue((output_dir / "markdown" / (stem + ".md")).is_file())

    def test_fresh_output_directory_for_multi_page_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pdf = root / "pages.pdf"
            page = Image.new("RGB", (56, 56), "white")
            page.save(pdf, save_all=True, append_images=[page])
            output = root / "new-results"
            self.run_layout(pdf, "--save_dir", str(output))
            for stem in ("pages_page_001", "pages_page_002"):
                self.assert_outputs(output, stem)

    def test_bare_filename_uses_current_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            try:
                os.chdir(folder)
                Image.new("RGB", (56, 56), "white").save("page.png")
                self.run_layout("page.png")
                self.assert_outputs(Path(folder), "page")
            finally:
                os.chdir(previous)
