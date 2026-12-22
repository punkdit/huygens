"""Check visible SVG geometry through the Canvas Cairo renderer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cairo

from huygens.front import Canvas
from huygens.loadsvg import loadsvg


def render_svg(filename, width, height, margin=0):
    surface = cairo.ImageSurface(cairo.FORMAT_A8, width + 2 * margin, height + 2 * margin)
    context = cairo.Context(surface)
    context.translate(margin, margin)
    Canvas([loadsvg(str(filename))]).process_cairo(context)
    surface.flush()
    return surface


class LoadSVGTests(unittest.TestCase):
    def render_markup(self, markup):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "input.svg"
            filename.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="30">'
                + markup + "</svg>",
                encoding="utf-8",
            )
            return render_svg(filename, 40, 30)

    def assert_alpha(self, surface, expected):
        pixels = memoryview(surface.get_data()).cast("B")
        for (x, y), alpha in expected.items():
            with self.subTest(x=x, y=y):
                self.assertEqual(pixels[y * surface.get_stride() + x], alpha)

    def test_nested_clips_intersect_and_do_not_affect_siblings(self):
        surface = self.render_markup("""
          <defs>
            <clipPath id="outer"><rect x="5" y="5" width="20" height="15"/></clipPath>
            <clipPath id="inner"><path d="M10 0h8v30h-8z"/></clipPath>
          </defs>
          <g clip-path="url(#outer)">
            <g clip-path="url(#inner)">
              <path d="M0 0h40v14H0z"/>
            </g>
            <path d="M0 15h40v10H0z"/>
          </g>
          <path d="M30 23h8v5h-8z"/>
        """)
        self.assert_alpha(surface, {
            (12, 8): 255,  # Inside both clips.
            (12, 2): 0,    # Only inside the inner clip.
            (8, 8): 0,     # Only inside the outer clip.
            (8, 17): 255,  # Sibling still inside the outer clip.
            (8, 22): 0,    # Outer clip still applies.
            (33, 25): 255,  # Sibling outside both clips.
        })

    def test_evenodd_clip_leaves_hole(self):
        surface = self.render_markup("""
          <defs>
            <clipPath id="frame">
              <path clip-rule="evenodd" d="M4 4h30v22H4z M12 9h12v12H12z"/>
            </clipPath>
          </defs>
          <path d="M0 0h40v30H0z" clip-path="url(#frame)"/>
        """)
        self.assert_alpha(surface, {(7, 7): 255, (17, 14): 0, (37, 14): 0})

    def test_use_renders_referenced_path(self):
        surface = self.render_markup("""
          <defs><path id="shape" d="M0 0h8v8H0z"/></defs>
          <use href="#shape" x="12" y="10"/>
        """)
        self.assert_alpha(surface, {(15, 13): 255, (4, 4): 0})

    def test_switch_does_not_stroke_clip_outline(self):
        filename = Path(__file__).with_name("light-switch-off.svg")
        surface = render_svg(filename, 260, 300, margin=15)
        self.assert_alpha(surface, {
            (5, 115): 0,    # The clip rectangle starts at SVG x=-10.
            (80, 50): 255,  # The visible left edge of the switch plate.
            (82, 119): 0,   # The same edge is hidden behind the lever here.
        })
