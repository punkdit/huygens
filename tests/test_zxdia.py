"""Check wire tangent spacing and endpoint directions."""

from math import atan2, hypot, pi, tau
import unittest
from unittest.mock import patch

from huygens.zxdia import Diagram, Link, spaced_angles


class WireLayoutTests(unittest.TestCase):
    def test_fit_across_angle_wrap(self):
        # Already evenly spaced, including two directions near -pi/pi.
        angles = sorted([3.0, 3.0 - tau / 3, 3.0 - 2 * tau / 3])
        for actual, expected in zip(spaced_angles(angles), angles):
            self.assertAlmostEqual((actual - expected + pi) % tau - pi, 0)

    def test_render_spaces_spider_ends_and_points_ports_towards_spider(self):
        dia = Diagram()
        spider = dia.green(0, 0)
        ports = [dia.port(2, 1), dia.port(-1, 2), dia.port(-2, -1)]
        # Exercise the spider at both the source and target of a link.
        links = [spider.link(ports[0]), ports[1].link(spider), spider.link(ports[2])]
        vectors = {}

        def capture(link, cvs, dx0, dy0, dx1, dy1):
            vectors[link] = [(dx0, dy0), (dx1, dy1)]

        with patch.object(Link, "render", capture):
            dia.render()
        spider_angles = []
        for link, port in zip(links, ports):
            spider_end = 0 if link.src is spider else 1
            dx, dy = vectors[link][spider_end]
            spider_angles.append(atan2(dy, dx) % tau)
            self.assertAlmostEqual(hypot(dx, dy), hypot(port.x, port.y) / 2)
            self.assertAlmostEqual(vectors[link][1 - spider_end][0], -port.x / 2)
            self.assertAlmostEqual(vectors[link][1 - spider_end][1], -port.y / 2)
        spider_angles.sort()
        for index, angle in enumerate(spider_angles):
            gap = (spider_angles[(index + 1) % 3] - angle) % tau
            self.assertAlmostEqual(gap, tau / 3)
