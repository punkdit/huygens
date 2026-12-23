#!/usr/bin/env python3

"""Draw phase-free ZX diagrams at explicit canvas coordinates."""

from math import atan2, cos, hypot, pi, sin, tau

from huygens.front import Canvas, color, path


# Match the spider palette in qcc-tutorial/render.py.
red = color.rgb(0.910, 0.647, 0.647)
green = color.rgb(0.847, 0.937, 0.847)


def spaced_angles(angles):
    """Fit equally spaced directions to angles sorted in circular order."""
    count = len(angles)
    step = tau / count
    best_error = float("inf")
    best_angles = None
    # Try each cut of the circle so the fit can cross the -pi/pi boundary.
    for cut in range(count):
        ordered = angles[cut:] + [angle + tau for angle in angles[:cut]]
        rotation = sum(angle - index * step
                       for index, angle in enumerate(ordered)) / count
        fitted = [rotation + index * step for index in range(count)]
        error = sum(((actual - target + pi) % tau - pi) ** 2
                    for actual, target in zip(fitted, ordered))
        if error < best_error:
            best_error = error
            best_angles = fitted[count - cut:] + fitted[:count - cut]
    return best_angles


class Node:
    radius = 0.2

    def __init__(self, dia, x, y, colour=None):
        self.dia = dia
        self.x = x
        self.y = y
        self.colour = colour

    def render(self, cvs):
        circle = path.circle(self.x, self.y, self.radius)
        cvs.fill(circle, [self.colour])
        cvs.stroke(circle)

    def link(self, other) -> "Link":
        return self.dia.link(self, other)

    def wire_angles(self, angles):
        """Return outward tangents for neighbour directions in circular order."""
        return spaced_angles(angles)


class Port(Node):
    def render(self, cvs):
        pass

    def wire_angles(self, angles):
        return angles


class HPort(Port):
    def wire_angles(self, angles):
        """Point horizontally towards each neighbour."""
        return [0 if abs(angle) <= pi / 2 else pi for angle in angles]


class VPort(Port):
    def wire_angles(self, angles):
        """Point vertically towards each neighbour."""
        return [pi / 2 if angle >= 0 else -pi / 2 for angle in angles]


class Link:
    def __init__(self, dia, src: Node, tgt: Node):
        self.dia = dia
        self.src = src
        self.tgt = tgt

    def render(self, cvs, dx0=None, dy0=None, dx1=None, dy1=None):
        """Draw a cubic with control points offset from its endpoints."""
        x0, y0 = self.src.x, self.src.y
        x1, y1 = self.tgt.x, self.tgt.y
        if dx0 is None:
            dx0 = (x1 - x0) / 2
        if dx1 is None:
            dx1 = (x0 - x1) / 2
        if dy0 is None:
            dy0 = (y1 - y0) / 2
        if dy1 is None:
            dy1 = (y0 - y1) / 2
        wire = path.curve(x0, y0, x0 + dx0, y0 + dy0,
                         x1 + dx1, y1 + dy1, x1, y1)
        cvs.stroke(wire)


class Diagram:
    def __init__(self):
        self.nodes = []
        self.links = []

    def _node(self, x, y, colour) -> Node:
        node = Node(self, x, y, colour)
        self.nodes.append(node)
        return node

    def green(self, x, y) -> Node:
        return self._node(x, y, green)

    def red(self, x, y) -> Node:
        return self._node(x, y, red)

    def port(self, x, y) -> Port:
        port = Port(self, x, y)
        self.nodes.append(port)
        return port

    def hport(self, x, y) -> HPort:
        port = HPort(self, x, y)
        self.nodes.append(port)
        return port

    def vport(self, x, y) -> VPort:
        port = VPort(self, x, y)
        self.nodes.append(port)
        return port

    def link(self, src: Node, tgt: Node) -> Link:
        if src.dia is not self or tgt.dia is not self:
            raise ValueError("Both nodes must belong to this diagram")
        link = Link(self, src, tgt)
        self.links.append(link)
        return link

    def render(self) -> Canvas:
        incident = {node: [] for node in self.nodes}
        offsets = {link: [None, None] for link in self.links}
        for link in self.links:
            for end, node, other in ((0, link.src, link.tgt), (1, link.tgt, link.src)):
                dx, dy = other.x - node.x, other.y - node.y
                incident[node].append((atan2(dy, dx), link, end, hypot(dx, dy) / 2))
        for node, ends in incident.items():
            if not ends:
                continue
            ends.sort(key=lambda end: end[0])
            angles = node.wire_angles([end[0] for end in ends])
            for angle, (_, link, end, length) in zip(angles, ends):
                offsets[link][end] = (length * cos(angle), length * sin(angle))
        cvs = Canvas()
        for link in self.links:
            src_offset, tgt_offset = offsets[link]
            link.render(cvs, *src_offset, *tgt_offset)
        for node in self.nodes:
            node.render(cvs)
        return cvs


def test():
    dia = Diagram()
    left = dia.green(0, 0)
    upper = dia.red(2, 0.7)
    lower = dia.red(2, -0.7)
    right = dia.green(4, 0)
    dia.port(-1, 0).link(left)
    left.link(upper)
    left.link(lower)
    upper.link(right)
    lower.link(right)
    right.link(dia.port(5, 0))
    dia.render().writePDFfile("zxdia.pdf")


if __name__ == "__main__":
    test()
