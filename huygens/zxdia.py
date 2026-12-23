#!/usr/bin/env python3

"""Draw phase-free ZX diagrams at explicit canvas coordinates."""

from huygens.front import Canvas, color, path


# Match the spider palette in qcc-tutorial/render.py.
red = color.rgb(0.910, 0.647, 0.647)
green = color.rgb(0.847, 0.937, 0.847)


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


class Port(Node):
    def render(self, cvs):
        pass


class Link:
    def __init__(self, dia, src: Node, tgt: Node):
        self.dia = dia
        self.src = src
        self.tgt = tgt

    def render(self, cvs, dx0=None, dy0=0, dx1=None, dy1=0):
        """Draw a cubic with control points offset from its endpoints."""
        x0, y0 = self.src.x, self.src.y
        x1, y1 = self.tgt.x, self.tgt.y
        if dx0 is None:
            dx0 = (x1 - x0) / 2
        if dx1 is None:
            dx1 = (x0 - x1) / 2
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

    def link(self, src: Node, tgt: Node) -> Link:
        if src.dia is not self or tgt.dia is not self:
            raise ValueError("Both nodes must belong to this diagram")
        link = Link(self, src, tgt)
        self.links.append(link)
        return link

    def render(self) -> Canvas:
        cvs = Canvas()
        for link in self.links:
            link.render(cvs)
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
