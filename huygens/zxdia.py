#!/usr/bin/env python


from huygens.front import Canvas, path, ...


class Node:
    radius = 0.2

    def __init__(self, dia, x, y, colour):
        self.dia = dia
    def render(self, cvs):
        cvs.stroke ...
    def link(self, other):
        self.dia.link(self, other)

class Link:
    # a bezier ..
    def __init__(self, dia, x0, y0, x1, y1):

    def render(self, cvs, dx0, dy0, dx1, dy0):
        p = path.curve ...
        cvs.stroke ...


class Diagram:

    def __init__(self):
        self.nodes = []
        self.links = []

    def _node(self, x, y, attr): -> Node
        node = Node( ..
        self.nodes.append(node)
        return node

    def green(self, x, y) -> Node
        return self._node( )

    def red(self, x, y): -> Node
        return self._node( )

    def link(self, src:Node, tgt:Node): -> Link
        link = ...
        self.links.append(link)
        return link

    def render(self):
        cvs = Canvas()
        for link in self.links:
        ...
        return cvs





