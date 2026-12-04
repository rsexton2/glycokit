"""
Ungrouping of the SVG files written by glyco plot.

Matplotlib's SVG backend wraps every artist (each axis, tick, line, text
and legend) in a ``<g>`` element, so a vector editor shows a tree of groups
that has to be opened to edit one label.  :func:`ungroup_svg` removes those
wrappers and keeps their children in place.  Only groups that carry nothing
but an ``id`` are removed, so the drawing is unchanged: matplotlib puts
clip paths and transforms on the elements themselves, not on the groups.
"""


import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
_G = f"{{{SVG_NS}}}g"
_DEFS = f"{{{SVG_NS}}}defs"
#: prefixes written without "ns0:" when the file is saved again
_NAMESPACES = {
    "": SVG_NS,
    "xlink": "http://www.w3.org/1999/xlink",
    "dc": "http://purl.org/dc/elements/1.1/",
    "cc": "http://creativecommons.org/ns#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
}


def _is_plain_group(element):
    """A ``<g>`` that has nothing but an id (or no attributes)."""
    return element.tag == _G and set(element.attrib) <= {"id"}


def _flatten(parent):
    """Replace the plain groups below ``parent`` by their children."""
    children = []
    for child in list(parent):
        if child.tag == _DEFS:  # marker and clip definitions stay as they are
            children.append(child)
            continue
        _flatten(child)
        if _is_plain_group(child):
            children.extend(list(child))
        else:
            children.append(child)
    parent[:] = children


def count_groups(root):
    """Number of ``<g>`` elements in ``root`` (outside ``<defs>`` or not)."""
    return sum(1 for element in root.iter(_G))


def ungroup_svg(path):
    """
    Remove the plain ``<g>`` wrappers of the SVG file ``path``, in place.

    Each wrapper is replaced by its children, so every line, tick, text and
    path becomes a top-level object of its axes in the editor.  The file is
    written again with the same namespaces, so it stays a valid SVG.

    :param path: SVG file written by matplotlib.
    :return: Number of groups removed.
    :rtype: int
    """
    for prefix, uri in _NAMESPACES.items():
        ET.register_namespace(prefix, uri)
    tree = ET.parse(path)
    root = tree.getroot()
    before = count_groups(root)
    _flatten(root)
    removed = before - count_groups(root)
    ET.indent(tree, space=" ")
    tree.write(path, xml_declaration=True, encoding="utf-8")
    return removed
