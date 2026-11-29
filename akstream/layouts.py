"""The awkward layouts the C++ paths take, shared by the kernels (jagged.py, rows.py) and the writers (root.py).

    strip(layout)       -> the layout without the wrappers that do not change values (IndexedArray, UnmaskedArray)
    is_string(layout)   -> a string array (lists of chars)
    list_parts(layout)  -> (starts, stops, content) of a list layout (ListOffsetArray, ListArray), or None
    plain(content)      -> a NumpyArray of 1-D numbers without parameters (not chars)
    numbers(content)    -> its numpy data when plain, else None

A layout these do not take (option types, records, regular lists, ...) goes through awkward instead.
"""
import awkward as ak
import numpy as np


def strip(layout):
    while isinstance(layout, (ak.contents.IndexedArray, ak.contents.UnmaskedArray)):
        layout = layout.project() if isinstance(layout, ak.contents.IndexedArray) else layout.content
    return layout


def is_string(layout):
    return layout.parameter("__array__") == "string"


def list_parts(layout):
    if isinstance(layout, ak.contents.ListOffsetArray):
        o = np.asarray(layout.offsets, dtype=np.int64)
        return o[:-1], o[1:], layout.content
    if isinstance(layout, ak.contents.ListArray):
        return np.asarray(layout.starts, dtype=np.int64), np.asarray(layout.stops, dtype=np.int64), layout.content
    return None


def plain(content):
    return (isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1
            and content.parameter("__array__") is None)


def numbers(content):
    return np.asarray(content.data) if plain(content) else None
