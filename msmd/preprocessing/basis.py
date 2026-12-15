"""Verify expression bases from trusted FLAME model assets."""

import pickle

import numpy as np


def verify_basis(source, target, channels):
    upstream = load_basis(source)
    msmd = load_basis(target)
    np.testing.assert_array_equal(upstream["f"], msmd["f"])
    np.testing.assert_allclose(
        upstream["v_template"], msmd["v_template"], rtol=1e-5, atol=1e-7
    )
    actual = upstream["shapedirs"][:, :, 300 : 300 + channels]
    expected = msmd["shapedirs"][:, :, 300 : 300 + channels]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    weights = np.random.default_rng(42).normal(size=(channels, 4))
    np.testing.assert_allclose(
        actual @ weights, expected @ weights, rtol=1e-5, atol=1e-6
    )


def load_basis(path):
    # Some FLAME assets contain Chumpy arrays pickled with older NumPy names.
    aliases = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    added = aliases.keys() - vars(np).keys()
    try:
        for name in added:
            setattr(np, name, aliases[name])
        with path.open("rb") as stream:
            return pickle.load(stream, encoding="latin1")
    finally:
        for name in added:
            delattr(np, name)
