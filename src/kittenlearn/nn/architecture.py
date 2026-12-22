"""Describing a network as plain values, so it can be saved without pickle."""

from typing import Any

from kittenlearn.exceptions import DataError
from kittenlearn.nn.builder import MLPBuilder, mlp
from kittenlearn.nn.layers import Linear, ReLU, Sequential, Sigmoid, Tanh
from kittenlearn.nn.module import Module

ACTIVATION_LAYERS = {layer.__name__: layer for layer in (ReLU, Sigmoid, Tanh)}


def describe(module: Module | MLPBuilder) -> dict[str, Any]:
    """Return the layers and weights of a module, or the sizes of an ``nn.mlp``.

    ``layers`` is ``None`` for a module that only its own class can rebuild.
    """
    if isinstance(module, MLPBuilder):
        return {"mlp": {"hidden": module.hidden, "activation": module.activation}}
    state = module.state_dict()
    layers = _layers_of(module)
    # Rebuilding loses weight sharing, which shows up as different names.
    if layers is not None and list(_build(layers).state_dict()) != list(state):
        layers = None
    return {"class": type(module).__name__, "layers": layers, "state": state}


def rebuild(description: dict[str, Any]) -> Module | MLPBuilder:
    """Build what ``describe`` described.

    Raises
    ------
    DataError
        If the module is a custom class, which a file cannot hold.
    """
    if "mlp" in description:
        return mlp(**description["mlp"])
    if description["layers"] is None:
        name = description["class"]
        raise DataError(
            f"the saved network is a custom {name}, which a file cannot hold; "
            f"load it with kittenlearn.load(path, module={name}(...))"
        )
    module = _build(description["layers"])
    module.load_state_dict(description["state"])
    return module


def _layers_of(module: Module) -> dict[str, Any] | None:
    if type(module) is Linear:
        return {
            "layer": "Linear",
            "in_features": module.in_features,
            "out_features": module.out_features,
        }
    if type(module) is Sequential:
        children = [_layers_of(child) for child in module]
        if None in children:
            return None
        return {"layer": "Sequential", "children": children}
    if type(module) in ACTIVATION_LAYERS.values():
        return {"layer": type(module).__name__}
    return None


def _build(layers: dict[str, Any]) -> Module:
    name = layers["layer"]
    if name == "Linear":
        # A fixed seed keeps the manual_seed sequence where it was.
        return Linear(layers["in_features"], layers["out_features"], seed=0)
    if name == "Sequential":
        return Sequential(*map(_build, layers["children"]))
    return ACTIVATION_LAYERS[name]()
