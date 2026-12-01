"""Named feature switches over the src.embodied constants.

An experiment condition is a choice of variant per feature ({"hormone": "meal", "food": "patch"})
instead of raw constants. Each variant is a set of constant values; features left unchosen take
their default variant, and the defaults reproduce the module's own constants (the base world).
Raw constants (--set NAME=VALUE) still apply after the features, e.g. a different patch count.

The kernel reads the constants as before; this module only names their combinations.
"""
from . import embodied as E

FEATURES = {
    "food": dict(
        doc="food layout: uniform, moving Gaussian patches, or uniform left half + patches right half",
        default="uniform",
        variants={
            "uniform": {"FOOD_PATCHES": 0, "FOOD_SPLIT": 0},
            "patch": {"FOOD_PATCHES": 8, "FOOD_SPLIT": 0},
            "split": {"FOOD_PATCHES": 8, "FOOD_SPLIT": 1},
        }),
    "food_sense": dict(
        doc="food signal at boundary cells: on, cut (ablation control) or sign-inverted",
        default="on",
        variants={
            "on": {"SENSE_GAIN": 1.0},
            "off": {"SENSE_GAIN": 0.0},
            "inverted": {"SENSE_GAIN": -1.0},
        }),
    "sense_wiring": dict(
        doc="boundary input to the mirror cell across the midline (crossed) or the same cell",
        default="crossed",
        variants={
            "crossed": {"SENSE_CROSS": 1},
            "same_side": {"SENSE_CROSS": 0},
        }),
    "org_sense": dict(
        doc="boundary cells sense other organisms by relative size",
        default="off",
        variants={
            "off": {"SENSE_ORG_GAIN": 0.0},
            "on": {"SENSE_ORG_GAIN": 1.0},
        }),
    "contact": dict(
        doc="overlapping bodies push apart",
        default="off",
        variants={
            "off": {"CONTACT": 0},
            "on": {"CONTACT": 1},
        }),
    "predation": dict(
        doc="on: an open mouth touching a body with <= 1/PRED_RATIO of its cells kills it (step rule); "
            "kernel: kill probability peaks at prey/predator cell ratio PRED_OPT, with handling time "
            "(runs so far paired predation with contact=on)",
        default="off",
        variants={
            "off": {"PREDATION": 0, "PRED_HANDLE": 0},
            "on": {"PREDATION": 1, "PRED_HANDLE": 0},
            "kernel": {"PREDATION": 2, "PRED_HANDLE": 20},
        }),
    "diet": dict(
        doc="carnivory trade-off: food yields (1-c)^q, the predation kernel is scaled by c^q "
            "(off: c is a neutral marker; steep: q=2, generalists pay)",
        default="off",
        variants={
            "off": {"DIET_Q": 0.0},
            "linear": {"DIET_Q": 1.0},
            "steep": {"DIET_Q": 2.0},
        }),
    "hormone": dict(
        doc="one body-wide gain-modulating hormone, secreted by cell activity, hunger or meals",
        default="off",
        variants={
            "off": {"HORMONE_GAIN": 0.0, "HORMONE_SRC": 0, "HORMONE_DECAY": 0.1},
            "activity": {"HORMONE_GAIN": 0.5, "HORMONE_SRC": 0, "HORMONE_DECAY": 0.1},
            "hunger": {"HORMONE_GAIN": 0.5, "HORMONE_SRC": 1, "HORMONE_DECAY": 0.1},
            "meal": {"HORMONE_GAIN": 0.5, "HORMONE_SRC": 2, "HORMONE_DECAY": 0.05},
        }),
    "body_cap": dict(
        doc="body cell cap: the whole 9x9 grid (free) or the earlier 20-cell cap",
        default="free",
        variants={
            "free": {"BODY_MAX_CELLS": 81},
            "cap20": {"BODY_MAX_CELLS": 20},
        }),
}


def parse(items):
    """['hormone=meal', ...] -> {'hormone': 'meal', ...}"""
    out = {}
    for kv in items:
        if "=" not in kv:
            raise ValueError(f"expected FEATURE=VARIANT, got {kv!r}")
        name, var = kv.split("=", 1)
        out[name.strip()] = var.strip()
    return out


def resolve(choices):
    """Constant values for a feature choice; unchosen features take their default variant."""
    for name, var in choices.items():
        if name not in FEATURES:
            raise ValueError(f"unknown feature {name!r} (known: {', '.join(FEATURES)})")
        if var not in FEATURES[name]["variants"]:
            raise ValueError(f"unknown variant {name}={var!r} (known: {', '.join(FEATURES[name]['variants'])})")
    consts = {}
    for name, f in FEATURES.items():
        consts.update(f["variants"][choices.get(name, f["default"])])
    return consts


def apply(choices, module=E):
    """Set the constants of a feature choice on the engine module; returns them."""
    consts = resolve(choices)
    for k, v in consts.items():
        setattr(module, k, type(getattr(module, k))(v))
    return consts


def detect(module=E):
    """{feature: variant} matching the module's current constants ('custom' if none matches)."""
    out = {}
    for name, f in FEATURES.items():
        out[name] = next((var for var, c in f["variants"].items()
                          if all(getattr(module, k) == v for k, v in c.items())), "custom")
    return out


def describe():
    lines = []
    for name, f in FEATURES.items():
        lines.append(f"{name}: {f['doc']}")
        for var, c in f["variants"].items():
            mark = "*" if var == f["default"] else " "
            lines.append(f"  {mark} {var:10s} " + " ".join(f"{k}={v}" for k, v in c.items()))
    return "\n".join(lines)
