"""Keep LIBERO fixture placement a function of the seed alone."""
from __future__ import annotations

from typing import Any


def pin_fixture_placement(env: Any) -> None:
    """Make every hard reset of ``env`` place fixtures like a fresh environment.

    LIBERO appends its joint samplers (drawers, knobs, doors) on each model load
    and never clears them. They draw from the seeded generator before the fixtures
    do, so cabinet and stove positions depend on how often the model was loaded as
    well as on the seed. A fresh environment has loaded twice when it is first
    used: once in its constructor and once in the hard reset after seeding.
    Dropping the samplers of later loads keeps that count at two when the
    environment is reused. Call this right after construction.
    """
    base = getattr(env, "env", env)
    if not getattr(base, "object_property_initializers", None):
        return
    constructed = list(base.object_property_initializers)
    load_model = base._load_model

    def load_model_with_two_sampler_sets() -> None:
        base.object_property_initializers = list(constructed)
        load_model()

    base._load_model = load_model_with_two_sampler_sets
