"""
Factory for creating grounder instances by type name.

Keeps the rest of the pipeline decoupled from concrete grounder classes.
"""


def create_grounder(grounder_type: str = "qwen", **kwargs):
    """Instantiate a grounder by type name.

    Args:
        grounder_type: ``"qwen"`` or ``"cosmos"``.
        **kwargs: Forwarded to the grounder constructor
            (e.g. ``model_id``, ``device``, ``dtype``).

    Returns:
        A grounder instance with a ``ground(image, task) -> GroundingResult``
        method and an ``unload()`` method.

    Raises:
        ValueError: If *grounder_type* is not recognized.
    """
    if grounder_type == "qwen":
        from perception.qwen_grounder import QwenGrounder
        return QwenGrounder(**kwargs)
    elif grounder_type == "cosmos":
        from perception.cosmos_grounder import CosmosGrounder
        return CosmosGrounder(**kwargs)
    else:
        raise ValueError(
            f"Unknown grounder_type: {grounder_type!r}. "
            "Expected 'qwen' or 'cosmos'."
        )
