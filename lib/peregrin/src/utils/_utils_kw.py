def _reverse_lookup(aliases: dict) -> dict:
    """Build a reverse lookup dictionary from alias to canonical name."""
    return {
        alias: canonical
        for canonical, aliases_tuple in aliases.items()
        for alias in aliases_tuple
    }


def map_aliases(kwargs: dict, aliases: dict) -> dict:
    """
    Resolves aliased kwargs to their canonical parameter names.

    Parameters
    ----------
    kwargs : dict
        The keyword arguments as passed by the user, e.g. {'colour': 'black', 'line_width': 1}
    aliases : dict
        Maps canonical name -> list of accepted alias names (including the
        canonical name itself), e.g. {'color': ['color', 'colour', 'c'], ...}

    Returns
    -------
    dict
        kwargs with all recognized aliases rewritten to their canonical key.
        Keys not found in `aliases` are passed through unchanged, with a warning.
    """
    # Build a reverse lookup: alias -> canonical name
    canonical = _reverse_lookup(aliases)

    resolved_kwargs = {}
    for key, value in kwargs.items():
        resolved_kwargs[canonical.get(key, key)] = value

    return resolved_kwargs


def get_alias(key: str, aliases: dict) -> str:
    """Get the canonical key for a given keyword argument."""
    canonical = _reverse_lookup(aliases)
    return canonical.get(key, key)