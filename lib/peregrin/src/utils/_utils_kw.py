def get_kwarg(key: str, aliases: dict) -> str:
    """
    Get the canonical key for a given keyword argument.

    Parameters
    ----------
    key : str
        The keyword argument to check.
    aliases : dict
        A dictionary where keys are canonical names and values are lists of aliases.

    Returns
    -------
    str
        The canonical key if found, otherwise the original key.
    """
    for canonical, alias_list in aliases.items():
        if key in alias_list:
            return canonical
    return key


def get_aliases(kwargs, aliases):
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
    alias_to_canonical = {
        alias: canonical
        for canonical, alias_list in aliases.items()
        for alias in alias_list
    }

    resolved = {}

    for key, value in kwargs.items():
        canonical = alias_to_canonical.get(key, key)
        resolved[canonical] = value

    return resolved
