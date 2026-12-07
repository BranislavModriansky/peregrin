from decimal import Context
import math


@staticmethod
def round_to_sigfigs(x: int | float, sigfigs: int = 5) -> float:
    """
    Round a number to a given number of significant figures.

    Parameters
    ----------
    x : int | float
        The value to round.
    sigfigs : int
        Number of significant figures (default = 5).

    Returns
    -------
    float or None
        Rounded value, or None if input is None.
    """
    from ..messages import log
    try:
        x = float(x)
    except Exception as e:
        log(f"Error converting {x} to float: {str(e)}", class_='TypeError')
        return

    if math.isnan(x) or math.isinf(x):
        return x

    if x == 0.0:
        return 0.0

    # Set the precision for the conversion
    ctx = Context(prec=sigfigs)
    # Convert to string first to avoid floating-point inaccuracies
    d = ctx.create_decimal(repr(x))
    return float(d)


def clamp(value: float, min: float = 0.0, max: float = 1.0, **kw) -> float:
    """ 
    Clamp a value. 
    
    Parameters
    ----------
    value : float
        The value to clamp.
    min : float
        Minimum allowed value (default = 0.0).
    max : float
        Maximum allowed value (default = 1.0).
    
        *Additional keyword arguments:*

    class_ : str, default None
        Logging class.
    fmt : str, default 'info'
        Logging format.

    Returns
    -------
    float
        Clamped value.
    """
    if not (min <= value <= max):

        if value < min:
            clamped = min
        else:
            clamped = max

        log(f"{value} out of {min}-{max} range. Clamping to {clamped}.", 
            class_ = kw.get('class', None),
            fmt = kw.get('fmt', 'info'))

        return clamped

    return value
