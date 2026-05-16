from typing import Sequence


def normalize_pair(value) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)

    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])

    raise ValueError("Expected int or length-2 tuple/list.")


def format_sequence(values: Sequence[int]) -> str:
    return "[" + ",".join(str(int(v)) for v in values) + "]"


def format_shape(shape: Sequence[int]) -> str:
    return "(" + ",".join(str(int(v)) for v in shape) + ")"
