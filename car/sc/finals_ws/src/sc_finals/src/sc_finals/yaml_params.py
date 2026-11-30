"""Small, formatting-preserving editor for single-line mission points."""

import json
import math
import re


_KEYWORDS = frozenset("yes no true false null on off y n ~".split())
_NUMBER = re.compile(
    r"^[+-]?(?:"
    r"(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)(?:[eE][+-]?[0-9_]+)?"
    r"|0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+"
    r"|\.?(?:inf|nan))$",
    re.IGNORECASE,
)


def dump_flow(value):
    """Serialize supported values as YAML flow-style text."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite floats are not supported")
        return repr(round(value, 4))
    if isinstance(value, str):
        quoted = (
            not value
            or value.strip() != value
            or any(c in value for c in ":#,[ ]{}'\"\r\n".replace(" ", ""))
            or value[:1] in "-?!&*|>%@~`"
            or value.lower() in _KEYWORDS
            or _NUMBER.fullmatch(value) is not None
        )
        return "'" + value.replace("'", "''") + "'" if quoted else value
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(dump_flow(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(
            dump_flow(str(key)) + ": " + dump_flow(item)
            for key, item in value.items()
        ) + "}"
    raise ValueError("Unsupported value type: " + type(value).__name__)


def _events(text):
    """Yield unquoted character positions with their enclosing depth."""
    stack = []
    quote = None
    i = 0
    while i < len(text):
        char = text[i]
        if quote is not None:
            if quote == '"' and char == "\\":
                i += 2
                continue
            if char == quote:
                if quote == "'" and i + 1 < len(text) and text[i + 1] == "'":
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if char in "'\"":
            quote = char
        else:
            depth = len(stack)
            if char in "[{":
                stack.append(char)
            elif char in "]}":
                if not stack or stack.pop() != {"]": "[", "}": "{"}[char]:
                    raise ValueError("Mismatched flow brackets")
            yield i, char, depth
        i += 1
    if quote is not None or stack:
        raise ValueError("Unterminated quote or flow collection")


def _split(text, delimiter):
    positions = [
        i for i, char, depth in _events(text)
        if char == delimiter and depth == 0
    ]
    result = []
    start = 0
    for i in positions:
        result.append(text[start:i])
        start = i + 1
    result.append(text[start:])
    return result


def _mapping(text):
    text = text.strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise ValueError("Expected a flow mapping")
    # Validate the whole collection, not merely its interior.
    for i, char, depth in _events(text):
        if char == "}" and depth == 1 and i != len(text) - 1:
            raise ValueError("Trailing content after flow mapping")
    interior = text[1:-1]
    if not interior.strip():
        return []
    result = []
    items = _split(interior, ",")
    for index, item in enumerate(items):
        if not item.strip() and index == len(items) - 1:
            continue
        colons = [
            i for i, char, depth in _events(item)
            if char == ":" and depth == 0
        ]
        if not colons:
            raise ValueError("Expected mapping key and value")
        pos = colons[0]
        key, value = item[:pos].strip(), item[pos + 1:].strip()
        if not key or not value:
            raise ValueError("Empty mapping key or value")
        result.append((key, value))
    return result


def _key(text):
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1].replace("''", "'")
    if text.startswith('"') and text.endswith('"'):
        try:
            return json.loads(text)
        except ValueError:
            raise ValueError("Invalid quoted mapping key")
    return text


def _join(pairs):
    return "{" + ", ".join(k + ": " + v for k, v in pairs) + "}"


def _edit_line(line, match, updates):
    prefix = match.group(0)
    rest = line[match.end():]
    if not rest.startswith("{"):
        raise ValueError("Point must be a single-line flow mapping")
    end = None
    for i, char, depth in _events(rest):
        if char == "}" and depth == 1:
            end = i + 1
            break
    if end is None:
        raise ValueError("Unterminated point mapping")
    suffix = rest[end:]
    if not re.fullmatch(r"[ \t]*(?:#[^\r\n]*)?(?:\r\n|\n|\r)?", suffix):
        raise ValueError("Unexpected content after point mapping")
    pairs = _mapping(rest[:end])
    params_index = next(
        (i for i, (k, v) in enumerate(pairs) if _key(k) == "params"),
        None,
    )
    params = [] if params_index is None else _mapping(pairs[params_index][1])
    modified = False
    for key, value in updates.items():
        key = str(key)
        index = next(
            (i for i, (k, v) in enumerate(params) if _key(k) == key), None
        )
        if value is None:
            if index is not None:
                del params[index]
                modified = True
        else:
            rendered = dump_flow(value)
            if index is None:
                params.append((dump_flow(key), rendered))
                modified = True
            elif params[index][1] != rendered:
                params[index] = (params[index][0], rendered)
                modified = True
    if not modified:
        return line
    if params_index is not None:
        if params:
            pairs[params_index] = (pairs[params_index][0], _join(params))
        else:
            del pairs[params_index]
    elif params:
        insert_at = next(
            (i + 1 for i, (k, v) in enumerate(pairs) if _key(k) == "tasks"),
            len(pairs),
        )
        pairs.insert(insert_at, ("params", _join(params)))
    return prefix + _join(pairs) + suffix


def set_params(text: str, point: str, updates: dict) -> str:
    """Update only the named point's params in the top-level points section."""
    lines = text.splitlines(keepends=True)
    in_points = False
    pattern = re.compile(r"^[ \t]+" + re.escape(point) + r":[ \t]*")
    for index, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] not in " \t\r\n":
            in_points = bool(
                re.fullmatch(r"points:[ \t]*(?:#[^\r\n]*)?(?:\r\n|\n|\r)?", line)
            )
            continue
        if not in_points:
            continue
        match = pattern.match(line)
        if match is not None:
            lines[index] = _edit_line(line, match, updates)
            return "".join(lines)
    raise KeyError(point)
