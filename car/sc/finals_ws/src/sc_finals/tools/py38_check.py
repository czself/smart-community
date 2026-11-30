"""Python 3.8 check (ROS Noetic ships 3.8; this machine has no 3.8 interpreter).

  python3 py38_check.py <file or directory> ...     exit 0 = all clean

1. the grammar must parse with ast feature_version (3, 8) (catches match, except*, ...);
2. a scan for common 3.9+ library use that parses fine but fails at run time on 3.8:
   dict merge with `|` on dict literals / dict(), str.removeprefix/removesuffix,
   functools.cache, zip(strict=), builtin generics or `X | Y` in annotations without
   `from __future__ import annotations`, and a few newer stdlib names.
"""
import ast
import os
import sys

NEW_ATTRS = {'removeprefix': '3.9', 'removesuffix': '3.9', 'bit_count': '3.10', 'is_relative_to': '3.9',
             'with_stem': '3.9', 'randbytes': '3.9', 'to_thread': '3.9', 'pairwise': '3.10', 'lcm': '3.9',
             'nextafter': '3.9', 'ulp': '3.9', 'waitstatus_to_exitcode': '3.9', 'cache': '3.9'}
GENERICS = {'list', 'dict', 'tuple', 'set', 'frozenset', 'type'}


def is_dict(node):
    return isinstance(node, (ast.Dict, ast.DictComp)) or (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict')


def annotation_problems(node):
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in GENERICS:
            out.append('builtin generic %s[...] in an annotation needs 3.9' % sub.value.id)
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
            out.append('X | Y in an annotation needs 3.10')
    return out


def check_source(src, name):
    try:
        tree = ast.parse(src, name, feature_version=(3, 8))
    except SyntaxError as e:
        return ['%s:%s: not Python 3.8 grammar: %s' % (name, e.lineno, e.msg)]
    future = any(isinstance(n, ast.ImportFrom) and n.module == '__future__' and
                 any(a.name == 'annotations' for a in n.names) for n in tree.body)
    problems = []

    def add(node, text):
        problems.append('%s:%d: %s' % (name, getattr(node, 'lineno', 0), text))

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr) and (is_dict(node.left) or is_dict(node.right)):
            add(node, 'dict merge with | needs 3.9 (use dict(a, **b) or {**a, **b})')
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr) and is_dict(node.value):
            add(node, 'dict |= needs 3.9 (use .update())')
        elif isinstance(node, ast.Attribute) and node.attr in NEW_ATTRS:
            add(node, '.%s needs %s' % (node.attr, NEW_ATTRS[node.attr]))
        elif isinstance(node, ast.ImportFrom) and node.module == 'functools' and any(a.name == 'cache' for a in node.names):
            add(node, 'functools.cache needs 3.9 (use lru_cache(maxsize=None))')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'zip' and \
                any(k.arg == 'strict' for k in node.keywords):
            add(node, 'zip(strict=) needs 3.10')
        if not future:
            anns = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns = [a.annotation for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs]
                anns += [node.returns, node.args.vararg and node.args.vararg.annotation,
                         node.args.kwarg and node.args.kwarg.annotation]
            elif isinstance(node, ast.AnnAssign):
                anns = [node.annotation]
            for ann in anns:
                if ann is not None:
                    for text in annotation_problems(ann):
                        add(ann, text)
    return problems


def files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if d != '__pycache__']
                for n in sorted(names):
                    if n.endswith('.py'):
                        yield os.path.join(root, n)
        else:
            yield p


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    problems, count = [], 0
    for path in files(argv):
        count += 1
        with open(path, encoding='utf-8') as f:
            problems += check_source(f.read(), path)
    for p in problems:
        print(p)
    print('py38_check: %d file(s), %d problem(s)' % (count, len(problems)))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
