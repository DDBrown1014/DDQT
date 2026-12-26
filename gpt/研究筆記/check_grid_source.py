"""Check the pinned DGT example's call signatures. Never import or execute it."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import urllib.request

REPO = "colachenkc/Dynamic-Grid-Trading"
REV = "1cbfed11f398e797a6aeebe6cade0f0970f2096c"
HASHES = {
    "dgt_backtest.py": "37670fb1fd47356ab7c295c452cd0d359b6895deca13d904c10652e7c9c958b5",
    "grid_logic.py": "69d167aed4957aaddef2fd18832b1ea459da2000ab043221813bebb3d8d14baa",
}


def parse(name, folder=None):
    if folder is not None:
        raw = (folder / name).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{REPO}/{REV}/src/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read(100_000)
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected upstream source: {name}")
    return ast.parse(raw, filename=name)


def conflicts(runner, functions):
    defs = {f.name: f for f in functions.body if isinstance(f, ast.FunctionDef)}
    for call in ast.walk(runner):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id not in defs:
            continue
        func = defs[call.func.id]
        params = func.args
        names = [a.arg for a in params.args + params.kwonlyargs]
        extra = sorted({k.arg for k in call.keywords} - set(names))
        if len(call.args) > len(params.args) and params.vararg is None:
            yield f"{func.name} L{call.lineno} -> L{func.lineno}: {len(call.args)} positional, accepts {len(params.args)}"
        if extra and params.kwarg is None:
            yield f"{func.name} L{call.lineno} -> L{func.lineno}: unexpected {', '.join(extra)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, help="Optional local copy of the pinned src/ folder")
    folder = parser.parse_args().src
    findings = sorted(conflicts(parse("dgt_backtest.py", folder), parse("grid_logic.py", folder)))
    for message in findings:
        print(message)
    if len(findings) != 2:
        raise RuntimeError("Unexpected result, check the upstream revision")


if __name__ == "__main__":
    main()
