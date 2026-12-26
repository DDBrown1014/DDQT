"""Fetch only the two approved XAU/USD years and the two public L1 samples."""

import argparse
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

GOLD = {
    2023: ("cb5bc39ec690ea3eea6f78fc89fb345245b0a2e5", 36_416_740),
    2024: ("904bd12e3eb9077a7fc28d6d17ec69f103f32983", 56_217_145),
}
STOCKS = ("BAC", "CVX")
MICROPRICE = "4e5f29a843cb59f82bf3c64b0725642792048124"
RAW = "https://raw.githubusercontent.com/"
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "sha256.txt"


def gold_name(year, week):
    if year not in GOLD or week not in range(1, 54):
        raise ValueError("Not in study")
    return f"XAUUSD_{year}_w{week:02d}.csv.gz"


def stock_name(symbol):
    if symbol not in STOCKS:
        raise ValueError("Not in study")
    return f"{symbol}_20110301_20110331.csv"


def urls():
    for year, (rev, _) in GOLD.items():
        for week in range(1, 54):
            name = gold_name(year, week)
            yield name, f"{RAW}Touhid-HZ/xauusd-tick-data-{year}/{rev}/data/tick/{name}"
    for symbol in STOCKS:
        name = stock_name(symbol)
        yield name, f"{RAW}sstoikov/microprice/{MICROPRICE}/{name}"


def data_dir(folder):
    root = Path(folder).resolve()
    if root.is_relative_to(HERE.parents[1]):
        raise ValueError("Keep quotes outside the repository")
    return root


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    entries = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        sha, name = line.split()
        if name in entries or len(bytes.fromhex(sha)) != 32:
            raise ValueError(name)
        entries[name] = sha
    if entries.keys() != dict(urls()).keys():
        raise ValueError("Incomplete or unexpected manifest")
    return entries


def checked(root, name, expected):
    path = root / name
    if path.is_symlink() or not path.is_file() or digest(path) != expected[name]:
        raise ValueError(f"Missing file or hash mismatch: {name}")
    return path


def save(path, data, expected):
    if not data or len(data) > 24_000_000 or (path.suffix == ".gz" and data[:2] != b"\x1f\x8b"):
        raise ValueError(f"Bad payload: {path.name}")
    if expected and hashlib.sha256(data).hexdigest() != expected[path.name]:
        raise ValueError(f"Bad digest: {path.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        path.hardlink_to(tmp.name)  # No overwrite.


def from_archive(root, year, expected):
    rev = GOLD[year][0]
    prefix = f"xauusd-tick-data-{year}-{rev}/data/tick/"
    wanted = {prefix + gold_name(year, w): gold_name(year, w) for w in range(1, 54)}
    with tarfile.open(root / f"src{year}.tar.gz", mode="r|gz") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            if not member.isfile() or member.size > 24_000_000:
                raise ValueError(member.name)
            name = wanted.pop(member.name)
            path = root / name
            with archive.extractfile(member) as src:
                data = src.read()
            if path.exists():
                if path.is_symlink() or digest(path) != hashlib.sha256(data).hexdigest():
                    raise ValueError(f"Archive mismatch: {name}")
            else:
                save(path, data, expected)
    if wanted:
        raise ValueError(f"Missing {len(wanted)} weeks")


def fetch(path, url, expected):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status} for {path.name}")
                data = response.read(24_000_001)
            break
        except urllib.error.HTTPError as err:
            delay = err.headers.get("Retry-After", "0")
            if err.code not in {502, 503, 504} or attempt == 3 or not delay.isdigit():
                raise
            print(f"HTTP {err.code} for {path.name}, retrying", file=sys.stderr)
            time.sleep(max(2 ** (attempt + 1), int(delay)))
    save(path, data, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--archives", action="store_true", help="Read local srcYYYY.tar.gz first")
    args = parser.parse_args()
    root = data_dir(args.folder)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = manifest()
    if args.archives:
        for year in GOLD:
            from_archive(root, year, expected)
    for name, url in urls():
        path = root / name
        if not path.exists():
            fetch(path, url, expected)
        checked(root, name, expected)
        print(expected[name], name, sep="  ", flush=True)


if __name__ == "__main__":
    main()
