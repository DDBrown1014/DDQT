"""Check fixed GitHub fixtures. Pass --download to fetch only missing samples."""

import argparse
from pathlib import Path

from fsd_check import FILES
from sources import RAW, checked, data_dir, fetch

QUARTERS = (
    "HansjoergW/sec-fincancial-statement-data-set/"
    "af83c24f999109322d01b4980d207eec67bc749e/tests/_testdata/zip/"
)
EXAMPLES = {
    "apple": (
        "mihir-gonsalves/OpenValuation/300147ae79c40768a356aa02f798e8b4b39815e2/"
        "backend/tests/fixtures/aapl_CIK0000320193.json",
        "31f9ab4398402faabc733178497af89dbf94dd5038c6e36d4c894317de8a4647",
    ),
    "apple_report": (
        "n3wang/ranw_custom/cb5017c751e21d8931c40bddaa98015fca11e16d/"
        "TKzip/Q4/20211029_10-K_edgar_data_320193_0000320193-21-000105.txt",
        "a0e8b880a699681ed3145dfac6af9ca85cb1d4ac9d4214d2c2692b67580e0730",
    ),
    "ies": (
        "dgunning/edgartools/5358cd4954229c9c53265455898c3b9008ef3f21/"
        "tests/fixtures/entity/ies_netincome_companyfacts.json",
        "d594275648b131ed8ae4a61881b234450c00bde35005872ffc635b75e431add3",
    ),
    "ies_report": (
        "n3wang/ranw_custom/cb5017c751e21d8931c40bddaa98015fca11e16d/"
        "TKzip/Q4/20211203_10-K_edgar_data_1048268_0001048268-21-000162.txt",
        "2614d560c37a7d51128f89044dd234d8e5983eeef5b52e2db7b8fd1099c5146f",
    ),
    "submission": (
        "dgunning/edgartools/5358cd4954229c9c53265455898c3b9008ef3f21/"
        "data/company_submission.json",
        "f6982120e319500d790ab38ca2f03b3c7cf97ed23bc0cd6f5051e1b6d0fb626f",
    ),
    "snow": (
        "dgunning/edgartools/5358cd4954229c9c53265455898c3b9008ef3f21/"
        "tests/fixtures/entity/snow_facts.json",
        "d6c295ab77f0210364a9eed4cfabc67f8ad482040646a6293c2937391952e10d",
    ),
    "mastercard": (
        "dgunning/edgartools/5358cd4954229c9c53265455898c3b9008ef3f21/"
        "tests/fixtures/entity/ma_facts.json",
        "eec2f64179fe268380a6f9f4b5e3da53a9c1c5adb988aa31cc40c8372c0d8899",
    ),
    "ifrs": (
        "dgunning/edgartools/5358cd4954229c9c53265455898c3b9008ef3f21/"
        "tests/fixtures/entity/lpa_facts.json",
        "f8acc217ecb7150867e2fa707ac49ad96788c580fb565418267b84b66e8c2c63",
    ),
}


def paths(directory, download=False):
    root = data_dir(directory)
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    catalog = EXAMPLES | {name: (QUARTERS + name, digest) for name, digest in FILES.items()}
    fixtures = {}
    for key, (remote, digest) in catalog.items():
        name = Path(remote).name
        expected = {name: digest}
        if download and not (root / name).exists():
            fetch(root / name, RAW + remote, expected)
        fixtures[key] = checked(root, name, expected)
    return fixtures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(f"{len(paths(args.directory, args.download))} files verified")
