"""Example entry point: load every dataset and print quality reports + summary.

Usage
-----
Set ``DATA_ROOTS`` to the local directories where each dataset is stored, then::

    python -m dataset_loader.main
"""

from __future__ import annotations

import logging

from . import LOADERS, build_summary, common, concatenate_datasets

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Adjust these paths to your local download locations.
DATA_ROOTS = {
    "denso": "data/denso",
    "zhang2020": "data/zhang2020",
    "niri2023": "data/niri2023",
    "buchicchio2023": "data/buchicchio2023",
    "stanford": "data/stanford",
    "kit228": "data/kit228",
}


def main() -> None:
    dfs: dict = {}
    for key, root in DATA_ROOTS.items():
        print(f"\n--- Loading {key} from {root} ---")
        try:
            dfs[key] = LOADERS[key](root)
            common.quality_report(dfs[key], key)
        except FileNotFoundError as exc:
            print(f"[SKIP] {key}: {exc}")
        except common.DataFormatError as exc:
            print(f"[SKIP] {key}: {exc}")

    if not dfs:
        print("No datasets loaded. Set DATA_ROOTS to valid directories.")
        return

    df_all = concatenate_datasets(dfs)
    print("\n\n===== Concatenated DataFrame =====")
    print(f"Shape: {df_all.shape}")
    print(f"Columns: {list(df_all.columns)}")
    print("\nMissing values (NaN):")
    print(df_all.isna().sum())
    print('\n"/" counts:')
    print(df_all.eq("/").sum())

    print("\n\n===== Summary =====")
    print(build_summary(dfs).to_string(index=False))


if __name__ == "__main__":
    main()
