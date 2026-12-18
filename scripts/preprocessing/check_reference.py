"""Independent parity check against the project's trusted, pinned schema-v5 snapshot.

Use the three older exports in their own file order. Only the CSV reader boundary
is adapted. No full-release integrity claim or mock release directories are used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from abi_aki.exports import cohort, path, check
from abi_aki.data_audit import write_json
from abi_aki.config import load_config

BASE = "d348dfee38272d9e6dcdf0b90c9b373b7094fb1e"


def source(root, relative):
    name = relative.split("/")[-1].split(".")[0]
    p = path(root, name)
    return p.with_name(p.name.replace("_expanded", ""))


def read(root, relative, columns=None):
    return pd.read_csv(source(root, relative), usecols=columns, low_memory=False)


def chunks(root, relative, key, ids, columns, chunk_size, itemids=None):
    for d in pd.read_csv(source(root, relative), chunksize=chunk_size, low_memory=False):
        # Normalize the BigQuery representation before the release reader.
        # Otherwise pandas infers whole seconds and discards valid microseconds.
        for col in ["charttime", "starttime", "endtime", "storetime"]:
            if col in d:
                d[col] = pd.to_datetime(d[col], format="mixed")
        if "source_hadm_id" in d:
            d["hadm_id"] = d.source_hadm_id
        if itemids is not None:
            d = d[d.itemid.isin(itemids)]
        yield d.loc[d[key].isin(ids), columns].copy()


def reference_batch(c, events, cfg):
    from reference.features import build_features
    from reference.labels import build_labels

    return build_features(c, events, cfg), build_labels(c, events, cfg)


def main(out):
    cfg = load_config("configs/original.json")
    root = cfg["data_root"]
    c = cohort(root)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pkg = Path(tmp) / "reference"
        pkg.mkdir()
        (pkg / "__init__.py").touch()
        for name in ["events.py", "features.py", "labels.py"]:
            (pkg / name).write_bytes(subprocess.check_output(["git", "show", BASE + ":abi_aki/" + name]))
        sys.path.insert(0, str(Path(tmp).resolve()))
        from reference import events as ref

        ref.read_table = read
        ref.filtered_chunks = chunks
        events = ref.extract_events(root, c, cfg)
        groups = {k: dict(tuple(d.groupby(d.stay_id % 32))) for k, d in events.items() if k != "mapping"}
        with ProcessPoolExecutor(max_workers=5) as pool:
            jobs = []
            for i, part in c.groupby(c.stay_id % 32):
                tables = {k: g.get(i, events[k].iloc[:0]) for k, g in groups.items()}
                jobs.append(pool.submit(reference_batch, part, dict(tables, mapping=events["mapping"]), cfg))
            results = [j.result() for j in jobs]
        report = dict(
            reference=BASE, candidates=len(c), input="older Q02/Q03/Q07 files in original export order"
        )
        for name, parts in zip(["features", "labels"], zip(*results)):
            a = pd.concat(parts).set_index("stay_id").sort_index()
            b = (
                pd.read_csv(out / "intermediate" / (name + ".csv"), float_precision="round_trip")
                .set_index("stay_id")
                .sort_index()
            )
            check(a.index.equals(b.index), "Reference stay mismatch")
            differences = {}
            for k in a:
                left, right = a[k].replace("", None), b[k]
                if pd.api.types.is_numeric_dtype(left):
                    import numpy as np

                    same = np.isclose(
                        left.astype(float), right.astype(float), rtol=1e-12, atol=1e-12, equal_nan=True
                    )
                else:
                    same = left.eq(right) | (left.isna() & right.isna())
                if not same.all():
                    differences[k] = int((~same).sum())
            report[name] = dict(columns=len(a.columns), differences=differences)
        write_json(out / "metadata/reference_parity.json", report)
        print(report)
        check(
            not any(report[k]["differences"] for k in ["features", "labels"]), "Review aggregate differences"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
