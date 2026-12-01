"""Run once: raw MIMIC-IV -> reusable feature/label/cohort CSV directory.

Example:
  .venv/bin/python preprocess.py --data-root /path/to/mimiciv/2.2 --output-dir artifacts/preprocessed
  # or: export ABI_AKI_DATA_ROOT=/path/to/mimiciv/2.2
"""

import argparse
import json
from pathlib import Path

from abi_aki.config import DATA_ROOT_ENV, PREPROCESS_KEYS, load_config, require_data_root, resolve_data_root
from abi_aki.prepare import prepare
from abi_aki.data_audit import write_json
from abi_aki.readiness import read_training_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON configuration overrides")
    parser.add_argument("--data-root", help=f"MIMIC-IV 2.2 directory containing hosp/, icu/ and SHA256SUMS.txt "
                        f"(default: ${DATA_ROOT_ENV}, else data_root in the config)")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    config = resolve_data_root(load_config(args.config), args.data_root)
    require_data_root(config["data_root"])
    print(f"MIMIC-IV data root: {config['data_root']}", flush=True)
    output = args.output_dir
    status_path = output / "status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("status") == "prepared":
        old_config = json.loads((output / "config.json").read_text())
        if any(config[key] != old_config.get(key) for key in PREPROCESS_KEYS):
            raise ValueError("Existing preprocessing used a different protocol/data root; choose a new output directory")
        required = ["features.csv", "labels.csv", "cohort.csv", "feature_groups.json", "cohort_flow.json", "item_mapping.json", "availability.csv"]
        if not all((output / name).is_file() and (output / name).stat().st_size for name in required):
            raise ValueError("Previous preprocessing is incomplete; choose a new output directory")
        print(f"Reusing completed preprocessing: {output.resolve()}")
        _, readiness = read_training_data(output)
        write_json(output / "training_readiness.json", readiness)
        if not readiness["training_ready"]:
            print(f"WARNING: Extracted data are not trainable: {readiness['supervised_class_counts']}; see {output / 'training_readiness.json'}")
        return
    if prepare(config, output):
        print(f"Preprocessing completed: {output.resolve()}")
    else:
        print(f"SKIPPED: dataset incomplete or cohort unavailable; see {output / 'status.json'}")


if __name__ == "__main__":
    main()
