"""Build and evaluate the IJCNN cohort after the development phase."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import shutil
from zipfile import ZipFile

import pandas as pd

import e2_rarity
import meta_des_v4 as v4
import meta_des_v5 as v5


def checked_cohort(protocol, roster, snapshot):
    expected = protocol["cohort"]
    for path, key in ((roster, "roster_sha256"), (snapshot, "snapshot_sha256")):
        if v5.digest(path) != expected[key]:
            raise ValueError(f"Frozen input checksum mismatch: {path.name}")
    with ZipFile(snapshot) as archive:
        if archive.comment.decode() != expected["commit"]:
            raise ValueError("Unexpected Meta-IR commit.")
    frame = pd.read_csv(roster)
    if len(frame) != expected["tasks"] or frame.family.nunique() != expected["families"]:
        raise ValueError("Frozen cohort size mismatch.")
    return frame


def stage_sources(cohort, snapshot, directory):
    directory.mkdir(parents=True, exist_ok=True)
    data = []
    with ZipFile(snapshot) as archive:
        for row in cohort.itertuples():
            path = directory / f"{row.dataset}.csv"
            if path.name != row.dataset + ".csv":
                raise ValueError(f"Invalid dataset name: {row.dataset}")
            payload = archive.read(row.archive_path)
            if hashlib.sha256(payload).hexdigest() != row.sha256:
                raise ValueError(f"CSV checksum mismatch: {row.dataset}")
            path.write_bytes(payload)
            data.append(path)
    v4.base.atomic_json(directory / "source_manifest.json", {
        "sha256": dict(zip(cohort.dataset, cohort.sha256)),
        "family_map": dict(zip(cohort.dataset, cohort.family)),
    })
    return data


def evaluate_replication(design, cohort, snapshot, output):
    output.mkdir(parents=True, exist_ok=False)
    v4_root = output / "frozen_pool"
    v5_root = output / "honest_traces"
    paths = stage_sources(cohort, snapshot, v4_root / "dataset_source")
    _, failures = v4.run_suite(paths, v4_root, v4.V4Config(**design["pool_config"]))
    if failures:
        raise ValueError("Pool generation failed. See the archive failure log.")
    shutil.copytree(v4_root / "dataset_source", v5_root / "dataset_source")
    _, failures = v5.run_suite(v4_root, v5_root, v5.V5Config(**design["v5_config"]))
    if failures:
        raise ValueError("V5 trace generation failed. See the archive failure log.")
    results = output / "evaluation"
    e2_rarity.run(v5_root, results, output / "logged_e2_protocol.json", pilot=False)
    report = json.loads((results / "summary.json").read_text())
    primary = report["primary"]
    n = design["cohort"]["tasks"]
    report["criteria"]["wins"] = primary["wins"] >= ceil(n * 20 / 30)
    report["criteria"]["mae_budget"] = primary["budget_met"] >= ceil(n * 27 / 30)
    lo = report["e3"]["rarity_spearman_ci"][0]
    report["dose_response_confirmed"] = lo is not None and lo > 0
    report["method_criteria_pass"] = all(report["criteria"].values())
    v4.base.atomic_json(results / "ijcnn_decision_metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "roster", "snapshot", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("phase", choices=("stage", "evaluate"))
    args = parser.parse_args()
    design = json.loads(args.protocol.read_text())
    for file, expected in design["implementation_sha256"].items():
        if v5.digest(Path(__file__).resolve().parent / file) != expected:
            raise ValueError(f"Frozen implementation checksum mismatch: {file}")
    cohort = checked_cohort(design, args.roster, args.snapshot)
    if args.phase == "stage":
        args.output.mkdir(parents=True, exist_ok=False)
        stage_sources(cohort, args.snapshot, args.output)
    else:
        evaluate_replication(design, cohort, args.snapshot, args.output)


if __name__ == "__main__":
    main()
