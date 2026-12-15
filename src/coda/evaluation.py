"""Locked evaluation on matched prompt–seed pairs."""

import importlib
import json

import numpy as np
import torch

from .collection import TEST_METHODS, media_path, observations
from .data import atomic, read_json, save, sha


def paired_summary(pairs, draws=10000, seed=3109):
    """Pairs have shape [prompt, replicate, method]. Resample whole prompts."""
    values = np.asarray(pairs, dtype=float)
    if (
        values.ndim != 3
        or values.shape[-1] != 2
        or not values.size
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected complete finite pairs for both methods")
    differences = (values[:, :, 1] - values[:, :, 0]).mean(1)
    indices = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    interval = np.quantile(differences[indices].mean(1), [0.025, 0.975])
    return dict(
        uniform=float(values[:, :, 0].mean()),
        CODA=float(values[:, :, 1].mean()),
        difference=float(differences.mean()),
        ci95=interval.tolist(),
    )


def evaluate_vbench(run):
    """Use VBench's dimension implementations and original prompt annotations."""
    from constant import TASK_INFO
    from vbench.utils import init_submodules

    test = list(observations(run, True))
    for task in TASK_INFO:
        dimension = task.replace(" ", "_")
        modules = init_submodules([dimension], local=True, read_frame=False)[dimension]
        compute = getattr(importlib.import_module("vbench." + dimension), "compute_" + dimension)
        for index, method in enumerate(TEST_METHODS):
            folder = run.root / "vbench" / method
            metadata = []
            hashes = []
            for row, group, records in test:
                info = row["vbench_info"]
                if dimension in info["dimension"]:
                    metadata.append(
                        dict(info, video_list=[str(media_path(group, method, True).resolve())])
                    )
                    hashes.append(records[index]["sha256"])
            if not metadata:
                raise ValueError(f"No clips for {dimension}")
            target = folder / (dimension + ".json")
            if target.exists():
                if read_json(target)["hashes"] != hashes:
                    raise ValueError("VBench inputs changed")
                continue
            path = folder / (dimension + "-inputs.json")
            save(path, metadata)
            score, details = compute(str(path), torch.device("cuda"), modules)
            save(
                target,
                dict(score=float(score), requested=len(hashes), scored=len(details), hashes=hashes),
            )


def vbench_summary(run, test):
    from cal_final_score import (
        get_final_score,
        get_nomalized_score,
        get_quality_score,
        get_semantic_score,
    )
    from constant import TASK_INFO

    scores = {}
    for index, method in enumerate(TEST_METHODS):
        raw = {}
        coverage = {}
        for task in TASK_INFO:
            dimension = task.replace(" ", "_")
            result = read_json(run.root / "vbench" / method / (dimension + ".json"))
            hashes = [
                records[index]["sha256"]
                for row, _, records in test
                if dimension in row["vbench_info"]["dimension"]
            ]
            if result["hashes"] != hashes:
                raise ValueError("VBench scores and generated clips differ")
            raw[task] = result["score"]
            coverage[task] = [result["scored"], result["requested"]]
        normalized = get_nomalized_score(raw)
        quality = get_quality_score(normalized)
        semantic = get_semantic_score(normalized)
        scores[method] = dict(
            total=float(get_final_score(quality, semantic)),
            quality=float(quality),
            semantic=float(semantic),
            dimensions=raw,
            coverage=coverage,
        )
    return scores


def report(run):
    test = list(observations(run, True))
    # Canonical prompt order makes the seeded bootstrap independent of manifest order.
    pairs = sorted(test, key=lambda group: group[0]["prompt_id"])
    settings = run.settings
    metrics = {}
    names = ["Overall"] if settings.video else ["PickScore", "VQAScore", "CLIPScore"]
    for name in names:
        values = [[rec["metrics"][name] for rec in records] for _, _, records in pairs]
        metrics[name] = paired_summary(
            np.asarray(values).reshape(settings.test, len(settings.seeds), 2)
        )
    result = dict(metrics=metrics, policy_sha256=sha(run.policy_path()), manifest=run.digest)
    if settings.video:
        result["vbench"] = vbench_summary(run, test)
    with atomic(run.root / "observations.jsonl") as temp:
        with temp.open("w", encoding="utf-8") as stream:
            for groups in (observations(run), test):
                for _, _, records in groups:
                    for record in records:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
    save(run.root / "report.json", result)
    return result
