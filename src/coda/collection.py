"""Collect, score and validate complete prompt–latent comparison groups."""

import hashlib

import numpy as np
import torch

from .adapters import make_adapter
from .conditioning import PROFILES, features
from .data import atomic, read_json, save, sha
from .density import decode
from .objectives import loo
from .policy import CODAPolicy
from .references import reference_group, reference_names
from .rewards import scorer
from .training import Table, fit

TEST_METHODS = ("uniform", "CODA")


def save_video(path, frames, fps):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def media_path(folder, method, video):
    return folder / (method + (".mp4" if video else ".png"))


def collect(run, assets_path, test=False, *, device="cuda"):
    settings = run.settings
    profile = PROFILES[settings.backbone]
    policy_path = run.policy_path() if test else None
    policy = CODAPolicy.from_pretrained(policy_path, device) if test else None
    binding = dict(
        manifest=run.digest, assets=sha(assets_path), policy=sha(policy_path) if test else None
    )
    asset_record = run.root / "assets.json"
    if asset_record.exists() and read_json(asset_record)["sha256"] != binding["assets"]:
        raise ValueError("Asset manifest changed within this run")
    save(asset_record, {"sha256": binding["assets"]})
    adapter = make_adapter(settings.backbone, settings.solver, read_json(assets_path))
    for row, seed, folder in run.groups(test):
        text = adapter.encode(row["prompt"])
        rng = torch.Generator(device=device).manual_seed(seed)
        dtype = torch.bfloat16 if settings.backbone == "sd35" else torch.float32
        noise = torch.randn(profile.latent_shape, device=device, generator=rng, dtype=dtype)
        noise_hash = hashlib.sha256(noise.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        condition = features(settings.backbone, text, noise, settings.solver, settings.nfe)
        feature_path = folder / "condition.npy"
        if feature_path.exists():
            if not np.array_equal(condition, np.load(feature_path)):
                raise ValueError(f"Condition changed in {folder}")
        else:
            with atomic(feature_path) as temp:
                np.save(temp, condition)
        condition_hash = sha(feature_path)
        if test:
            predicted, _ = policy.allocation(text, noise, settings.solver, settings.nfe)
            masses = (np.asarray(run.manifest["pool"]["uniform"][0]), predicted)
        else:
            masses = reference_group(run.manifest["pool"], row["refs"], settings.nfe)
        methods = TEST_METHODS if test else reference_names(run.manifest["pool"])
        for method, mass in zip(methods, masses, strict=True):
            grid = decode(mass, settings.nfe)
            identity = dict(
                **binding,
                prompt_id=row["prompt_id"],
                seed=seed,
                split=row["split"],
                method=method,
                x0_sha256=noise_hash,
                condition_sha256=condition_hash,
                mass=mass.tolist(),
                grid=grid.tolist(),
            )
            media = media_path(folder, method, settings.video)
            receipt = folder / (method + ".json")
            if receipt.exists():
                existing = read_json(receipt)
                if identity != existing["identity"] or sha(media) != existing["sha256"]:
                    raise ValueError(f"Generation inputs or output changed in {folder}")
                continue
            if settings.video:
                output, trace = adapter.sample(noise.clone(), grid, seed)
            else:
                output, trace = adapter.sample(noise.clone(), grid)
            validate_trace(trace, settings)
            with atomic(media) as temp:
                if settings.video:
                    save_video(temp, output, 24 if settings.backbone == "wan22" else 16)
                else:
                    output.save(temp, format="PNG")
            save(receipt, dict(identity=identity, trace=trace, sha256=sha(media)))


def validate_trace(trace, settings):
    if trace["realized_nfe"] != settings.nfe or trace["backbone_forwards"] != settings.nfe * (
        2 if settings.video else 1
    ):
        raise ValueError("Unexpected NFE or backbone forward count")
    times = np.asarray(trace["model_times"])
    if len(times) != settings.nfe or not np.isfinite(times).all() or not np.all(np.diff(times) < 0):
        raise ValueError("Invalid executed model times")


def receipts(run, row, seed, folder, policy_hash):
    test = row["split"] == "test"
    records = []
    condition_hash = sha(folder / "condition.npy")
    methods = TEST_METHODS if test else reference_names(run.manifest["pool"])
    for method in methods:
        record = read_json(folder / (method + ".json"))
        identity = record["identity"]
        expected = dict(
            prompt_id=row["prompt_id"],
            seed=seed,
            split=row["split"],
            method=method,
            condition_sha256=condition_hash,
            manifest=run.digest,
            policy=policy_hash,
        )
        if any(identity[k] != v for k, v in expected.items()):
            raise ValueError(f"Unmatched metadata in {folder}")
        path = media_path(folder, method, run.settings.video)
        if sha(path) != record["sha256"]:
            raise ValueError(f"Modified media {path}")
        if method != "CODA":
            mass = run.manifest["pool"][method][row["refs"][method]]
            if identity["mass"] != mass:
                raise ValueError("Reference assignment differs from manifest")
        if identity["grid"] != decode(identity["mass"], run.settings.nfe).tolist():
            raise ValueError("Grid differs from its reference masses")
        validate_trace(record["trace"], run.settings)
        records.append(record)
    if len({r["identity"]["x0_sha256"] for r in records}) != 1:
        raise ValueError("Group contains unpaired starting latents")
    if not test and len({tuple(r["trace"]["model_times"]) for r in records}) != len(methods):
        raise ValueError("Duplicate executed reference grids")
    return records


def score(run, assets_path, test=False):
    policy_hash = sha(run.policy_path()) if test else None
    asset_hash = sha(assets_path)
    model = scorer(run.settings.video, read_json(assets_path), test)
    for row, seed, folder in run.groups(test):
        records = receipts(run, row, seed, folder, policy_hash)
        if any(r["identity"]["assets"] != asset_hash for r in records):
            raise ValueError("Use the same asset manifest for generation and scoring")
        target = folder / "scores.json"
        hashes = [r["sha256"] for r in records]
        if target.exists():
            if read_json(target)["hashes"] != hashes:
                raise ValueError("Scored media changed")
            continue
        paths = [media_path(folder, r["identity"]["method"], run.settings.video) for r in records]
        metrics = model.measure(row["prompt"], paths)
        result = dict(hashes=hashes, metrics=metrics)
        if not test:
            rewards = np.array([m[run.settings.reward] for m in metrics])
            advantages = loo(rewards)
            if len(rewards) != len(records) or not np.isclose(advantages.sum(), 0, atol=1e-9):
                raise ValueError("Incomplete group or invalid advantages")
            result["advantages"] = advantages.tolist()
        save(target, result)


def observations(run, test=False):
    policy_hash = sha(run.policy_path()) if test else None
    asset_hash = read_json(run.root / "assets.json")["sha256"]
    for row, seed, folder in run.groups(test):
        records = receipts(run, row, seed, folder, policy_hash)
        scores = read_json(folder / "scores.json")
        if scores["hashes"] != [r["sha256"] for r in records]:
            raise ValueError("Scores do not match the generated media")
        for record, metrics in zip(records, scores["metrics"], strict=True):
            if record["identity"]["assets"] != asset_hash:
                raise ValueError("Inconsistent assets across comparisons")
            record["metrics"] = metrics
        if not test:
            rewards = np.array([record["metrics"][run.settings.reward] for record in records])
            if not np.allclose(loo(rewards), scores["advantages"], atol=1e-9, rtol=0):
                raise ValueError("Inconsistent leave-one-out labels")
        yield row, folder, records


def train(run, device):
    groups = {"train": [], "validation": []}
    digest = hashlib.sha256()
    for row, folder, records in observations(run):
        digest.update(sha(folder / "scores.json").encode())
        digest.update(sha(folder / "condition.npy").encode())
        masses = [r["identity"]["mass"] for r in records]
        rewards = [r["metrics"][run.settings.reward] for r in records]
        groups[row["split"]].append((folder / "condition.npy", masses, rewards))

    def table(rows):
        paths, masses, rewards = zip(*rows, strict=True)
        conditions = np.stack([np.load(path) for path in paths])
        return Table(
            torch.as_tensor(conditions, device=device, dtype=torch.float32),
            torch.as_tensor(np.asarray(masses), device=device, dtype=torch.float32),
            torch.as_tensor(np.asarray(rewards), device=device, dtype=torch.float32),
        )

    return fit(
        table(groups["train"]),
        table(groups["validation"]),
        run.settings,
        run.root / "fit",
        manifest=run.digest,
        evidence=digest.hexdigest(),
    )
