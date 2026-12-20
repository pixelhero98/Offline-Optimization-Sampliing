"""Portable manifests and paired reference groups."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .conditioning import PROFILES
from .references import STRATA, ReferenceConfig, reference_group, references

SPLITS = ("train", "validation", "test")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, value):
    with atomic(path) as temp:
        temp.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")


def identifier(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Settings:
    backbone: str
    solver: str
    nfe: int
    train: int
    validation: int
    test: int
    seeds: list[int]
    steps: int = 2000
    eta: float = 0.05
    seed: int = 3109
    selection_eta: float = 0.05

    def __post_init__(self):
        if self.backbone not in PROFILES or self.solver not in PROFILES[self.backbone].solvers:
            raise ValueError("Unsupported backbone and solver pair")
        if any(
            type(v) is not int or v < 1
            for v in (self.train, self.validation, self.test, self.nfe, self.steps)
        ):
            raise ValueError("Counts, steps and NFE must be positive integers")
        if (
            not self.seeds
            or any(type(v) is not int for v in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("Use distinct integer replicate seeds")
        for name in ("eta", "selection_eta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def video(self):
        return PROFILES[self.backbone].video

    @property
    def reward(self):
        return "Overall" if self.video else "PickScore"


def canonical(text):
    return " ".join(text.casefold().split())


def select_prompts(settings, source):
    """Select disjoint captions and source IDs, retaining official VBench annotations."""
    if settings.video:
        prompts = {}
        for item in source:
            key = canonical(item["prompt_en"])
            if key in prompts:
                original = prompts[key]
                original["dimension"] = sorted(set(original["dimension"]) | set(item["dimension"]))
                for dim, info in item.get("auxiliary_info", {}).items():
                    if original.setdefault("auxiliary_info", {}).setdefault(dim, info) != info:
                        raise ValueError("Conflicting VBench prompt metadata")
            else:
                prompts[key] = dict(item)
        available = sorted(prompts, key=lambda k: identifier("coda/video/" + k))
        dimensions = sorted({d for p in prompts.values() for d in p["dimension"]})
        for split in reversed(SPLITS):
            counts = dict.fromkeys(dimensions, 0)
            for _ in range(getattr(settings, split)):
                if not available:
                    raise ValueError("Insufficient distinct VBench prompts")
                least = min(dimensions, key=lambda d: (counts[d], identifier(split + d)))
                key = next((k for k in available if least in prompts[k]["dimension"]), available[0])
                available.remove(key)
                item = prompts[key]
                for d in item["dimension"]:
                    counts[d] += 1
                yield dict(
                    split=split,
                    prompt=item["prompt_en"],
                    prompt_id=f"video-{identifier(key):016x}",
                    vbench_info=item,
                )
            if split == "test" and min(counts.values()) == 0:
                raise ValueError("Increase the test size to cover all VBench dimensions")
        return

    seen_ids, seen_captions = set(), set()
    for split in SPLITS:
        candidates = source.get("annotations", source.get(split, []))
        candidates = sorted(
            candidates,
            key=lambda r: identifier(f"coda/{r['image_id']}/{r.get('caption_id', r.get('id'))}"),
        )
        selected = 0
        for item in candidates:
            text = item.get("caption", item.get("prompt", "")).strip()
            image_id = item["image_id"]
            key = canonical(text)
            if not key or image_id in seen_ids or key in seen_captions:
                continue
            seen_ids.add(image_id)
            seen_captions.add(key)
            yield dict(
                split=split,
                prompt=text,
                prompt_id=f"image-{identifier(str(image_id)):016x}",
                image_id=image_id,
                caption_id=item.get("caption_id", item.get("id")),
            )
            selected += 1
            if selected == getattr(settings, split):
                break
        if selected != getattr(settings, split):
            raise ValueError(f"Insufficient disjoint prompts in {split}")


def prepare(run, config, prompts, *, reference_method=None):
    options = read_json(config)
    reference_options = options.pop("references", {})
    if reference_method == "family":
        reference_options = {"method": "family"}
    elif reference_method is not None:
        reference_options["method"] = reference_method
    settings = Settings(**options)
    path = run / "manifest.json"
    previous = read_json(path) if path.exists() else None
    spec = ReferenceConfig(**reference_options)
    manifest = dict(
        settings=asdict(settings),
        prompts_sha256=sha(prompts),
        references=asdict(spec) if spec.method == "mc_w1" else {"method": "family"},
        pooled_shape=list(PROFILES[settings.backbone].pooled_shape),
    )
    if previous is not None and any(previous.get(k) != v for k, v in manifest.items()):
        raise ValueError("Choose a separate run directory for a different experiment")
    records = list(select_prompts(settings, read_json(prompts)))
    pool, menus = references(settings.nfe, settings.train, settings.seed, spec)
    counters = dict.fromkeys(SPLITS, 0)
    for row in records:
        split = row["split"]
        if split == "test":
            row["refs"] = {"uniform": 0}
        elif menus is None:
            row["refs"] = {
                name: (counters[split] + identifier(split + name)) % len(pool[name])
                for name in STRATA
            }
        else:
            choices = menus[split]
            row["refs"] = choices[counters[split] % len(choices)]
        if split != "test":
            reference_group(pool, row["refs"], settings.nfe)
        counters[split] += 1
    manifest.update(records=records, pool=pool)
    if previous is not None and previous != manifest:
        raise ValueError("Choose a separate run directory for a different experiment")
    if previous is None:
        save(path, manifest)


class Run:
    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "manifest.json"
        self.manifest = read_json(path)
        self.digest = sha(path)
        self.settings = Settings(**self.manifest["settings"])
        profile = PROFILES[self.settings.backbone]
        if self.manifest.get("pooled_shape") != list(profile.pooled_shape):
            raise ValueError("Run conditioning does not match the backbone. Prepare a new run.")
        self.records = self.manifest["records"]
        for key in ("prompt_id", "prompt", "image_id"):
            values = [canonical(str(r[key])) for r in self.records if key in r]
            if len(values) != len(set(values)):
                raise ValueError(f"Split overlap in {key}")
        for split in SPLITS:
            if sum(r["split"] == split for r in self.records) != getattr(self.settings, split):
                raise ValueError(f"Unexpected {split} size")
        if any(r["split"] not in SPLITS for r in self.records):
            raise ValueError("Unknown split")

    def groups(self, test=False):
        for row in self.records:
            if (row["split"] == "test") != test:
                continue
            pid = row["prompt_id"]
            if not pid or not pid.replace("-", "").isalnum():
                raise ValueError("Invalid prompt identifier")
            for rep, base in enumerate(self.settings.seeds):
                seed = identifier(f"coda-v1/{pid}/{base}") % (2**63 - 1)
                yield row, seed, self.root / row["split"] / pid / str(rep)

    def policy_path(self):
        path = self.root / "fit/policy.pt"
        selected = read_json(path.with_name("selected.json"))
        if selected["manifest"] != self.digest or selected["policy_sha256"] != sha(path):
            raise ValueError("Selected policy and run disagree")
        return path
