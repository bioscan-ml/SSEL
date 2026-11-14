"""Evaluate DNA predictions and check trained taxonomic cones; no training."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch

from ssel.model import SSELInference
from ssel.release_assets import RELEASE_DIR


RANKS = ("order", "family", "genus", "species")
MISSING = {"", "nan", "none", "null", "not_classified", "not_classfied"}
ROOT = Path(__file__).resolve().parent
DEFINITIONS = {
    "nearest_label": "Minimum directed exterior angle among training-known labels.",
    "in_cone": "Query is inside its true label cone (exterior angle <= half-aperture).",
    "wrong_cone": "Query is inside at least one other candidate cone.",
    "unseen_detected": "Nonmissing, training-unknown Species query is outside all Species cones.",
    "seen_rejected": "Training-known Species query is outside all Species cones.",
    "overlap_affected": "Label cone overlaps at least one other cone at the same rank.",
    "overlap_pairs": "Unordered overlapping pairs among all distinct same-rank label pairs.",
    "averaging": "Micro weights eligible queries equally; macro weights represented true classes equally.",
    "missing_labels": "Missing truth is excluded. Nearest/In also exclude truth absent from candidates; Wrong retains it.",
    "structure": "Child-apex cone checks use distinct child-parent pairs, not specimen counts or full cone containment.",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def present(label):
    return label.strip().lower() not in MISSING


class Scores:
    """Accumulate micro counts and per-ground-truth-class counts."""

    def __init__(self):
        self.classes = defaultdict(lambda: [0, 0])

    def add(self, values, truth, eligible):
        for hit, label, keep in zip(values, truth, eligible):
            if keep:
                counts = self.classes[label]
                counts[0] += int(hit)
                counts[1] += 1

    def row(self, split, rank, metric, candidates):
        hit = sum(value[0] for value in self.classes.values())
        total = sum(value[1] for value in self.classes.values())
        macro = sum(a / b for a, b in self.classes.values()) / len(self.classes) if total else None
        return dict(split=split, rank=rank, metric=metric, candidates=candidates,
                    count=hit, denominator=total, classes=len(self.classes),
                    micro_percentage=100 * hit / total if total else None,
                    macro_percentage=100 * macro if total else None)


def query_metrics(model, group, split, batch_size, limit):
    total = len(group["barcode"])
    size = min(total, limit) if limit is not None else total
    columns = ("processid", "barcode", *RANKS)
    if any(len(group[key]) != total for key in columns):
        raise ValueError(f"Inconsistent column lengths in {split}")
    stats = {(rank, metric): Scores() for rank in RANKS
             for metric in ("nearest_label", "in_cone", "wrong_cone")}
    novelty = Scores()
    digest = hashlib.sha256()
    for start in range(0, size, batch_size):
        stop = min(start + batch_size, size)
        batch = {key: [text(value) for value in group[key][start:stop]] for key in columns}
        for row in zip(*(batch[key] for key in columns)):
            digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        queries = model.encode(batch["barcode"])
        if not torch.isfinite(queries).all():
            raise ValueError(f"Non-finite DNA embeddings in {split}, rows {start}:{stop}")
        for rank in RANKS:
            candidates = model.candidates[rank]
            angles, inside = candidates.scores(queries.to(dtype=torch.float64))
            truth = batch[rank]
            lookup = {name: index for index, name in enumerate(candidates.names)}
            indices = np.asarray([lookup.get(label, -1) for label in truth])
            valid = np.asarray([present(label) for label in truth])
            known = valid & (indices >= 0)
            positions = torch.arange(len(truth), device=inside.device)
            target = torch.tensor(indices.clip(min=0), device=inside.device)
            true_inside = inside[positions, target].cpu().numpy() & known
            correct = (angles.argmin(dim=1).cpu().numpy() == indices) & known
            cone_count = inside.sum(dim=1).cpu().numpy()
            wrong = cone_count > true_inside.astype(np.int64)
            stats[rank, "nearest_label"].add(correct, truth, known)
            stats[rank, "in_cone"].add(true_inside, truth, known)
            stats[rank, "wrong_cone"].add(wrong, truth, valid)
            if rank == "species":
                eligible = known if split.endswith("_seen") else valid & ~known
                novelty.add(cone_count == 0, truth, eligible)
        print(f"{split}: {stop}/{size}", flush=True)
    rows = [value.row(split, rank, metric, len(model.candidates[rank].names))
            for (rank, metric), value in stats.items()]
    metric = "seen_rejected" if split.endswith("_seen") else "unseen_detected"
    rows.append(novelty.row(split, "species", metric, len(model.candidates["species"].names)))
    return rows, dict(available_queries=total, evaluated_queries=size,
                      limited=size < total, input_rows_sha256=digest.hexdigest())


def cone_overlap(candidates, chunk_size=256):
    """Use cone boundary angles; return pair and affected-label counts."""
    apices = candidates.apices
    norms = apices.norm(dim=1)
    direction = apices / norms[:, None].clamp_min(1e-8)
    scaled = math.sqrt(candidates.curvature) * norms
    half = candidates.half_apertures
    beta = (half.sin() / ((1 + scaled.square()).sqrt() + scaled * half.cos())).clamp(-1, 1).asin()
    count = len(norms)
    affected = torch.zeros(count, dtype=torch.bool, device=apices.device)
    pairs = 0
    indices = torch.arange(count, device=apices.device)
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        theta = (direction[start:stop] @ direction.T).clamp(-1, 1).acos()
        overlaps = beta[start:stop, None] + beta[None, :] > theta
        overlaps &= indices[None, :] > indices[start:stop, None]
        pairs += int(overlaps.sum())
        affected[start:stop] |= overlaps.any(dim=1)
        affected |= overlaps.any(dim=0)
    return pairs, int(affected.sum()), count


def packaged_pairs(model):
    path = RELEASE_DIR / "taxonomy.json"
    taxonomy = json.loads(path.read_text(encoding="utf-8"))
    pairs = {}
    for parent, child in zip(RANKS, RANKS[1:]):
        parent_names = dict(zip(model.candidates[parent].ids, model.candidates[parent].names))
        child_names = dict(zip(model.candidates[child].ids, model.candidates[child].names))
        pairs[child] = {(child_names[int(c)], parent_names[int(p)]) for c, p in taxonomy[child].items()}
    return pairs


def structure_metrics(model, pairs, batch_size):
    rows = []
    for parent, child in zip(RANKS, RANKS[1:]):
        child_candidates, parent_candidates = model.candidates[child], model.candidates[parent]
        child_lookup = {name: i for i, name in enumerate(child_candidates.names)}
        parent_lookup = {name: i for i, name in enumerate(parent_candidates.names)}
        selected = sorted((c, p) for c, p in pairs[child] if c in child_lookup and p in parent_lookup)
        if len({c for c, _ in selected}) != len(selected):
            raise ValueError(f"A {child} label has more than one {parent} in the supplied taxonomy")
        stats = {name: Scores() for name in ("in_cone", "wrong_cone")}
        for start in range(0, len(selected), batch_size):
            batch = selected[start:start + batch_size]
            apices = child_candidates.apices[[child_lookup[c] for c, _ in batch]]
            _, inside = parent_candidates.scores(apices)
            true_index = torch.tensor([parent_lookup[p] for _, p in batch], device=inside.device)
            true_inside = inside[torch.arange(len(batch), device=inside.device), true_index]
            wrong = inside.sum(dim=1) > true_inside.to(dtype=torch.int64)
            for metric, values in (("in_cone", true_inside), ("wrong_cone", wrong)):
                stats[metric].add(values.cpu().numpy(), [c for c, _ in batch], [True] * len(batch))
        rows.extend(score.row("label_structure", f"{child}_to_{parent}", metric, len(parent_lookup))
                    for metric, score in stats.items())
    for rank in RANKS:
        overlap, affected, labels = cone_overlap(model.candidates[rank])
        for metric, hit, total in (("overlap_affected", affected, labels),
                                   ("overlap_pairs", overlap, labels * (labels - 1) // 2)):
            rows.append(dict(split="label_structure", rank=rank, metric=metric, candidates=labels,
                             count=hit, denominator=total, classes=None,
                             micro_percentage=100 * hit / total if total else None, macro_percentage=None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", default="ssel")
    parser.add_argument("--data", type=Path, help="Public BIOSCAN-5M HDF5 file")
    parser.add_argument("--split", nargs="+", choices=["test_seen", "test_unseen", "val_seen", "val_unseen"],
                        default=["test_seen", "test_unseen"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="First N rows per split; a limited check, not full evaluation")
    parser.add_argument("--structure", action="store_true", help="Also check label apices and same-rank overlap")
    parser.add_argument("--structure-only", action="store_true", help="Check labels without encoding queries")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    if not args.structure_only and args.data is None:
        parser.error("--data is required unless --structure-only is set")
    if (args.output / "metrics.json").exists() or (args.output / "metrics.csv").exists():
        parser.error("Output metrics already exist; choose a new --output directory")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = SSELInference.from_bundle(args.bundle, args.model, args.device)
    manifest = json.loads((RELEASE_DIR / "artifacts.json").read_text(encoding="utf-8"))
    descriptor = manifest["models"][args.model]
    profile = json.loads((RELEASE_DIR / "model_configs.json").read_text(encoding="utf-8"))[args.model]
    source_config_sha256 = profile["source_config_sha256"]
    metadata = dict(model=args.model, model_output_name=Path(descriptor["checkpoint"]["path"]).parent.name,
                    checkpoint=descriptor["checkpoint"],
                    source_config=dict(sha256=source_config_sha256,
                                       note="Original training config identity; inference settings are recorded in runtime_config."),
                    runtime_config=dict(file="ssel/assets/model_configs.json", model=args.model,
                                        sha256=sha256(RELEASE_DIR / "model_configs.json")),
                    bundle=str(args.bundle.resolve()), dataset="BIOSCAN-5M", units="percent",
                    weight_repository=manifest["repo_id"], weight_revision=manifest["revision"],
                    global_label_mapping=manifest["shared"]["mapping"],
                    geometry=dict(coordinate_mapping="Saved label vectors and DNA forward in float32; scores in float64",
                                  nearest_score="Directed hyperbolic exterior angle at candidate label; acos clipped to [-1,1]",
                                  cone_check="exterior angle <= asin(min(2K/(sqrt(c)*||apex||+1e-8),1))",
                                  K=profile["config"]["model_config"]["hyperbolic_space"]["min_radius"],
                                  curvature_by_rank={r: c.curvature for r, c in model.candidates.items()}),
                    candidate_source="Packaged training-known unique labels; shared across splits",
                    candidate_counts={r: len(c.names) for r, c in model.candidates.items()},
                    completed_utc=None, definitions=DEFINITIONS, batch_size=args.batch_size,
                    device=args.device, source_sha256={str(p.relative_to(ROOT)): sha256(p)
                                   for p in [*ROOT.glob("*.py"), *(ROOT / "ssel").glob("*.py")]},
                    candidate_ids_sha256=sha256(RELEASE_DIR / "candidate_ids.json"), splits={})
    rows = []
    if args.data is not None:
        info = args.data.stat()
        metadata["dataset_file"] = dict(path=str(args.data.resolve()), bytes=info.st_size, mtime_ns=info.st_mtime_ns)
        with h5py.File(args.data, "r") as source:
            if not args.structure_only:
                for split in dict.fromkeys(args.split):
                    result, details = query_metrics(model, source[split], split, args.batch_size, args.limit)
                    rows.extend(result)
                    metadata["splits"][split] = details
    if args.structure or args.structure_only:
        rows.extend(structure_metrics(model, packaged_pairs(model), args.batch_size))
        metadata["taxonomy_source"] = "Packaged training taxonomy"
        metadata["taxonomy_sha256"] = sha256(RELEASE_DIR / "taxonomy.json")
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(dict(provenance=metadata, metrics=rows), indent=2) + "\n")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[*rows[0], "model", "checkpoint_sha256", "config_sha256", "unit"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, model=args.model, checkpoint_sha256=descriptor["checkpoint"]["sha256"],
                                 config_sha256=source_config_sha256, unit="percent"))
    print(f"Saved {len(rows)} metric rows to {args.output}")


if __name__ == "__main__":
    main()
