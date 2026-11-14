"""Lorentz coordinates and entailment cone checks used by the released model."""

import math

import torch

EPSILON = 1e-8


def exp_map_origin(vectors, curvature):
    """Map tangent vectors to the spatial coordinates of the Lorentz model."""
    scaled_norm = curvature.sqrt() * vectors.norm(dim=-1, keepdim=True)
    clipped = scaled_norm.clamp(min=EPSILON, max=math.asinh(2**15))
    return clipped.sinh() * vectors / scaled_norm.clamp_min(EPSILON)



class ConeCandidates:
    def __init__(self, ids, label_mapping, embeddings, scale, curvature, radius, device):
        if not ids or ids != sorted(set(ids)) or min(ids) <= 0:
            raise ValueError("Candidate IDs must be sorted, unique and positive")
        if embeddings.shape[0] != label_mapping["largest_index"] + 1:
            raise ValueError("Label table size does not match the global ID mapping")
        name_by_id = {
            index: name for name, index in label_mapping.items() if name != "largest_index"
        }
        self.ids = list(ids)
        self.names = [name_by_id[index] for index in ids]
        self.curvature = float(curvature)
        # The evaluator maps label vectors in float32 before scoring in float64.
        self.apices = exp_map_origin(embeddings[ids] * scale, curvature).to(
            device=device, dtype=torch.float64
        )
        self.norms = self.apices.norm(dim=1)
        self.times = (1 / self.curvature + self.norms.square()).sqrt()
        self.half_apertures = (
            2 * radius / (math.sqrt(self.curvature) * self.norms + EPSILON)
        ).clamp_max(1).asin()

    def scores(self, queries):
        query_times = (1 / self.curvature + queries.square().sum(dim=1)).sqrt()
        inner = self.curvature * (queries @ self.apices.T - query_times[:, None] * self.times)
        denominator = self.norms * (inner.square() - 1).clamp_min(EPSILON).sqrt() + EPSILON
        cosine = (query_times[:, None] + inner * self.times) / denominator
        angles = cosine.clamp(-1, 1).acos()
        inside = angles <= self.half_apertures
        return angles, inside

    def predict(self, queries):
        angles, inside = self.scores(queries)
        nearest = angles.argmin(dim=1).tolist()
        nearest_inside = angles.masked_fill(~inside, math.inf).argmin(dim=1).tolist()
        counts = inside.sum(dim=1).tolist()
        return [
            {
                "nearest_label": self.names[index],
                "containing_cones": count,
                "nearest_containing_label": self.names[containing] if count else None,
            }
            for index, containing, count in zip(nearest, nearest_inside, counts)
        ]

