"""Load the released DNA encoder and trained label embeddings for inference."""

import math
from itertools import product
from pathlib import Path

import torch
from torch import nn
from transformers import BertConfig, BertForMaskedLM

from .geometry import ConeCandidates, exp_map_origin
from .release_assets import RELEASE_DIR, read_json, verified_artifact

RANKS = ("order", "family", "genus", "species")
BERT_PREFIX = "dna_encoder.base_dna_encoder."
PROJECTION_PREFIX = "sel_dna_projection.net."
SCALE_KEYS = {"logit_scale", "curv", "visual_alpha", "dna_alpha"} | {
    f"{rank}_alpha" for rank in RANKS
}
LABEL_KEYS = {f"label_emb_table.{rank}.weight" for rank in RANKS}


class BarcodeTokenizer:
    """Token IDs used by the training and evaluation BarcodeBERT loaders."""

    def __init__(self, k, max_len):
        self.k = k
        self.max_len = max_len
        self.vocabulary = {
            "".join(bases): index
            for index, bases in enumerate(product("ACGT", repeat=k), start=3)
        }

    def __call__(self, sequence):
        sequence = sequence[: self.max_len].ljust(self.max_len, "N")
        # Evaluation prepends token 0 and represents ambiguous k-mers by token 2.
        return [0] + [
            self.vocabulary.get(sequence[start : start + self.k], 2)
            for start in range(0, self.max_len - self.k + 1, self.k)
        ]



def check_config(config, run_name):
    model = config["model_config"]
    geometry = model["hyperbolic_space"]
    stacked = geometry["stacked_entailment"]
    projection = stacked["dna_projection"]
    tokenizer = config["barcodebert_setting"]["old_model_setting"]
    if (
        model["model_output_name"] != run_name
        or model["dna"]["model"] != "barcode_bert"
        or model["dna"]["input_type"] != "sequence"
        or model["dna_output_pipeline"] != "transformed_hidden_state_mean"
        or model["output_dim"] != 768
        or model["for_bio_clip"]
        or geometry["entailment_geometry"] != "hyperbolic"
        or geometry["nearest_neighbor_metric_cross_modality"] != "angle"
        or not geometry["inference_project_to_hyperbolic_space"]
        or not stacked["label_table"]["enabled"]
        or stacked["label_table"]["add_dna_bin_level"]
        or not projection["enabled"]
        or projection["type"] != "mlp"
        or projection["activation"] != "gelu"
        or projection["dropout"] != 0
        or projection["input_dim"] != model["output_dim"]
        or projection["output_dim"] != stacked["embedding_dim"]
        or (projection["residual"] and projection["input_dim"] != projection["output_dim"])
        or not 0 < tokenizer["k"] <= tokenizer["max_len"]
        or 1 + tokenizer["max_len"] // tokenizer["k"] > 512
    ):
        raise ValueError(f"Unsupported or mismatched inference configuration for {run_name}")
    return geometry, projection, tokenizer



def load_barcode_bert(state, vocabulary_size):
    encoder = BertForMaskedLM(
        BertConfig(
            vocab_size=vocabulary_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            max_position_embeddings=512,
            output_hidden_states=True,
        )
    )
    weights = {
        key.removeprefix(BERT_PREFIX): value for key, value in state.items()
        if key.startswith(BERT_PREFIX)
    }
    encoder.load_state_dict(weights, strict=True)
    return encoder



def check_state(state):
    expected = SCALE_KEYS | LABEL_KEYS
    other = {key for key in state if not key.startswith((BERT_PREFIX, PROJECTION_PREFIX))}
    if other != expected:
        raise ValueError(
            f"Checkpoint has missing keys {sorted(expected - other)} "
            f"and unexpected keys {sorted(other - expected)}"
        )
    for key in SCALE_KEYS:
        if state[key].ndim != 0 or not torch.isfinite(state[key]):
            raise ValueError(f"Expected a finite scalar for {key}")



class SSELInference:
    """Inference from the DNA branch and label tables of a release checkpoint."""

    @classmethod
    def from_bundle(cls, bundle, model="ssel", device="cpu"):
        manifest = read_json(RELEASE_DIR / "artifacts.json")
        if model not in manifest["models"]:
            choices = ", ".join(manifest["models"])
            raise ValueError(f"Unknown model {model!r}. Available models: {choices}")
        bundle = Path(bundle)
        files = manifest["models"][model]
        checkpoint = verified_artifact(bundle, files["checkpoint"])
        mapping = verified_artifact(bundle, manifest["shared"]["mapping"])
        config = read_json(RELEASE_DIR / "model_configs.json")[model]["config"]
        geometry, projection, tokenizer = check_config(config, checkpoint.parent.name)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        instance = cls(
            state, geometry, projection, tokenizer, read_json(mapping),
            read_json(RELEASE_DIR / "candidate_ids.json"), torch.device(device),
        )
        instance.provenance = {
            "model": model, "model_output_name": checkpoint.parent.name,
            "checkpoint": files["checkpoint"],
            "source_config_sha256": read_json(RELEASE_DIR / "model_configs.json")[model]["source_config_sha256"],
            "candidate_source": "unique classified labels in no_split_and_seen_train",
            "weight_repository": manifest["repo_id"], "weight_revision": manifest["revision"],
        }
        return instance

    def __init__(self, state, geometry, projection, tokenizer, label_mapping, candidates, device):
        check_state(state)
        self.device = device
        self.tokenizer = BarcodeTokenizer(**tokenizer)
        self.encoder = load_barcode_bert(state, len(self.tokenizer.vocabulary) + 3).to(device).eval()
        self.projection = nn.Sequential(
            nn.Linear(projection["input_dim"], projection["hidden_dim"]),
            nn.GELU(),
            nn.Linear(projection["hidden_dim"], projection["output_dim"]),
        )
        weights = {
            key.removeprefix(PROJECTION_PREFIX): value for key, value in state.items()
            if key.startswith(PROJECTION_PREFIX)
        }
        self.projection.load_state_dict(weights, strict=True)
        self.projection.to(device).eval()
        self.residual = projection["residual"]
        self.normalize = projection["normalize"]

        # Raw saved curvature and label scales define the evaluator's cone geometry.
        saved_curvature = state["curv"].exp()
        self.candidates = {}
        for rank in RANKS:
            labels = state[f"label_emb_table.{rank}.weight"]
            if labels.ndim != 2 or labels.shape[1] != projection["output_dim"]:
                raise ValueError(f"Unexpected dimensions for the {rank} label table")
            self.candidates[rank] = ConeCandidates(
                candidates[rank], label_mapping[rank], labels, state[f"{rank}_alpha"].exp(),
                saved_curvature, geometry["min_radius"], device,
            )

        # DNA forward uses the same clamps as the trained model's forward method.
        initial_curvature = geometry["curv_init"]
        self.curvature = state["curv"].clamp(
            min=math.log(initial_curvature / 10), max=math.log(initial_curvature * 10)
        ).exp().to(device)
        log_scale = state["dna_alpha"]
        if geometry["sel_clamp_feature_alpha_max"]:
            log_scale = log_scale.clamp_max(0)
        self.scale = log_scale.exp().to(device)

    @torch.inference_mode()
    def encode(self, sequences):
        tokens = torch.tensor(
            [self.tokenizer(sequence) for sequence in sequences],
            device=self.device, dtype=torch.long,
        )
        # The native mean includes all tokens, including padded k-mers.
        hidden = self.encoder.bert(input_ids=tokens).hidden_states[-1]
        pooled = self.encoder.cls.predictions.transform(hidden).mean(dim=1)
        projected = self.projection(pooled)
        if self.residual:
            projected = pooled + projected
        if self.normalize:
            projected = nn.functional.normalize(projected, p=2, dim=-1)
        return exp_map_origin(projected * self.scale, self.curvature)

    @torch.inference_mode()
    def predict(self, sequences):
        queries = self.encode(sequences).double()
        if not torch.isfinite(queries).all():
            raise ValueError("The encoder returned a non-finite DNA embedding")
        by_rank = [self.candidates[rank].predict(queries) for rank in RANKS]
        return [
            {
                "ranks": dict(zip(RANKS, results)),
                "unseen_species": results[-1]["containing_cones"] == 0,
            }
            for results in zip(*by_rank)
        ]

