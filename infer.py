import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "WYshd-EPSS"
DEFAULT_MODEL_FILENAME = "model.pt"
CHECKPOINT_FORMAT = 3


def resource_path(filename):
    """Resolve a file shipped next to the script or inside a PyInstaller bundle."""
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parent
    return base / filename


def resolve_encoder_reference(reference, model_path):
    """Use a local encoder directory when it exists next to the checkpoint; otherwise use the HF model id."""
    ref_path = Path(reference)
    if ref_path.is_absolute():
        if ref_path.exists():
            return str(ref_path)
        raise FileNotFoundError(f"Encoder directory not found: {reference}")
    for candidate in (model_path.parent / ref_path, Path.cwd() / ref_path):
        if candidate.exists():
            return str(candidate)
    return reference


def literal_features(text, dim, ngrams=(1, 2), hash_name="crc32",
                     use_log1p=True, l2_normalize=True):
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec.tolist()
    if str(hash_name).lower() != "crc32":
        raise ValueError(f"Unsupported literal hash: {hash_name}")
    for n in ngrams:
        for i in range(len(text) - n + 1):
            h = zlib.crc32(text[i:i + n].encode("utf-8")) % dim
            vec[h] += 1.0
    if use_log1p:
        vec = np.log1p(vec)
    if l2_normalize:
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
    return vec.tolist()


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class WYshdEPSS(nn.Module):
    """WYshd Evaluation-Phrase Semantic Selector model."""

    def __init__(self, semantic_dim, literal_dim, projection_dim,
                 phrase_semantic, phrase_literal, initial_temperature=0.15):
        super().__init__()
        self.semantic_proj = nn.Sequential(
            nn.Linear(semantic_dim, projection_dim), nn.GELU(),
            nn.Linear(projection_dim, projection_dim),
        )
        self.literal_proj = nn.Sequential(
            nn.Linear(literal_dim, projection_dim // 2), nn.GELU(),
            nn.Linear(projection_dim // 2, projection_dim // 2),
        )
        self.phrase_semantic_proj = nn.Sequential(
            nn.Linear(semantic_dim, projection_dim), nn.GELU(),
            nn.Linear(projection_dim, projection_dim),
        )
        self.phrase_literal_proj = nn.Sequential(
            nn.Linear(literal_dim, projection_dim // 2), nn.GELU(),
            nn.Linear(projection_dim // 2, projection_dim // 2),
        )
        self.register_buffer("phrase_semantic", phrase_semantic)
        self.register_buffer("phrase_literal", phrase_literal)
        self.semantic_log_temp = nn.Parameter(torch.tensor(np.log(initial_temperature)))
        self.literal_log_temp = nn.Parameter(torch.tensor(np.log(initial_temperature)))
        self.fusion_alpha_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, semantic, literal):
        semantic_query = F.normalize(self.semantic_proj(semantic), dim=-1)
        literal_query = F.normalize(self.literal_proj(literal), dim=-1)
        semantic_phrases = F.normalize(
            self.phrase_semantic_proj(self.phrase_semantic), dim=-1
        )
        literal_phrases = F.normalize(
            self.phrase_literal_proj(self.phrase_literal), dim=-1
        )
        semantic_temperature = torch.exp(self.semantic_log_temp).clamp(1e-2, 5.0)
        literal_temperature = torch.exp(self.literal_log_temp).clamp(1e-2, 5.0)
        semantic_logits = semantic_query @ semantic_phrases.t() / semantic_temperature
        literal_logits = literal_query @ literal_phrases.t() / literal_temperature
        fusion_weight = torch.sigmoid(self.fusion_alpha_logit)
        return fusion_weight * semantic_logits + (1.0 - fusion_weight) * literal_logits


class WYshdEPSSInferencer:
    def __init__(self, model_path, device=None, encoder=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(model_path)
        checkpoint = torch.load(str(self.model_path), map_location="cpu")

        if checkpoint.get("checkpoint_format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format: expected {CHECKPOINT_FORMAT}, "
                f"got {checkpoint.get('checkpoint_format')!r}. "
                "Re-export the model with train.py."
            )

        self.model_name = checkpoint["model_name"]
        self.architecture = checkpoint["architecture"]
        if self.architecture != WYshdEPSS.__name__:
            raise ValueError(
                f"Checkpoint architecture {self.architecture!r} does not match "
                f"{WYshdEPSS.__name__!r}."
            )

        self.evaluation_phrases = checkpoint["evaluation_phrases"]
        self.semantic_dim = int(checkpoint["semantic_dim"])
        self.literal_dim = int(checkpoint["literal_dim"])
        self.projection_dim = int(checkpoint["projection_dim"])
        self.initial_temperature = float(checkpoint["initial_temperature"])
        self.max_length = int(checkpoint["max_length"])
        self.encode_batch_size = int(checkpoint["encode_batch_size"])
        self.literal_feature_config = dict(checkpoint["literal_feature"])
        self.encoder_reference = resolve_encoder_reference(
            encoder or checkpoint["encoder_name"], self.model_path
        )

        phrase_semantic = torch.tensor(
            checkpoint["evaluation_phrase_semantic_embeddings"], dtype=torch.float32
        )
        phrase_literal = torch.tensor(
            checkpoint["evaluation_phrase_literal_embeddings"], dtype=torch.float32
        )
        assert len(self.evaluation_phrases) == phrase_semantic.shape[0] == phrase_literal.shape[0], (
            f"evaluation_phrases({len(self.evaluation_phrases)}) vs "
            f"evaluation_phrase_semantic_embeddings({phrase_semantic.shape[0]}) vs "
            f"evaluation_phrase_literal_embeddings({phrase_literal.shape[0]})"
        )
        assert phrase_semantic.shape[1] == self.semantic_dim, (
            f"evaluation_phrase_semantic_embeddings dim({phrase_semantic.shape[1]}) != "
            f"semantic_dim({self.semantic_dim})"
        )
        assert phrase_literal.shape[1] == self.literal_dim, (
            f"evaluation_phrase_literal_embeddings dim({phrase_literal.shape[1]}) != "
            f"literal_dim({self.literal_dim})"
        )
        assert int(self.literal_feature_config["dim"]) == self.literal_dim, (
            "literal_feature.dim does not match literal_dim"
        )

        self.model = WYshdEPSS(
            semantic_dim=self.semantic_dim,
            literal_dim=self.literal_dim,
            projection_dim=self.projection_dim,
            phrase_semantic=phrase_semantic,
            phrase_literal=phrase_literal,
            initial_temperature=self.initial_temperature,
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_reference)
        self.encoder = AutoModel.from_pretrained(self.encoder_reference).to(self.device).eval()
        self._cache = {}

    @torch.no_grad()
    def _encode(self, texts):
        results = [None] * len(texts)
        todo = []
        for index, text in enumerate(texts):
            if text in self._cache:
                results[index] = self._cache[text]
            else:
                todo.append(index)
        for start in range(0, len(todo), self.encode_batch_size):
            indices = todo[start:start + self.encode_batch_size]
            batch = [texts[index] for index in indices]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            output = self.encoder(**inputs)
            vectors = mean_pooling(output.last_hidden_state, inputs["attention_mask"]).cpu()
            for index, vector in zip(indices, vectors):
                results[index] = vector.tolist()
                self._cache[texts[index]] = vector.tolist()
        return results

    @torch.no_grad()
    def predict(self, texts, topk=3):
        if isinstance(texts, str):
            texts = [texts]
        semantic_vectors = self._encode(texts)
        literal_config = self.literal_feature_config
        literal_vectors = [
            literal_features(
                text,
                dim=self.literal_dim,
                ngrams=tuple(literal_config["ngrams"]),
                hash_name=literal_config["hash"],
                use_log1p=literal_config["log1p"],
                l2_normalize=literal_config["l2_normalize"],
            )
            for text in texts
        ]

        semantic_tensor = torch.tensor(semantic_vectors, dtype=torch.float32).to(self.device)
        literal_tensor = torch.tensor(literal_vectors, dtype=torch.float32).to(self.device)
        logits = self.model(semantic_tensor, literal_tensor)
        probabilities = F.softmax(logits, dim=-1)

        k = min(topk, len(self.evaluation_phrases))
        top_probabilities, top_indices = probabilities.topk(k, dim=-1)
        output = []
        for index in range(len(texts)):
            candidates = [
                f"{self.evaluation_phrases[j]}（{float(probability):.4f}）"
                for probability, j in zip(top_probabilities[index], top_indices[index])
            ]
            output.append({"input": texts[index], "answer": candidates})
        return output


def run_interactive(inferencer):
    print("Interactive inference mode.")
    print("Type your input and press Enter, or press Ctrl+C to exit.")
    try:
        while True:
            try:
                text = input("> ")
            except EOFError:
                print()
                break
            if not text.strip():
                continue
            result = inferencer.predict(text, topk=3)[0]
            print(" ".join(result["answer"]))
    except KeyboardInterrupt:
        print("\nBye.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            f"Inference for {MODEL_NAME}. Loads model.pt next to this script by default."
        )
    )
    parser.add_argument("-i", default=None,
                        help='Input JSON file: ["input1", "input2", ...]')
    parser.add_argument("-o", default=None,
                        help='Output JSON file: [{"input":..., "answer":[...]}]')
    parser.add_argument("--model", default=None,
                        help="Path to the WYshd-EPSS checkpoint (default: model.pt next to this script).")
    parser.add_argument("--encoder", default=None,
                        help="Encoder model id or local directory (default: encoder_name stored in model.pt).")
    args = parser.parse_args()

    if (args.i is None) != (args.o is None):
        parser.error("Arguments -i and -o must be used together.")

    model_path = Path(args.model) if args.model else resource_path(DEFAULT_MODEL_FILENAME)
    if not model_path.is_file():
        parser.error(f"Model checkpoint not found: {model_path}")

    inferencer = WYshdEPSSInferencer(str(model_path), encoder=args.encoder)
    print(
        f"[INFO] model={inferencer.model_name} ({inferencer.architecture}), "
        f"encoder={inferencer.encoder_reference}, device={inferencer.device}"
    )

    if args.i is None:
        run_interactive(inferencer)
        return

    with open(args.i, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if not isinstance(samples, list):
        samples = [samples]

    texts = []
    for sample in samples:
        if isinstance(sample, str):
            texts.append(sample)
        elif isinstance(sample, dict):
            texts.append(
                sample.get("input") or sample.get("text") or sample.get("plain") or sample.get("ctx") or ""
            )
        else:
            texts.append(str(sample))

    print(f"[INFO] {len(texts)} samples")
    results = inferencer.predict(texts, topk=3)
    with open(args.o, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[DONE] saved to {args.o}")


if __name__ == "__main__":
    main()
