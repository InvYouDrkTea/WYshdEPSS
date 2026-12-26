import json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


MODEL_NAME = "WYshd-EPSS"
ARCHITECTURE = "WYshdEPSS"
CHECKPOINT_FORMAT = 3

# The encoder is the only external inference asset; its identifier is stored in the checkpoint.
ENCODER_NAME = "xlm-roberta-base"
MAX_LENGTH = 512
ENCODE_BATCH_SIZE = 16
LITERAL_NGRAMS = (1, 2)

EPSS_CONFIG = {
    "train_path": "./train_preprocessed.json",
    "output_path": "./output_set_preprocessed.json",
    "projection_dim": 512,
    "initial_temperature": 0.15,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "epochs": 60,
    "patience": 8,
    "val_ratio": 0.15,
    "seed": 42,
    "label_smoothing": 0.05,
    "use_class_weight": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_path": "./model.pt",
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_phrase_mapping(output_preprocess):
    phrase_to_index, evaluation_phrases = {}, []
    for index, item in enumerate(output_preprocess):
        phrase_to_index[item["phrase"]] = index
        evaluation_phrases.append(item["phrase"])
    return phrase_to_index, evaluation_phrases


def attach_phrase_labels(items, phrase_to_index):
    kept, skipped = [], 0
    for item in items:
        if item["answer"] not in phrase_to_index:
            skipped += 1
            continue
        item = dict(item)
        item["label"] = phrase_to_index[item["answer"]]
        kept.append(item)
    if skipped:
        print(f"[WARN] {skipped} samples skipped: answer not in phrase set")
    return kept


class WYshdEPSSDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        return (
            torch.tensor(item["semantic_vec"], dtype=torch.float32),
            torch.tensor(item["literal_vec"], dtype=torch.float32),
            torch.tensor(item["label"], dtype=torch.long),
        )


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


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, predictions, gold_labels = 0.0, [], []
    for semantic, literal, labels in loader:
        semantic, literal, labels = semantic.to(device), literal.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(semantic, literal)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        predictions.extend(logits.argmax(dim=-1).detach().cpu().tolist())
        gold_labels.extend(labels.cpu().tolist())
    count = len(gold_labels)
    return {
        "loss": total_loss / count,
        "acc": accuracy_score(gold_labels, predictions),
        "macro_f1": f1_score(gold_labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(gold_labels, predictions, average="weighted", zero_division=0),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, predictions, gold_labels = 0.0, [], []
    for semantic, literal, labels in loader:
        semantic, literal, labels = semantic.to(device), literal.to(device), labels.to(device)
        logits = model(semantic, literal)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        gold_labels.extend(labels.cpu().tolist())
    count = len(gold_labels)
    return {
        "loss": total_loss / count,
        "acc": accuracy_score(gold_labels, predictions),
        "macro_f1": f1_score(gold_labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(gold_labels, predictions, average="weighted", zero_division=0),
    }


class EarlyStopping:
    def __init__(self, patience=8, min_delta=0.0, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = -float("inf") if mode == "max" else float("inf")
        self.counter = 0

    def step(self, metric):
        if self.mode == "max":
            improved = metric > self.best + self.min_delta
        else:
            improved = metric < self.best - self.min_delta
        if improved:
            self.best = metric
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def main():
    config = EPSS_CONFIG
    set_seed(config["seed"])
    device = config["device"]
    print(f"[INFO] model = {MODEL_NAME} ({ARCHITECTURE})")
    print(f"[INFO] device = {device}")

    items = load_json(config["train_path"])
    output_preprocess = load_json(config["output_path"])
    phrase_to_index, evaluation_phrases = build_phrase_mapping(output_preprocess)
    print(f"[INFO] num_evaluation_phrases = {len(evaluation_phrases)}")

    items = attach_phrase_labels(items, phrase_to_index)
    print(f"[INFO] usable samples = {len(items)}")

    # Split by group so variants of the same sample do not leak across train/val.
    groups = {}
    for item in items:
        groups.setdefault(item["group_id"], []).append(item)
    group_ids = list(groups.keys())
    group_labels = [groups[g][0]["label"] for g in group_ids]
    try:
        train_group_ids, val_group_ids = train_test_split(
            group_ids, test_size=config["val_ratio"],
            random_state=config["seed"], stratify=group_labels,
        )
    except ValueError:
        print("[WARN] stratify failed, fallback to random")
        train_group_ids, val_group_ids = train_test_split(
            group_ids, test_size=config["val_ratio"], random_state=config["seed"]
        )

    train_items = [item for g in train_group_ids for item in groups[g]]
    val_items = [item for g in val_group_ids for item in groups[g]]
    print(
        f"[INFO] train={len(train_items)}, val={len(val_items)} "
        f"(val/train={len(val_items)/max(1, len(train_items)):.3f})"
    )

    train_loader = DataLoader(
        WYshdEPSSDataset(train_items), batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        WYshdEPSSDataset(val_items), batch_size=config["batch_size"], shuffle=False
    )

    phrase_semantic = torch.tensor(
        [p["semantic_vec"] for p in output_preprocess], dtype=torch.float32
    )
    phrase_literal = torch.tensor(
        [p["literal_vec"] for p in output_preprocess], dtype=torch.float32
    )
    semantic_dim = int(phrase_semantic.shape[1])
    literal_dim = int(phrase_literal.shape[1])

    model = WYshdEPSS(
        semantic_dim=semantic_dim,
        literal_dim=literal_dim,
        projection_dim=config["projection_dim"],
        phrase_semantic=phrase_semantic,
        phrase_literal=phrase_literal,
        initial_temperature=config["initial_temperature"],
    ).to(device)

    class_weight = None
    if config["use_class_weight"]:
        train_group_labels = [groups[g][0]["label"] for g in train_group_ids]
        counts = np.bincount(
            train_group_labels, minlength=len(evaluation_phrases)
        ).astype(np.float32)
        counts[counts == 0] = 1.0
        class_weight = torch.tensor(
            counts.sum() / (counts * len(counts))
        ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weight, label_smoothing=config["label_smoothing"]
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    stopper = EarlyStopping(patience=config["patience"], mode="max")

    literal_feature_spec = {
        "ngrams": list(LITERAL_NGRAMS),
        "dim": literal_dim,
        "hash": "crc32",
        "log1p": True,
        "l2_normalize": True,
    }

    best_macro_f1 = -1.0
    for epoch in range(1, config["epochs"] + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        fusion_weight = torch.sigmoid(model.fusion_alpha_logit).item()
        semantic_temperature = torch.exp(model.semantic_log_temp).clamp(1e-2, 5.0).item()
        literal_temperature = torch.exp(model.literal_log_temp).clamp(1e-2, 5.0).item()
        print(
            f"[Epoch {epoch:02d}] "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['acc']:.4f} "
            f"mF1={train_metrics['macro_f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
            f"mF1={val_metrics['macro_f1']:.4f} wF1={val_metrics['weighted_f1']:.4f} | "
            f"alpha={fusion_weight:.3f} T_sem={semantic_temperature:.3f} "
            f"T_lit={literal_temperature:.3f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            checkpoint = {
                "model_name": MODEL_NAME,
                "checkpoint_format": CHECKPOINT_FORMAT,
                "architecture": ARCHITECTURE,
                "encoder_name": ENCODER_NAME,
                "max_length": MAX_LENGTH,
                "encode_batch_size": ENCODE_BATCH_SIZE,
                "literal_feature": literal_feature_spec,
                "semantic_dim": semantic_dim,
                "literal_dim": literal_dim,
                "projection_dim": config["projection_dim"],
                "initial_temperature": config["initial_temperature"],
                "evaluation_phrases": evaluation_phrases,
                "evaluation_phrase_semantic_embeddings": phrase_semantic.tolist(),
                "evaluation_phrase_literal_embeddings": phrase_literal.tolist(),
                "model_state": model.state_dict(),
                "best_macro_f1": float(best_macro_f1),
                "train_config": config,
            }
            torch.save(checkpoint, config["save_path"])
            print(f"  -> saved (macro_f1={best_macro_f1:.4f})")

        if stopper.step(val_metrics["macro_f1"]):
            print(
                f"[INFO] early stop at epoch {epoch} "
                f"(no macro_f1 improvement for {config['patience']} epochs)"
            )
            break

    print(f"[DONE] best val macro_f1 = {best_macro_f1:.4f}")


if __name__ == "__main__":
    main()
