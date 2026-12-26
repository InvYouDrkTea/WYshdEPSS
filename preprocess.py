# preprocess.py
import json, os, re, random, zlib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ENCODER_NAME = "xlm-roberta-base"
MAX_LENGTH = 512
ENC_BATCH_SIZE = 16
LITERAL_DIM = 1024
LITERAL_NGRAMS = (1, 2)
SEED = 42
FIELDS = ["input"]  # 原 original 改名 input，删除 stylefree

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

EMOJI_POOL = ["[捂脸]", "[笑哭]", "[赞]", "😅", "😂", "👍", "🤔", "😭", "🤣", "[旺柴]"]
PARTICLE_POOL = ["啊", "呀", "吧", "呢", "哈", "哦", "噢", "啦", "嘛"]
PUNCT_STYLES = ["!!", "？？", "！！", "。。。", "!!!", "???"]
EMOJI_RE = re.compile(r"\[[^\]]{1,8}\]|[\U0001F300-\U0001FAFF]|[\u2600-\u27BF]")
PARTICLE_RE = re.compile(r"[啊呀吧呢哈哦噢啦嘛]")
REPEAT_PUNCT_RE = re.compile(r"([!?。，,.！？])\1+")


def destyle(text):
    if not text:
        return text
    t = EMOJI_RE.sub("", text)
    t = REPEAT_PUNCT_RE.sub(r"\1", t)
    t = PARTICLE_RE.sub("", t)
    t = t.rstrip("。！？!?，,.")
    return t if t.strip() else text


def restyle_emoji(text):
    return text + random.choice(EMOJI_POOL) if text else text


def restyle_particle(text):
    if not text:
        return random.choice(PARTICLE_POOL)
    p = random.choice(PARTICLE_POOL)
    if random.random() < 0.5:
        return text + p
    pos = random.randint(1, max(1, len(text) - 1))
    return text[:pos] + p + text[pos:]


def restyle_punct(text):
    if not text:
        return text
    t = text.rstrip("。！？!?，,.")
    return (t + random.choice(PUNCT_STYLES)) if t else text


def make_variants(text):
    cand = [
        ("original", text),
        ("destyle", destyle(text)),
        ("restyle_emoji", restyle_emoji(text)),
        ("restyle_particle", restyle_particle(text)),
        ("restyle_punct", restyle_punct(text)),
    ]
    seen, out = set(), []
    for vtype, t in cand:
        if t in seen:
            continue
        seen.add(t)
        out.append((vtype, t))
    return out


def literal_features(text, dim=LITERAL_DIM):
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec.tolist()
    for n in LITERAL_NGRAMS:
        for i in range(len(text) - n + 1):
            h = zlib.crc32(text[i:i + n].encode("utf-8")) % dim
            vec[h] += 1.0
    vec = np.log1p(vec)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def encode_texts(texts, tokenizer, model):
    text_to_vec = {}
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), ENC_BATCH_SIZE), desc="Encoding"):
            batch = texts[i:i + ENC_BATCH_SIZE]
            inputs = tokenizer(
                batch, padding=True, truncation=True,
                max_length=MAX_LENGTH, return_tensors="pt",
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            out = model(**inputs)
            vecs = mean_pooling(out.last_hidden_state, inputs["attention_mask"]).cpu().tolist()
            for text, vec in zip(batch, vecs):
                text_to_vec[text] = vec
    return text_to_vec


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def main():
    random.seed(SEED)
    if not os.path.exists("data/train.json"):
        raise FileNotFoundError("data/train.json not found")
    if not os.path.exists("data/output_set.json"):
        raise FileNotFoundError("data/output_set.json not found")

    train_raw = load_json("data/train.json")
    output_set = load_json("data/output_set.json")

    items_with_variants = []
    for gid, item in enumerate(train_raw):
        for field in FIELDS:
            text = item.get(field, "")
            if not text:
                continue
            items_with_variants.append({
                "group_id": gid,
                "source_field": field,
                "answer": item["answer"],
                "variants": make_variants(text),
            })

    unique = set()
    for it in items_with_variants:
        for _, t in it["variants"]:
            unique.add(t)
    unique.update(output_set)
    unique = list(unique)
    print(f"[INFO] unique texts to encode: {len(unique)}")

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model = AutoModel.from_pretrained(ENCODER_NAME).to(DEVICE)
    text_to_vec = encode_texts(unique, tokenizer, model)

    train_preprocess = []
    for it in items_with_variants:
        for vtype, text in it["variants"]:
            train_preprocess.append({
                "group_id": it["group_id"],
                "source_field": it["source_field"],
                "variant_type": vtype,
                "answer": it["answer"],
                "text": text,
                "semantic_vec": text_to_vec[text],
                "literal_vec": literal_features(text),
            })

    output_preprocess = [
        {
            "phrase": p,
            "semantic_vec": text_to_vec[p],
            "literal_vec": literal_features(p),
        }
        for p in output_set
    ]

    save_json(train_preprocess, "./train_preprocessed.json")
    save_json(output_preprocess, "./output_set_preprocessed.json")
    print(f"[INFO] saved {len(train_preprocess)} train samples, "
          f"{len(output_preprocess)} phrases")


if __name__ == "__main__":
    main()