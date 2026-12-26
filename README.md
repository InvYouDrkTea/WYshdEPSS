# WYshd-EPSS

**WYshd-EPSS** (WYshd Evaluation-Phrase Semantic Selector) is a PyTorch model trained on chat records between multiple people and WYshd. Given an input, it selects the evaluation phrases whose style is most similar to WYshd.

The evaluation-phrase set is based on recent common evaluative responses from WYshd, with training data up to December 15, 2026.

## Architecture

```
Input text
├─ semantic features: XLM-RoBERTa encoder (xlm-roberta-base, max_length=512)
│                     → mean pooling → 768-d semantic vector
└─ literal features: character n-grams (n=1,2)
                     → CRC32 hashing into 1024 bins
                     → log1p → L2 normalization → 1024-d literal vector

The target evaluation phrases (22 in the current checkpoint) are encoded by the
same two feature extractors.

Semantic branch
  input semantic vector        ──► MLP(768 → 512 → 512, GELU) ──► L2 normalize ─┐
  evaluation phrase semantic   ──► MLP(768 → 512 → 512, GELU) ──► L2 normalize ─┴─► cosine similarity / T_sem

Literal branch
  input literal vector         ──► MLP(1024 → 256 → 256, GELU) ──► L2 normalize ─┐
  evaluation phrase literal    ──► MLP(1024 → 256 → 256, GELU) ──► L2 normalize ─┴─► cosine similarity / T_lit

T_sem = exp(semantic_log_temp), T_lit = exp(literal_log_temp), both clamped to [0.01, 5.0]
Fusion: logits = α · semantic_logits + (1 − α) · literal_logits, α = sigmoid(fusion_alpha_logit)
Output: softmax over the evaluation phrases
```

The model class is `WYshdEPSS`. The two branches use separate projection networks for the input and for the evaluation phrases. It does not use cross attention or a CharCNN; the two branches are fused by the learned scalar α.

## Checkpoint

`model.pt` stores all inference-side model information except the external XLM-RoBERTa encoder:

- `model_state`: projection weights, evaluation-phrase buffers, learnable temperatures, fusion weight
- `evaluation_phrases`, `evaluation_phrase_semantic_embeddings`, `evaluation_phrase_literal_embeddings`
- `semantic_dim`, `literal_dim`, `projection_dim`, `initial_temperature`
- `encoder_name`, `max_length`, `encode_batch_size`, `literal_feature` specification
- `checkpoint_format`, `model_name`, `architecture`, `best_macro_f1`, `train_config`

Inference therefore requires only `model.pt` and the encoder package named by `encoder_name` (its tokenizer, configuration and weights). It does not require `output_set.json`, the preprocessed JSON files, or hardcoded dimensions.

## Preprocess script

Usage: `python3 preprocess.py`

The script uses the encoder `xlm-roberta-base`, maximum length 512, and the literal feature configuration described above.

## Training script

Usage: `python3 train.py`

Training writes `model.pt` with the complete checkpoint described above.

## Infer script

Usage:

```bash
python3 infer.py
python3 infer.py -i inputs.json -o outputs.json
python3 infer.py --model path/to/model.pt --encoder path/to/xlm-roberta-base
```

If no input file is given, the script enters interactive inference mode. The `-i` and `-o` options must appear in pairs. By default, `model.pt` is resolved next to `infer.py` (or inside the PyInstaller bundle). `--encoder` may be a Hugging Face model id or a local encoder directory; if omitted, the encoder name stored in `model.pt` is used.

The output format is a JSON list of `{"input": ..., "answer": ["phrase（probability）", ...]}` objects.
