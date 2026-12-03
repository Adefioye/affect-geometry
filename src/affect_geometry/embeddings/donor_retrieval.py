"""Local MiniLM sentence embeddings for EXP7 semantic retrieval."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from affect_geometry.logging import progress

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MAX_LENGTH = 256


def encode_comments(texts, batch_size=64, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION).to(device).eval()
    batches = []
    with torch.inference_mode():
        for start in progress(
            range(0, len(texts), batch_size), description="Encoding comments", unit="batch"
        ):
            inputs = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            batches.append(torch.nn.functional.normalize(mean, dim=-1).cpu().numpy())
    return np.concatenate(batches)
