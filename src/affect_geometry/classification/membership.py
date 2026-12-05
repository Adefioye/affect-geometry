"""Complete canonical label-plus-stop likelihoods; generation is never constrained."""

import inspect
from math import isfinite

from affect_geometry.logging import get_logger, progress

from .data import EXPECTED
from .protocol import EMOTIONS, digest, parse_strict
from .storage import Ledger, snapshot


def membership_top1(scores):
    if len(scores) != len(EMOTIONS) or not all(isfinite(v) for v in scores):
        raise ValueError("Membership requires finite complete-path scores for all 28 labels")
    return max(zip(EMOTIONS, scores, strict=True), key=lambda item: item[1])[0]


class MembershipScorer:
    def __init__(self, generator, batch_size=32):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Membership score batch size must be positive")
        self.model, self.tokenizer = generator.model, generator.tokenizer
        self.chat, self.batch_size = generator.chat, batch_size
        stops = self.model.generation_config.eos_token_id
        if stops is None:
            stops = self.tokenizer.eos_token_id
        self.stops = [stops] if isinstance(stops, int) else list(stops or [])
        if not self.stops or any(v is None for v in self.stops):
            raise ValueError("Membership requires declared native stop tokens")
        self.stop = self.stops[0]
        self.paths = {}
        for label in EMOTIONS:
            ids = self.tokenizer.encode(" " + label, add_special_tokens=False)
            if (
                not ids
                or parse_strict(self.tokenizer.decode(ids, skip_special_tokens=True)) != label
                or set(ids) & set(self.tokenizer.all_special_ids)
                or len(ids) + 1 > generator.limit
            ):
                raise ValueError(f"Invalid complete canonical label path: {label}")
            self.paths[label] = [*ids, self.stop]
        self.compact_logits = "logits_to_keep" in inspect.signature(self.model.forward).parameters

    def metadata(self):
        return dict(
            metric="membership_top1_complete_label_stop_v1",
            labels=EMOTIONS,
            prefix=" ",
            stop_id=self.stop,
            native_stop_ids=self.stops,
            paths=self.paths,
            normalization="sum log probabilities; no length normalization",
            tie_break="canonical EMOTIONS order",
            score_batch_size=self.batch_size,
        )

    def score_batch(self, rows):
        import torch

        prompts = []
        for row in rows:
            if digest(row["rendered_prompt"]) != row["prompt_hash"]:
                raise ValueError("Membership prompt hash mismatch")
            ids = self.tokenizer.encode(row["rendered_prompt"], add_special_tokens=not self.chat)
            if len(ids) != row["input_token_count"] or not ids:
                raise ValueError("Membership tokenization differs from generation")
            # Check the continuation at the actual boundary, including whitespace token behavior.
            prefix = self.tokenizer.decode(
                ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for label, path in self.paths.items():
                combined = self.tokenizer.decode(
                    ids + path[:-1],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                if (
                    not combined.startswith(prefix)
                    or parse_strict(combined[len(prefix) :]) != label
                ):
                    raise ValueError(f"Canonical path fails at prompt boundary: {label}")
            prompts.append(ids)
        values = [
            dict(membership_label_scores=[], membership_stop_scores=[], membership_log_scores=[])
            for _ in rows
        ]
        requests = [(i, label) for i in range(len(rows)) for label in EMOTIONS]
        device = self.model.get_input_embeddings().weight.device
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start : start + self.batch_size]
            sequences = [prompts[i] + self.paths[label][:-1] for i, label in batch]
            width = max(map(len, sequences))
            if width + 1 > getattr(self.model.config, "max_position_embeddings", float("inf")):
                raise ValueError("Membership context overflow; truncation is prohibited")
            ids = torch.full(
                (len(batch), width), self.tokenizer.pad_token_id, dtype=torch.long, device=device
            )
            mask = torch.zeros_like(ids)
            for j, sequence in enumerate(sequences):
                ids[j, : len(sequence)] = torch.tensor(sequence, device=device)
                mask[j, : len(sequence)] = 1
            first = min(len(prompts[i]) - 1 for i, _ in batch)
            kwargs = dict(input_ids=ids, attention_mask=mask, use_cache=False)
            if self.compact_logits:
                kwargs["logits_to_keep"] = width - first
            with torch.inference_mode():
                output = self.model(**kwargs)
                offset = first if self.compact_logits else 0
                owners, positions, targets, ends = [], [], [], []
                for j, (i, label) in enumerate(batch):
                    path = self.paths[label]
                    position = len(prompts[i]) - 1 - offset
                    owners.extend([j] * len(path))
                    positions.extend(range(position, position + len(path)))
                    targets.extend(path)
                    ends.append(len(targets) - 1)
                output_device = output.logits.device
                owner_ids = torch.tensor(owners, device=output_device)
                logits = output.logits[
                    owner_ids, torch.tensor(positions, device=output_device)
                ].float()
                del output
                logp = logits.log_softmax(-1)
                token_scores = logp[
                    torch.arange(len(targets), device=output_device),
                    torch.tensor(targets, device=output_device),
                ]
                stop_scores = token_scores[ends].clone()
                token_scores[ends] = 0
                label_scores = torch.zeros(len(batch), device=output_device).scatter_add_(
                    0,
                    owner_ids,
                    token_scores,
                )
                # One transfer per candidate batch, rather than synchronizing for every label.
                scored = torch.stack((label_scores, stop_scores), dim=1).cpu().tolist()
            for (i, _), (a, b) in zip(batch, scored, strict=True):
                values[i]["membership_label_scores"].append(a)
                values[i]["membership_stop_scores"].append(b)
                values[i]["membership_log_scores"].append(a + b)
        for row, result in zip(rows, values, strict=True):
            prediction = membership_top1(result["membership_log_scores"])
            result.update(
                membership_top1_prediction=prediction,
                membership_top1_correct=prediction == row["emotion"],
            )
        return values


def add_membership(rows, scorer, root, manifest, retries=2):
    """Resume scoring independently of already committed, unmodified generations."""
    ledger = Ledger(root / "membership", manifest)
    pending = [
        r
        for r in rows
        if r["status"] == "completed"
        and not ((old := ledger.get(r["sample_id"])) and old["status"] == "completed")
    ]
    try:
        for start in progress(
            range(0, len(pending), manifest["batch_size"]),
            description="Scoring complete emotion paths",
            unit="prompt batch",
        ):
            batch = pending[start : start + manifest["batch_size"]]
            try:
                results = scorer.score_batch(batch)
                if len(results) != len(batch):
                    raise ValueError("Membership scorer returned wrong batch length")
            except Exception:
                get_logger().exception("membership.batch_failed; retry scoring per prompt")
                results = [None] * len(batch)
            if all(result is None for result in results):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            for row, cached in zip(batch, results, strict=True):
                for _ in range(retries + 1):
                    previous = ledger.get(row["sample_id"])
                    record = dict(
                        sample_id=row["sample_id"],
                        attempt_count=(previous["attempt_count"] if previous else 0) + 1,
                    )
                    try:
                        result = cached if cached is not None else scorer.score_batch([row])[0]
                        cached = None
                        prediction = membership_top1(result["membership_log_scores"])
                        record.update(
                            result,
                            membership_top1_prediction=prediction,
                            membership_top1_correct=prediction == row["emotion"],
                            status="completed",
                            error_type=None,
                        )
                    except Exception as exc:
                        record.update(
                            status="error", error_type=type(exc).__name__, error_message=str(exc)
                        )
                    ledger.put(record)
                    if record["status"] == "completed":
                        break
    finally:
        joined = []
        for row in rows:
            saved = ledger.get(row["sample_id"]) or dict(status="pending")
            merged = dict(
                row,
                membership_status=saved["status"],
                membership_error_type=saved.get("error_type"),
                membership_error_message=saved.get("error_message"),
            )
            for key in (
                "membership_top1_prediction",
                "membership_top1_correct",
                "membership_label_scores",
                "membership_stop_scores",
                "membership_log_scores",
            ):
                merged[key] = saved.get(key) if saved["status"] == "completed" else None
            joined.append(merged)
        split = manifest.get("split")
        snapshot(root, joined, splits=(split,) if split else EXPECTED)
        ledger.close()
    return joined
