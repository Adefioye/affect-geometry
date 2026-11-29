"""Full-vocabulary clean-to-intervened KL and resumable Goodfire fidelity evaluation."""

import numpy as np
from scipy.special import logsumexp

from affect_geometry.neurons.fidelity import member_subspans, passes_fidelity
from affect_geometry.persistence.correctness_geometry import fingerprint

MODES = ("necessity", "sufficiency", "layer_necessity")


def distribution_metrics(clean_logits, intervened_logits):
    clean, edited = (np.asarray(v, dtype=np.float64) for v in (clean_logits, intervened_logits))
    if (
        clean.ndim != 1
        or clean.shape != edited.shape
        or not np.isfinite(clean).all()
        or not np.isfinite(edited).all()
    ):
        raise ValueError("Fidelity requires finite, equally sized full-vocabulary logit vectors")
    logp, logq = clean - logsumexp(clean), edited - logsumexp(edited)
    p = np.exp(logp)
    kl = float(np.sum(p * (logp - logq)))
    if kl < -1e-9 or not np.isfinite(kl):
        raise ValueError("Invalid clean-to-intervened KL")
    top = int(np.argmax(clean))
    after = int(np.argmax(edited))
    return dict(
        kl=max(kl, 0.0),
        clean_top1=top,
        intervened_top1=after,
        clean_top1_probability=float(p[top]),
        intervened_clean_top1_probability=float(np.exp(logq[top])),
        top1_probability_change=float(abs(p[top] - np.exp(logq[top]))),
        top1_agreement=top == after,
    )


class FidelityEvaluator:
    """Ledgers are injected; no inference or caching depends on held-out selection outcomes."""

    def __init__(self, config, runner_factory, attributions, conditions, spans, prompts):
        self.config, self.runner_factory = config, runner_factory
        self.attributions, self.conditions = attributions, conditions
        self.spans, self.prompts = spans, prompts

    def evaluate(self, row, candidates, hubs):
        sid = row["sample_id"]
        pending = [c for c in candidates if self.prompts.get(c["community_id"] + ":" + sid) is None]
        if not pending:
            return
        runner = self.runner_factory()
        info = runner.encode(row)
        attrs = self.attributions.get(sid)
        if attrs is None:
            attrs = dict(
                rows=runner.attribution(info, row["emotion"]), prompt_hash=info["prompt_hash"]
            )
            self.attributions.put(sid, attrs)
        if attrs["prompt_hash"] != info["prompt_hash"]:
            raise ValueError("Fidelity panel attribution prompt changed")
        active = {(v["layer"], v["channel"]) for v in attrs["rows"]}
        plans, specifications = [], {}
        for candidate in pending:
            cid = candidate["community_id"]
            if not active & {tuple(v) for v in candidate["members"]}:
                self.prompts.put(
                    cid + ":" + sid,
                    dict(
                        community_id=cid,
                        sample_id=sid,
                        emotion=row["emotion"],
                        eligible=False,
                        passed=False,
                        tested_spans=0,
                        certified_spans=0,
                        widest_layers=[],
                    ),
                )
                continue
            subspans = member_subspans(candidate["members"])
            full = sorted({v[0] for v in candidate["members"]})
            for layers in subspans:
                key = fingerprint(dict(community=cid, sample=sid, layers=layers))
                keys = {}
                for mode in MODES:
                    specification = dict(
                        mode=mode,
                        layers=layers,
                        hubs=hubs,
                        members=[]
                        if mode == "layer_necessity"
                        else [v for v in candidate["members"] if v[0] in layers],
                    )
                    condition_key = fingerprint(
                        dict(sample=sid, prompt=info["prompt_hash"], specification=specification)
                    )
                    keys[mode] = condition_key
                    if self.conditions.get(condition_key) is None:
                        specifications[condition_key] = specification
                plans.append((candidate, layers, layers == full, key, keys))
        if specifications:
            clean = runner.prompt_logits(info)
            items = list(specifications.items())
            for start in range(0, len(items), self.config.score_batch_size):
                batch = items[start : start + self.config.score_batch_size]
                logits = runner.fidelity_logits(info, [specification for _, specification in batch])
                if len(logits) != len(batch):
                    raise ValueError("Fidelity inference returned an incomplete batch")
                for (key, specification), value in zip(batch, logits, strict=True):
                    self.conditions.put(
                        key, dict(specification=specification, **distribution_metrics(clean, value))
                    )
        # Upstream subspan evaluation starts from the whole-community necessary pairs.
        # Keep that prerequisite even though this implementation measures every eligible
        # span, so failed pairs remain available for diagnostics rather than disappearing.
        whole_necessity = {
            candidate["community_id"]: self.conditions.get(keys["necessity"])["kl"]
            for candidate, _, full_span, _, keys in plans
            if full_span
        }
        outcomes = {}
        for candidate, layers, full_span, key, keys in plans:
            cid = candidate["community_id"]
            record = self.spans.get(key)
            if record is None:
                metrics = {mode: self.conditions.get(keys[mode]) for mode in MODES}
                record = dict(
                    community_id=cid,
                    sample_id=sid,
                    emotion=row["emotion"],
                    layers=layers,
                    n_layers=len(layers),
                    full_span=full_span,
                    prompt_hash=info["prompt_hash"],
                    clean_top1=metrics["necessity"]["clean_top1"],
                    clean_top1_probability=metrics["necessity"]["clean_top1_probability"],
                    kl_whole_necessity=whole_necessity[cid],
                    whole_community_necessary=(
                        whole_necessity[cid] >= self.config.fidelity_tau_necessity
                    ),
                )
                for mode, metric in metrics.items():
                    for name in ("kl", "top1_probability_change", "top1_agreement"):
                        record[f"{name}_{mode}"] = metric[name]
                record["delta_necessity_sufficiency"] = (
                    record["kl_necessity"] - record["kl_sufficiency"]
                )
                record["delta_layer_sufficiency"] = (
                    record["kl_layer_necessity"] - record["kl_sufficiency"]
                )
                record["passed"] = record["whole_community_necessary"] and passes_fidelity(
                    record["kl_necessity"],
                    record["kl_sufficiency"],
                    record["kl_layer_necessity"],
                    self.config,
                )
                self.spans.put(key, record)
            outcomes.setdefault(cid, []).append(record)
        for cid, values in outcomes.items():
            passed = [r for r in values if r["passed"]]
            widest = (
                min(passed, key=lambda r: (-r["n_layers"], r["kl_sufficiency"], r["layers"]))
                if passed
                else None
            )
            self.prompts.put(
                cid + ":" + sid,
                dict(
                    community_id=cid,
                    sample_id=sid,
                    emotion=row["emotion"],
                    eligible=True,
                    passed=bool(passed),
                    tested_spans=len(values),
                    certified_spans=len(passed),
                    widest_layers=widest["layers"] if widest else [],
                ),
            )
