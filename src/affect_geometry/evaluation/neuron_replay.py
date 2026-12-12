"""Batched generation and all-28-label scoring for mixed replay experiments."""

import torch

from affect_geometry.classification.protocol import EMOTIONS, score
from affect_geometry.evaluation.neuron_transfer import NativeNeuronRunner
from affect_geometry.interventions.neuron_replay import ReplayPatch


class NativeReplayRunner(NativeNeuronRunner):
    generation_options = {}

    def _patch(self, edits, positions):
        return ReplayPatch(self.adapter, edits, positions)

    def evaluate(self, info, gold, edits):
        """Rows may belong to different experiments/strengths, sharing one model forward."""
        if not edits:
            return []
        ids = torch.tensor([info["ids"]], device=self.scorer.device).repeat(len(edits), 1)
        positions = [info["prompt_position"]] * len(edits)
        with torch.inference_mode(), self._patch(edits, positions) as patch:
            outputs = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.manifest["max_new_tokens"],
                pad_token_id=self.tokenizer.pad_token_id,
                **self.generation_options,
            )
        stops = self.model.generation_config.eos_token_id
        if stops is None:
            stops = self.tokenizer.eos_token_id
        stops = [stops] if isinstance(stops, int) else list(stops)
        generations = []
        for row, output in enumerate(outputs):
            tokens = output[len(info["ids"]) :].tolist()
            end = next((i for i, token in enumerate(tokens) if token in stops), None)
            if end is not None:
                tokens = tokens[: end + 1]
            raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
            generations.append(
                dict(
                    **score(raw, gold),
                    raw_response=raw,
                    generated_token_ids=tokens,
                    generation_finish_reason="eos" if end is not None else "max_new_tokens",
                    edit_audit=[v for v in patch.audit if v["batch_row"] == row],
                )
            )
        scores = [dict() for _ in edits]
        requests = [(row, label) for row in range(len(edits)) for label in EMOTIONS]
        for start in range(0, len(requests), self.config.score_batch_size):
            batch = requests[start : start + self.config.score_batch_size]
            labels = [label for _, label in batch]
            with (
                torch.no_grad(),
                self._patch(
                    [edits[row] for row, _ in batch],
                    [info["prompt_position"]] * len(batch),
                ),
            ):
                values = self.scorer.forward_path_batch(info["ids"], labels)
            for (row, label), (label_score, stop_score) in zip(batch, values, strict=True):
                a, b = float(label_score), float(stop_score)
                path = self.scorer.paths[label]
                scores[row][label] = dict(
                    label_score=a,
                    stop_score=b,
                    total=a + b,
                    label_tokens=len(path.label_ids),
                    token_ids=list(path.ids),
                )
        return [
            dict(generation=generation, scores=values)
            for generation, values in zip(generations, scores, strict=True)
        ]
