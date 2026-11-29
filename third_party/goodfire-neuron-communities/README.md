# Goodfire census and fidelity reference

Unmodified reference from `goodfire-ai/neuron-communities`, commit
`f0fc9db972992ac00598812f998c5ce26ff9f4db`, path `neuron_communities/graph/census.py`.
Git blob SHA: `c2d54587fb13ed1661b54638f7318280c4840ee3`.

The following additional files are retained unchanged from that same commit:

| Local file | Upstream path | Git blob SHA |
| --- | --- | --- |
| `hubs.py` | `neuron_communities/graph/hubs.py` | `503c7a85f8d30e9aa03721d2bd9613009a81c7b3` |
| `subspan.py` | `neuron_communities/eval/subspan.py` | `d565afe38670b29d8033eb64f1dec5d805b57506` |
| `span_local.py` | `neuron_communities/eval/span_local.py` | `d5241ae7d0f9c275e47a1d3c4b7732be9885428c` |

EXP5 adapts its Curveball algorithm and stabilized excess formula to sparse observed pairs,
architecture-derived widths, explicit state, and project persistence. The reference is not
imported by the runtime. Its MIT notice is retained here; tests check shuffle equivalence.
Fidelity is adapted to native architecture hooks, OLMo-specific top-k frequency hubs, and
transactional ledgers. It tests every member-layer subspan without the upstream 24-layer
runtime cutoff. Tests verify reference blob identity, mask behavior on tiny OLMo/Llama models,
same-subspan gating, and full-vocabulary forward KL. This is a bounded emotion experiment,
not a replication of the upstream corpus scale or cached-tail inference optimization.
