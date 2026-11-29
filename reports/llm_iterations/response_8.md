# LLM response — iteration 8

*Role: Claude (via Claude Code). Saw prompt_8.md only.*

Two changes are confounded in iterations 6–7: the residual block and the periodic
numeric embedding. To isolate them I keep a single residual block but **remove the
periodic embedding** (back to raw scaled numerics). If this recovers toward the 0.786
baseline, the periodic embedding — not the residual block — was the culprit on this split.

```yaml
layers:
  - {width: 96, activation: gelu, dropout: 0.3, normalization: batch}
optimizer: adamw
learning_rate: 0.0008
weight_decay: 0.001
batch_size: 256
embedding_dim: 12
label_smoothing: 0.1
numeric_embedding: none
numeric_embedding_dim: 4
block_type: residual
```
