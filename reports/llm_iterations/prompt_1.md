# Prompt to the LLM — iteration 1

You are a machine-learning engineer. Design a multilayer perceptron (MLP) for binary
classification on tabular data. You will NOT see the data or any test results; you only
get this description and, in later turns, the validation score of your previous design.

**Dataset description** (default of credit card clients, Yeh & Lien 2009):
- 30,000 rows; training split 21,000 rows, validation 4,500 rows.
- Target: "client defaults next month", 22.1% positive rate.
- 14 numeric features (credit limit, age, 6 monthly bill amounts, 6 monthly payment
  amounts) — standard-scaled; amounts are heavy-tailed.
- 9 categorical features encoded as integer indices for embeddings: SEX (3 levels),
  EDUCATION (8), MARRIAGE (5), and six repayment-status codes PAY_0..PAY_6
  (~11 levels each, ordinal-ish: -2..8, where positive = months of delay).
- Class imbalance is handled by the training loop (pos_weight in BCE loss).
- Optimisation metric: validation ROC-AUC. Training uses early stopping (patience 8,
  max 60 epochs) on validation ROC-AUC.

**Answer format** — a YAML architecture spec:

```yaml
layers:            # 1-6 hidden layers
  - {width: int, activation: relu|gelu|silu|tanh|leaky_relu, dropout: 0-0.9, normalization: none|batch|layer}
optimizer: adam|adamw|sgd|rmsprop
learning_rate: float
weight_decay: float
batch_size: int
embedding_dim: int   # shared embedding width for all categorical features
```

Explain your reasoning briefly, then give the YAML. Propose ONE architecture.
