# Prompt to the LLM — free-form iteration 1

You are designing a model for a tabular binary-classification problem. You will
write a **complete, standalone PyTorch program** — your own `nn.Module`, your own
preprocessing of the raw features, your own training loop and hyperparameters.
You are NOT given a search space, a schema, or any encoding to fill in: design
whatever architecture you think best (MLP, ResNet, FT-Transformer, Deep&Cross,
TabTransformer, gated networks, ...).

Dataset (textual description only — you never see the data or the test split):
- ~30,000 credit-card clients; the task is to rank them by probability of
  default next month (a risk score).
- 23 input features, anonymised: a mix of continuous amounts (credit limit, six
  months of bill and payment amounts), a few demographic fields, and six
  months of repayment-status codes. Several columns are low-cardinality
  (categorical-like); the rest are continuous. You must decide which is which.
- Target is binary, imbalanced (~22% positive).
- Metric is ROC-AUC (ranking quality). Secondary: PR-AUC, log-loss.
- CPU only; you are given a wall-clock budget per training run and a seed.

Contract — your file must define:

    ARCHITECTURE_NAME: str
    def fit_predictor(x_train, y_train, x_val, y_val, seed, time_budget_s):
        # train on train, early-stop on val (never touch test), respect the
        # budget and seed; return an object with:
        #   predict_proba(features_frame) -> np.ndarray of P(default)
        #   n_parameters -> int

Write the file. This is the first iteration; there is no prior feedback yet.
