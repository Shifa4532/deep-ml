# --- cell 1 ---
import numpy as np
from tinygrad import Tensor
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters


def _get_training_ctx():
    # Newer tinygrad needs Context(TRAINING=1); older versions don't have it.
    # Probe it with a throwaway `with` block instead of inspecting internals.
    try:
        from tinygrad.helpers import Context
        with Context(TRAINING=1):
            pass
        return Context(TRAINING=1)
    except Exception:
        return None


def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.
    """
    opt = Adam(get_parameters(model), lr=lr)

    to_np = lambda a: a.numpy() if isinstance(a, Tensor) else np.asarray(a)

    X_train_np = to_np(X_train).astype(np.float32)
    y_train_np = to_np(y_train).astype(np.int32)
    X_val_np = to_np(X_val).astype(np.float32)
    y_val_np = to_np(y_val).astype(np.int32)

    X_val_t = Tensor(X_val_np)
    y_val_t = Tensor(y_val_np)

    n_samples = X_train_np.shape[0]
    num_batches = (n_samples + batch_size - 1) // batch_size
    history = []

    def run_epoch(X_shuffled, y_shuffled):
        total = 0.0
        for i in range(num_batches):
            s = i * batch_size
            e = min(s + batch_size, n_samples)

            x_batch = Tensor(X_shuffled[s:e])
            y_batch = Tensor(y_shuffled[s:e])

            opt.zero_grad()
            logits = model(x_batch)
            loss = logits.sparse_categorical_crossentropy(y_batch)
            loss.backward()
            opt.step()

            total += loss.item() * (e - s)
        return total

    for epoch in range(epochs):
        perm = np.random.permutation(n_samples)
        X_shuffled = X_train_np[perm]
        y_shuffled = y_train_np[perm]

        Tensor.training = True
        ctx = _get_training_ctx()
        if ctx is None:
            epoch_loss = run_epoch(X_shuffled, y_shuffled)
        else:
            with ctx:
                epoch_loss = run_epoch(X_shuffled, y_shuffled)

        avg_loss = epoch_loss / n_samples

        Tensor.training = False
        val_logits = model(X_val_t)
        val_loss = val_logits.sparse_categorical_crossentropy(y_val_t).item()
        val_preds = val_logits.argmax(axis=1).numpy()
        val_accuracy = float((val_preds == y_val_np).mean())

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(avg_loss),
            "val_loss": float(val_loss),
            "val_accuracy": val_accuracy,
        })

    Tensor.training = True
    return history