import numpy as np


class TwoLayerNet:
    """Two-layer neural network trained using numerical gradients."""

    def __init__(
        self, input_size, hidden_size, output_size, seed=42
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        rng = np.random.default_rng(seed)

        self.params = {
            "W1": rng.normal(
                0.0,
                np.sqrt(1.0 / input_size),
                (input_size, hidden_size),
            ),
            "b1": np.zeros(hidden_size, dtype=np.float64),
            "W2": rng.normal(
                0.0,
                np.sqrt(1.0 / hidden_size),
                (hidden_size, output_size),
            ),
            "b2": np.zeros(output_size, dtype=np.float64),
        }

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-x))

    def logits(self, x):
        x = np.asarray(x, dtype=np.float64)

        if x.ndim == 1:
            x = x.reshape(1, -1)

        hidden = self.sigmoid(
            x @ self.params["W1"] + self.params["b1"]
        )

        return hidden @ self.params["W2"] + self.params["b2"]

    def predict_proba(self, x):
        scores = self.logits(x)

        # Subtracting the maximum prevents exponential overflow.
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)

        return exp_scores / np.sum(
            exp_scores, axis=1, keepdims=True
        )

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)

    def loss(self, x, y):
        """Mean cross-entropy loss; y contains integer class labels."""
        y = np.asarray(y, dtype=np.int64).reshape(-1)
        scores = self.logits(x)

        # Stable log-softmax calculation.
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        log_probs = shifted - np.log(
            np.sum(np.exp(shifted), axis=1, keepdims=True)
        )

        return float(
            -np.mean(log_probs[np.arange(len(y)), y])
        )

    def accuracy(self, x, y):
        y = np.asarray(y, dtype=np.int64).reshape(-1)
        return float(np.mean(self.predict(x) == y))

    def numerical_gradient(self, x, y, h=1e-4):
        """Calculate each parameter derivative by central differences."""
        gradients = {}

        for name, parameter in self.params.items():
            gradient = np.zeros_like(parameter)

            for index in np.ndindex(parameter.shape):
                original_value = parameter[index]

                try:
                    parameter[index] = original_value + h
                    loss_plus = self.loss(x, y)

                    parameter[index] = original_value - h
                    loss_minus = self.loss(x, y)
                finally:
                    # Restore the parameter after perturbing it.
                    parameter[index] = original_value

                gradient[index] = (
                    loss_plus - loss_minus
                ) / (2.0 * h)

            gradients[name] = gradient

        return gradients