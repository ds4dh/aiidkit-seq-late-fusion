"""Neural network models."""

import torch
import torch.nn as nn


# Recurrent models without late fusion

class SeqClassifier(nn.Module):
    """Recurrent model with an optional concatenation of baseline predictors to the input.

    With static_size=0 it is GRU-Dyn; with static_size>0 it is GRU-Naïve.
    """
    def __init__(self, arch, input_size, hidden_size=64,
                 static_size=0, num_layers=1, dropout=0.2, static_only=False):
        super().__init__()
        self.arch        = arch
        self.static_size = static_size
        self.hidden_size = hidden_size
        self.static_only = static_only
        actual_input = static_size if static_only else (input_size + static_size)
        rnn_cls          = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[arch]
        self.rnn         = rnn_cls(actual_input, hidden_size,
                                   num_layers=num_layers, batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.dropout     = nn.Dropout(dropout)
        self.head        = nn.Linear(hidden_size, 1)

    def forward(self, x_dyn, x_static=None):
        if self.static_only and x_static is not None:
            x = x_static.unsqueeze(1).expand(-1, x_dyn.size(1), -1)
        elif x_static is not None and self.static_size > 0:
            s = x_static.unsqueeze(1).expand(-1, x_dyn.size(1), -1)
            x = torch.cat([x_dyn, s], dim=-1)
        else:
            x = x_dyn
        out = self.rnn(x)[0]
        return self.head(self.dropout(out)).squeeze(-1)


# Late-fusion models

class LateLinear(nn.Module):
    """Late-Linear: the recurrent network receives longitudinal predictors only.

    A linear output layer combines the hidden state with the baseline predictors.
    """
    def __init__(self, dynamic_size, static_size, hidden_size=128,
                 num_layers=1, dropout=0.2, arch='gru'):
        super().__init__()
        rnn_cls  = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[arch]
        self.rnn = rnn_cls(dynamic_size, hidden_size,
                           num_layers=num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_size + static_size, 1)

    def forward(self, x_dyn, x_static):
        h, _ = self.rnn(x_dyn)                                    # (B, T, H)
        s    = x_static.unsqueeze(1).expand(-1, h.size(1), -1)    # (B, T, S)
        fused = torch.cat([self.dropout(h), s], dim=-1)            # (B, T, H+S)
        return self.head(fused).squeeze(-1)                        # (B, T)


class LateGated(nn.Module):
    """Late-Gated: separate longitudinal and baseline pathways combined by a learned gate.

    The longitudinal pathway maps the recurrent hidden state to a logit (f_d).
    The baseline pathway maps the baseline predictors to a logit (f_s).
    The gate g = f_g([h; s]) combines them as g * logit_d + (1 - g) * logit_s.
    """
    def __init__(self, dynamic_size, static_size, hidden_size=128,
                 num_layers=1, dropout=0.2, arch='gru'):
        super().__init__()
        rnn_cls  = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[arch]
        self.rnn = rnn_cls(dynamic_size, hidden_size,
                           num_layers=num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)

        # Longitudinal pathway (f_d)
        self.head_dyn = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        # Baseline pathway (f_s)
        self.head_stat = nn.Sequential(
            nn.Linear(static_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        # Gate (f_g)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size + static_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x_dyn, x_static):
        h, _ = self.rnn(x_dyn)                                    # (B, T, H)
        h_d  = self.dropout(h)
        s    = x_static.unsqueeze(1).expand(-1, h.size(1), -1)    # (B, T, S)

        logit_d = self.head_dyn(h_d).squeeze(-1)                  # (B, T)
        logit_s = self.head_stat(s).squeeze(-1)                   # (B, T)
        g       = self.gate(torch.cat([h_d, s], dim=-1)).squeeze(-1)  # (B, T)

        return g * logit_d + (1 - g) * logit_s                    # (B, T)


# Generative model for the log error-ratio

class GenerativeGRU(nn.Module):
    """GRU that predicts the longitudinal predictors of the next time step.

    Two instances are trained, on positive and on negative transitions.
    After training, they are frozen and used to compute the log error-ratio.
    """

    def __init__(self, input_size, n_cont, hidden_size=64):
        super().__init__()
        self.n_cont = n_cont
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h)

    def compute_step_mse(self, x):
        """Return the prediction error of each step: MSE (continuous) plus BCE (binary predictors)."""
        with torch.no_grad():
            preds = self.forward(x)
            pred_shifted = preds[:, :-1, :]
            target = x[:, 1:, :]

            pred_cont = pred_shifted[:, :, :self.n_cont]
            true_cont = target[:, :, :self.n_cont]
            step_loss = ((pred_cont - true_cont) ** 2).mean(dim=-1)

            if self.n_cont < x.shape[-1]:
                pred_bin = pred_shifted[:, :, self.n_cont:]
                true_bin = torch.clamp(target[:, :, self.n_cont:], 0.0, 1.0)
                loss_bin = torch.nn.functional.binary_cross_entropy_with_logits(
                    pred_bin, true_bin, reduction='none').mean(dim=-1)

                step_loss = step_loss + loss_bin

        return step_loss