"""Saving and loading of models, metadata and predictions."""

import os
import json
import torch
import pandas as pd


def save_model(model, config_name, seed, output_dir, extra_meta=None):
    """Save model weights (.pt) and metadata (.json) to <output_dir>/saved_models/.

    extra_meta should contain model_class, arch, hidden_size, n_dynamic, n_static and use_llr.
    These keys are needed to rebuild the model for attribution.
    """
    os.makedirs(os.path.join(output_dir, 'saved_models'), exist_ok=True)
    base = os.path.join(output_dir, 'saved_models', f'{config_name}_seed{seed}')
    torch.save(model.state_dict(), base + '.pt')
    meta = {}
    if extra_meta:
        meta.update(extra_meta)
    with open(base + '.json', 'w') as f:
        json.dump(meta, f, indent=2)


def load_model(model, checkpoint_path, device='cpu'):
    """Load weights into an instantiated model and return it in eval mode."""
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def load_meta(json_path):
    """Load the metadata saved with a model checkpoint."""
    with open(json_path) as f:
        return json.load(f)


def save_predictions(patientkeys, time_steps, y_true, y_prob,
                     config_name, seed, output_dir, split='test'):
    """Save per-patient-month predictions to <output_dir>/predictions/.

    Inputs must exclude padded time steps.
    Validation predictions get a '_val' suffix.
    Columns: patientkey, time_step, y_true, y_prob, config, seed.
    """
    os.makedirs(os.path.join(output_dir, 'predictions'), exist_ok=True)
    suffix = '_val' if split == 'val' else ''
    path = os.path.join(output_dir, 'predictions', f'{config_name}_seed{seed}{suffix}.csv')
    pd.DataFrame({
        'patientkey': patientkeys,
        'time_step':  time_steps,
        'y_true':     y_true,
        'y_prob':     y_prob,
        'config':     config_name,
        'seed':       seed,
    }).to_csv(path, index=False)