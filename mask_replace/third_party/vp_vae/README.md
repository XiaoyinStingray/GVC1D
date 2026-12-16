# Vendored official VP-VAE modules

Source: https://github.com/zhai-lw/vp-vae (paper: VP-VAE: Rethinking Vector Quantization via Adaptive Vector Perturbation, Zhai et al., arXiv:2602.17133)
Files copied unchanged from `VP-VAE/vp/`: `vp.py`, `v_utils.py`, `l_utils.py`, `ddp.py`, `__init__.py`.

Local patch (only compatibility, no algorithm change):
- `v_utils.py`: replaced `torch.compile(..., mode='max-autotune')` wrappers on
  the two kNN/assignment helper functions with direct eager calls to avoid
  Inductor Python-version mismatch in the cluster venv. Math is identical.
