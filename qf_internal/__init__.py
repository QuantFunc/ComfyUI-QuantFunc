"""Internal layered package hierarchy for ComfyUI-QuantFunc v0.0.25.

Strict unidirectional DAG:
  L0: _facade, capi, installer
  L1: introspection, runtime_policy, cond_select
  L2: clip, vae, model_patchers, vsr
  L3: enhance
  L4: nodes
"""
