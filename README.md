# ple-actions-pilot

Feasibility test: run the public PLE dev-set eval (`eval/run.py` from
[google-research/ple](https://github.com/google-research/ple), Docker + Harbor) on a free GitHub-hosted runner,
with `gpt-oss-120b` served through the Kaggle Model Proxy.

- `entry/`: the kit's own sample entry `sample_submissions/local-model` (Apache-2.0, unchanged).
- `relay/kaggle_proxy_relay.py`: local OpenAI-compatible relay that mints short-lived Kaggle proxy tokens.
- `relay/Caddyfile`: the kit's key gate in front of the relay.
- `.github/workflows/pilot.yml`: manual workflow, one job per dev task.

Repository secrets: `KAGGLE_API_TOKEN` (Kaggle Model Proxy) and `HF_TOKEN` (read access to the gated dev dataset).
