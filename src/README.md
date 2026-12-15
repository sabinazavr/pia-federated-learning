# Source code

Implementation for federated training, property inference attacks, mitigation controls, and evaluation.

## Modules

| Module | Purpose |
| --- | --- |
| [`config.py`](config.py) | Configuration dataclasses and YAML loading |
| [`data.py`](data.py) | Dataset loading, preprocessing, data splits, and client partitioning |
| [`models.py`](models.py) | Census MLP and CelebA CNN |
| [`fl.py`](fl.py) | Local training, Flower FedAvg simulation, and update capture |
| [`capture.py`](capture.py) | Storage and loading of updates, global parameters, and tensor layouts |
| [`attack.py`](attack.py) | Shadow replay, attacker observations, feature extraction, and classifiers |
| [`mitigations.py`](mitigations.py) | Mitigation definitions and layer leakage scoring |
| [`experiment.py`](experiment.py) | Running experiments and summarizing results |
| [`metrics.py`](metrics.py) | Attack metrics, task utility, and leakage estimates |
| [`cost.py`](cost.py) | Communication size estimates, time spent on each experiment step, and hardware information |
| [`two_party.py`](two_party.py) | Two-client partitions|
| [`celeba_identity.py`](celeba_identity.py) | Identity metadata for grouped CelebA splits |
| [`records.py`](records.py) | Reading stored attack scores from different result formats |
| [`unitstore.py`](unitstore.py) | Separate JSON files for experiment units and derived summaries |

## Main entry points

`experiment.run(cfg, seed)` executes one configuration and seed. It loads and partitions the data, trains the federation, evaluates the attack and task model, and returns a result dictionary. Captured observations are written during the run.

`experiment.run_config(cfg, debug=False)` runs every seed in `cfg.eval.seeds`, aggregates the results, and writes the resolved configuration and result records.
