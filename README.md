# Property inference attacks in federated learning

Studying whether federated-learning updates reveal properties of a client's training data. The attack classifies clients into high- and low-prevalence groups using updates from shadow clients with known properties.

The code covers Census-Income (KDD) and CelebA, with PyTorch task models and Flower simulations. It includes passive attacker roles, mitigation controls, and measurements of attack performance, task utility, runtime, and communication size.

## Scope

The code supports:

- Federated training with FedAvg
- Shadow training and property inference classifiers
- Different attacker access levels, including individual updates, aggregates, and coalition residuals
- Two-client target-update reconstruction
- Mitigation controls for local training and shared updates
- Storage of captured updates and experiment results

Adversaries are passive: they use information available through their access to the federation without changing the training protocol.


## Datasets and task models

| Dataset | Main task | Inferred property | Task model |
| --- | --- | --- | --- |
| Census-Income (KDD) | Binary income classification | Proportion of female records | MLP |
| CelebA | Smiling classification | Proportion of female records | CNN |

Datasets must be provided locally. The repository does not include raw datasets or prepared image caches.

The Census loader expects `census-income.data` and `census-income.test`. The CelebA loader expects a prepared NumPy archive containing image features, task labels, and property labels.

The file in `artifacts/celeba_identities.npz` contains identity metadata for grouped CelebA splits, not image data.

# Attack and mitigation evaluation

The default attack classifier is logistic regression. An MLP provides a comparison for sensitivity to classifier choice. Both use features extracted from shadow updates.

Attack metrics include ROC AUC, accuracy, F1, and majority-class accuracy. Task utility includes balanced accuracy, task AUC, accuracy, macro-F1, and loss.

Mitigation code covers DP-SGD, dropout, L2 regularization, update sparsification, tensor withholding, and random coordinate masking.

## Repository contents

- [`src/`](src/) contains dataset loading, task models, federated training, attack evaluation, mitigations, metrics, and result storage
- [`configs/`](configs/) | Reference configurations for Census-Income (KDD) and CelebA |
- [`artifacts/`](artifacts/) | CelebA identity metadata |


## Dependencies

The source uses NumPy, pandas, SciPy, scikit-learn, PyYAML, PyTorch, Flower, and Opacus. Flower simulation uses a Ray backend.

Dependency versions are recorded in `requirements.lock.txt`.
