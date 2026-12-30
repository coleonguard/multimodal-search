# Multi · commercial profile

Use `profile="commercial"` or `--profile commercial`. [multi.json](multi.json) contains all four fitted parameters of `multi-breakfast-fineart-v1`. Keep this notice with the file. The worker verifies the SHA-256 digest on first use. Deployment needs no training recordings, action prototypes or research weights.

## Data credits

Both sources below are published under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The license permits commercial adaptation with attribution. Retain the credits, links and description of changes when sharing this adaptation. The authors and publishers do not endorse this model.

- [Breakfast Actions](https://huggingface.co/datasets/Serrelab/breakfast-actions/tree/fff79078e53e2ad6524d1a716bba06f0edb4fb58) from the [Serre Lab, Brown University](https://serre.lab.brown.edu/breakfast-actions-dataset.html). Hilde Kuehne, Ali Arslan and Thomas Serre, CVPR 2014. Reduced Fisher features by Hilde Kuehne, Juergen Gall and Thomas Serre, WACV 2016. We sampled the published visual features, constructed action queries from other participants, estimated action durations, fitted a window scorer and selected settings on separate participants.
- [FineART](https://huggingface.co/datasets/lerobot/FineART/tree/15746b76ddc21ffd38d73888fefe2e7a1496385b) by Scale AI and Hugging Face LeRobot, [Jade Choghari et al., 2026](https://arxiv.org/abs/2609.36416). We converted human-written subtask timestamps in three shards into durations and combined their median with the Breakfast training median. FineART video and text from a separate episode are used only to check the worker.

## Scope

The profile describes the inputs used to fit this interval scorer. The shared [EmbeddingGemma 2 export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) is a separate, unchanged Google DeepMind model distributed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Keep applicable upstream licenses and notices when redistributing it. Its original pretraining corpus has not been independently audited here. Review the rights for any replacement encoder and indexed media separately.

[Training procedure and limits](../../../experiments/commercial/README.md) · [Fit record](../../../experiments/commercial/fit.json) · [Input revisions and digests](../../../experiments/commercial/data.py)
