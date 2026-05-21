# Model artifacts

`model.bin` is a deterministic smoke model trained on synthetic event data. It is included so the API can start immediately after cloning the repository.

For the real project run:

```bash
bash scripts/train_model.sh
```

The command downloads the public dataset, trains the recommender and overwrites `models/model.bin` with the production candidate.
