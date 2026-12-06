# From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction

This repository contains code and datasets for the paper: From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction.

## Environment Setup

Install requirements:

```bash
pip install -r requirements.txt
```

## Datasets

The `Datasets` folder contains two benchmark datasets: `Wiki-ZSL`, and `FewRel`.

## G-NSR Training & Evaluation:

To train and evaluate the model on the `FewRel` dataset under the `m=15` setting, execute the following command:

```bash
python main.py \
--encoder_name="google-bert/bert-base-uncased" \
--dataset="fewrel" \
--num_unseen_labels="unseen_15"
```

### In-Domain with Dev Checkpoint Selection

To select the best epoch per seed on `dev` and evaluate that checkpoint once on `test` (checkpoints saved under `./checkpoints/in_domain_dev/`):

```bash
python main.py \
--encoder_name="google-bert/bert-base-uncased" \
--dataset="fewrel" \
--num_unseen_labels="unseen_15" \
--select_by_dev
```

### Cross-Domain (FewRel -> PubMed & NYT)

Download and prepare the raw FewRel, PubMed, and NYT datasets directly into `./Datasets/`:

```bash
python preprocess_cross_domain.py
```

Train on FewRel (75 train / 5 held-out dev relations), select the best checkpoint by FewRel dev F1, and evaluate on both PubMed and NYT under `m = 5` and `m = 10` (results saved to `./logs/` and `./logs/scores/`):

```bash
python main.py \
--encoder_name="google-bert/bert-base-uncased" \
--dataset="fewrel" \
--cross_domain
```

*Note:* If encountering issues loading the `google-bert/bert-base-uncased` model, we recommend manually downloading the model and updating the `encoder_name` parameter to the local model path.