# Personalization Under Constraint

MSc thesis project on recommender systems under constrained behavioral identity.

## Research Question

How do standard sequential recommender architectures degrade as available user history shrinks at inference time, and where do their performance orderings change across the cold-to-warm spectrum?

## Dataset

RetailRocket e-commerce dataset.

Expected raw files:

- `data/raw/events.csv`
- `data/raw/item_properties_part1.csv`
- `data/raw/item_properties_part2.csv`
- `data/raw/category_tree.csv`

Raw data is not included in this repository.

## Models

- Popularity baseline
- ItemKNN
- EASE-R
- GRU4Rec
- SASRec

## Evaluation

Primary metrics:

- Recall@10
- NDCG@10
- MRR

Secondary metrics:

- Catalog coverage
- Exposure Gini
- Popularity bias

## Project Structure

```text
data/
  raw/
  processed/
notebooks/
src/
outputs/
configs/