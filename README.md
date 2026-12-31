# Mars Terrain Segmentation and Risk Assessment

A small PyTorch U-Net experiment for segmenting AI4Mars rover images and exploring a heuristic terrain-risk map.

> This is an experiment, not rover navigation or safety software.

## Visual demo

![Mars terrain segmentation and heuristic risk output](mars_terrain_demo.png)

## Run the notebook

[Open the experiment in Google Colab](https://colab.research.google.com/github/anveshasinghdelhi-ship-it/mars-terrain-segmentation/blob/main/mars_terrain_experiment.ipynb)

## Dataset

The original [AI4Mars dataset](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) is from NASA/JPL. This experiment uses the Curiosity-focused AI4Mars v0.1 data from the [Hugging Face Parquet mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS).

- Used three of the 13 training shards: 4,185 rows total and 3,401 usable image-mask pairs
- Split images into training, validation, and held-out test sets by rover site-drive group, preventing a location group from crossing splits
- Split sizes: 2,454 training, 506 validation, and 441 test pairs across 937 groups; no site-drive groups were shared between splits
- The test set is held out within this experiment. Shard 0 appeared in earlier exploratory runs, so this is not an untouched project-wide test set
- An earlier exploratory baseline used `test_min3` (322 rows); the results below use the grouped test split described above
- Images and masks resized to 256 × 256
- Mask value `255` is unlabelled and ignored during loss and metrics
- Raw dataset files are not included

## Model

- Compact PyTorch U-Net, 482,788 parameters
- Four classes: soil, bedrock, sand, big rock
- AdamW, learning rate `0.001`, batch size 8, three epochs
- Cross-entropy with `ignore_index=255`
- Weighted run uses normalized inverse-square-root class weights from training pixels

## Results

Test metrics are mean ± standard deviation across three training seeds. The test groups were kept separate from training and validation groups in this run.

| Variant | Test mean IoU | Test mean Dice |
|---|---:|---:|
| Unweighted | 0.5418 ± 0.0179 | 0.6252 ± 0.0130 |
| Class-weighted | 0.5782 ± 0.0314 | 0.7023 ± 0.0208 |

| Terrain | Unweighted IoU | Weighted IoU | Weighted precision | Weighted recall |
|---|---:|---:|---:|---:|
| Soil | 0.7712 ± 0.0229 | 0.7301 ± 0.0689 | 0.8434 ± 0.0188 | 0.8439 ± 0.0785 |
| Bedrock | 0.8279 ± 0.0126 | 0.7978 ± 0.0091 | 0.9160 ± 0.0403 | 0.8633 ± 0.0471 |
| Sand | 0.5681 ± 0.0371 | 0.5647 ± 0.0968 | 0.6764 ± 0.0731 | 0.7710 ± 0.1038 |
| Big rock | 0.0000 ± 0.0000 | 0.2201 ± 0.0253 | 0.2918 ± 0.0931 | 0.5333 ± 0.1182 |

The weighted model improves big-rock detection while trading away some performance on the other terrain classes.

## Heuristic risk experiment

- Soil and bedrock → low risk
- Sand → medium risk
- Big rock → high risk

Weighted-model validation precision / recall: low `0.9641 / 0.7926`, medium `0.4814 / 0.8137`, high `0.0932 / 0.6192`.

This mapping is an assumption, not a validated rover safety rule. High-risk regions are possible hazards for review. The model does not account for slope, geometry, rover mechanics, or mission-planning constraints.

## Limitations

Only one training shard was used, training lasted three epochs at 256 × 256, and big-rock precision remains low. Results should not be generalized to rover deployment.

## Sources

- [NASA/JPL AI4Mars](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars)
- [AI4MARS Parquet mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS)
