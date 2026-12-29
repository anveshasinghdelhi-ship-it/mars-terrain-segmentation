# Mars Terrain Segmentation and Risk Assessment

A small PyTorch U-Net experiment for segmenting AI4Mars rover images and exploring a heuristic terrain-risk map.

> This is an experiment, not rover navigation or safety software.

## Visual demo

## Visual demo

![Mars terrain segmentation and heuristic risk output](mars_terrain_demo.png)

## Run the notebook

[Open the experiment in Google Colab](https://colab.research.google.com/github/anveshasinghdelhi-ship-it/mars-terrain-segmentation/blob/main/mars_terrain_experiment.ipynb)

## Dataset

The original [AI4Mars dataset](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) is from NASA/JPL. This MVP uses the Curiosity-focused AI4Mars v0.1 data from the [Hugging Face Parquet mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS).

- One training shard: 1,395 rows; 1,031 usable image-mask pairs
- Split: 824 training and 207 validation pairs
- `test_min3`: 322 rows
- Images and masks resized to 256 × 256
- Mask value `255` is unlabeled and ignored during loss and metrics
- Raw dataset files are not included

## Model

- Compact PyTorch U-Net, 482,788 parameters
- Four classes: soil, bedrock, sand, big rock
- AdamW, learning rate `0.001`, batch size 8, three epochs
- Cross-entropy with `ignore_index=255`
- Weighted run uses normalized inverse-square-root class weights from training pixels

## Results

### Matched validation comparison

| Run | Best epoch | Mean IoU | Mean Dice | Big-rock IoU |
|---|---:|---:|---:|---:|
| Unweighted control | 3 | 0.4110 | 0.5189 | 0.0000 |
| Class-weighted | 2 | 0.4150 | 0.5515 | 0.0881 |

Class-weighted model validation precision / recall:

| Class | Precision | Recall |
|---|---:|---:|
| Soil | 0.9209 | 0.4816 |
| Bedrock | 0.8094 | 0.8035 |
| Sand | 0.4814 | 0.8137 |
| Big rock | 0.0932 | 0.6192 |

### Initial unweighted test baseline

Mean IoU: `0.3040` · Mean Dice: `0.4313`

The test split was used for an initial unweighted baseline before the weighted experiment. The weighted model was evaluated on validation only. Treat the initial test result as exploratory, not an untouched final estimate.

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
