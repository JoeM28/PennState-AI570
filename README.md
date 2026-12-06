# Predicting Round Results on Dust 2 in CS:GO

**DAAN 570 – Deep Learning, Spring 2026 · Team 11:** Marshall Malino, Joe Mohan

## Abstract

Using 20,225 `de_dust2` rounds from 804 ESEA matches ([Kaggle: CS:GO Competitive Matchmaking Data](https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage)), we predict three things from a round's starting context (buy type, equipment value, score, and players' history on all maps) and its first 10 seconds:

1. **Round winner** (CT or T)
2. **Bomb plant** (does the T side plant?)
3. **Death zones** (where players die later in the round)

One multi-task network serves all three outputs. We compare an MLP, an LSTM, a CNN + ConvLSTM and a graph + Transformer model, plus an ensemble, against logistic-regression and majority baselines. On held-out matches the best models reach **0.68 accuracy** and **0.745 ROC-AUC** for the round winner, with well-calibrated probabilities.

## Results (test set: 3,050 rounds from 122 unseen matches)

| Model | Winner accuracy | Winner ROC-AUC | Plant ROC-AUC | Death zones top-3 |
|---|---|---|---|---|
| Majority / most-common zones | 0.535 | 0.500 | 0.500 | 0.753 |
| Logistic regression | 0.673 | 0.742 | 0.659 | – |
| MLP | 0.678 | 0.744 | 0.658 | 0.757 |
| LSTM | 0.669 | 0.738 | 0.647 | 0.730 |
| CNN + ConvLSTM | 0.680 | 0.742 | 0.657 | 0.756 |
| Graph + Transformer | 0.671 | 0.742 | 0.651 | 0.740 |
| **Ensemble** | **0.679** | **0.745** | **0.657** | **0.752** |

> **Known issue:** round start times in the data include the 15-second freeze time, so the first-10-second window is empty in this version. The sequence, radar and graph models therefore rely on the pre-round features. Starting the window after freeze time is the first planned fix.

## Files

| File | Description |
|---|---|
| `Predicting_Round_Results_Dust2_v5.ipynb` | The notebook (all code) |

## Requirements

- Python 3.10+
- TensorFlow 2.16+ (Keras 3), pandas, NumPy, scikit-learn, Matplotlib, Jupyter
- 8 GB RAM or more; no GPU needed

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib jupyter
```

## Data

The data is not included in this repository. Download it from [Kaggle](https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage) and put these files in one folder:

```
esea_master_dmg_demos.part1.csv        esea_master_dmg_demos.part2.csv
esea_master_grenades_demos.part1.csv   esea_master_grenades_demos.part2.csv
esea_master_kills_demos.part1.csv      esea_master_kills_demos.part2.csv
esea_meta_demos.part1.csv              esea_meta_demos.part2.csv
map_data.csv
```

Optional:

- `dust2_callouts.csv` – named map zones (otherwise an 8×8 grid is used)
- `de_dust2_radar.png` – radar background for plots

## How to run

**1. Point the notebook at your data folder** (the default is `C:\Users\mohan\Downloads\data`):

```bash
# Windows (Command Prompt)
set CSGO_DATA_DIR=C:\path\to\data

# macOS / Linux
export CSGO_DATA_DIR=/path/to/data
```

Optional: set `EPOCHS=10` the same way for a quicker test run (default 40, with early stopping).

**2a. Run interactively**

```bash
jupyter notebook Predicting_Round_Results_Dust2_v5.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**.

**2b. Or run from the command line**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Predicting_Round_Results_Dust2_v5.ipynb
```

Run all cells in order; the evaluation cells need every model trained first. A full run on CPU takes under 30 minutes.

## References

- Marshall, S., Mavromoustakos Blom, P., & Spronck, P. (2022). Enabling real-time prediction of in-game deaths through telemetry in Counter-Strike: Global Offensive. *FDG '22*, ACM. https://doi.org/10.1145/3555858.3555859
- Liang, D., Li, J., & Yin, J. (2025). Enhanced location prediction for wargaming with graph neural networks and transformers. *Applied Sciences, 15*(4), 1723. https://doi.org/10.3390/app15041723
- Rao, J., Gui, T., Wu, H., Wang, Y., & Xie, W. (2026). GenTac: Generative modeling and forecasting of soccer tactics. arXiv:2604.11786. https://arxiv.org/abs/2604.11786
- Kp. (2018). CS:GO Competitive Matchmaking Data. Kaggle. https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage
