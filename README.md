# Predicting Round Results on Dust 2 in CS:GO

**DAAN 570 – Deep Learning, Spring 2026 · Team 11:** Marshall Malino, Joe Mohan

## Abstract

Using 20,225 `de_dust2` rounds from 804 ESEA matches ([Kaggle: CS:GO Competitive Matchmaking Data](https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage)), we predict three things from a round's starting context (buy type, equipment value, score, and players' history on all maps) and its first 10 seconds:

1. **Round winner** (CT or T)
2. **Bomb plant** (does the T side plant?)
3. **Death zones** (where players die later in the round)

One multi-task network serves all three outputs. We compare an MLP, an LSTM, a CNN + ConvLSTM and a graph + Transformer model, plus an ensemble, against logistic-regression and majority baselines. On held-out matches the best model (a tuned MLP) reaches **0.68 accuracy** and **0.743 ROC-AUC** for the round winner, with well-calibrated probabilities.

**v6** adds hyper-parameter tuning (grid search), a `tf.data` input pipeline, TensorBoard logging, and saved models.

## Results (test set: 3,050 rounds from 122 unseen matches)

| Model | Winner accuracy | Winner ROC-AUC | Plant ROC-AUC | Death zones top-3 |
|---|---|---|---|---|
| Majority / most-common zones | 0.535 | 0.500 | 0.500 | 0.753 |
| Logistic regression | 0.673 | 0.742 | 0.659 | – |
| **MLP (tuned)** | **0.678** | **0.743** | **0.659** | **0.757** |
| LSTM | 0.669 | 0.734 | 0.649 | 0.722 |
| CNN + ConvLSTM | 0.669 | 0.736 | 0.649 | 0.738 |
| Graph + Transformer | 0.670 | 0.741 | 0.649 | 0.743 |
| Ensemble | 0.672 | 0.742 | 0.655 | 0.754 |

**Hyper-parameter tuning (MLP):** a grid search over 24 settings (width 64/128/256, dropout 0.2/0.4, learning rate 1e-3/3e-4, batch 64/256), scored on validation AUC. Best: 64 units, dropout 0.4, learning rate 0.001, batch 256 (validation mean AUC 0.698; range 0.681–0.698).

> **Known issue:** round start times in the data include the 15-second freeze time, so the first-10-second window is empty in this version. The sequence, radar and graph models therefore rely on the pre-round features. Starting the window after freeze time is the first planned fix.

## Files

| File | Description |
|---|---|
| `Predicting_Round_Results_Dust2_v6.ipynb` | The notebook (all code) |

Running the notebook creates:

| Folder | Contents |
|---|---|
| `models/` | Saved models (`*.keras`), best-weight checkpoints (`*.weights.h5`), the fitted scaler (`tabular_scaler.joblib`), tuning and test results (CSV) |
| `logs/` | TensorBoard logs, one folder per model |

## Requirements

- Python 3.10+
- TensorFlow 2.16+ (Keras 3), TensorBoard, pandas, NumPy, scikit-learn, joblib, Matplotlib, Jupyter
- 8 GB RAM or more; no GPU needed

```bash
pip install tensorflow tensorboard pandas numpy scikit-learn joblib matplotlib jupyter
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

Optional, set the same way:

- `EPOCHS=10` for a quicker test run (default 40, with early stopping)
- `TUNE=0` to skip the grid search and use the default MLP settings
- `CSGO_MODEL_DIR` / `CSGO_LOG_DIR` to change where models and TensorBoard logs are written (default `models` and `logs`)

**2a. Run interactively**

```bash
jupyter notebook Predicting_Round_Results_Dust2_v6.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**.

**2b. Or run from the command line**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Predicting_Round_Results_Dust2_v6.ipynb
```

Run all cells in order; the evaluation cells need every model trained first. A full run on CPU, including the grid search, takes about 20 minutes.

**3. View the training logs in TensorBoard**

```bash
tensorboard --logdir logs
```

Then open http://localhost:6006.

**4. Reuse a saved model**

```python
import keras, joblib
model = keras.models.load_model("models/MLP.keras")
scaler = joblib.load("models/tabular_scaler.joblib")
```

## References

- Marshall, S., Mavromoustakos Blom, P., & Spronck, P. (2022). Enabling real-time prediction of in-game deaths through telemetry in Counter-Strike: Global Offensive. *FDG '22*, ACM. https://doi.org/10.1145/3555858.3555859
- Liang, D., Li, J., & Yin, J. (2025). Enhanced location prediction for wargaming with graph neural networks and transformers. *Applied Sciences, 15*(4), 1723. https://doi.org/10.3390/app15041723
- Rao, J., Gui, T., Wu, H., Wang, Y., & Xie, W. (2026). GenTac: Generative modeling and forecasting of soccer tactics. arXiv:2604.11786. https://arxiv.org/abs/2604.11786
- Kp. (2018). CS:GO Competitive Matchmaking Data. Kaggle. https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage
https://doi.org/10.1145/3555858.3555859
- Liang, D., Li, J., & Yin, J. (2025). Enhanced location prediction for wargaming with graph neural networks and transformers. *Applied Sciences, 15*(4), 1723. https://doi.org/10.3390/app15041723
- Rao, J., Gui, T., Wu, H., Wang, Y., & Xie, W. (2026). GenTac: Generative modeling and forecasting of soccer tactics. arXiv:2604.11786. https://arxiv.org/abs/2604.11786
- Kp. (2018). CS:GO Competitive Matchmaking Data. Kaggle. https://www.kaggle.com/datasets/skihikingkevin/csgo-matchmaking-damage
