# NASA Predictive Maintenance: Remaining Useful Life (RUL) Prediction

Neural Networks course project (AIE231), Alamein International University.
Predicting how many operating cycles a turbofan engine has left before it fails, from its sensor readings.

\---

## 1\. Problem statement

**User:** a maintenance planner who schedules engine servicing.
**Prediction:** given the last 30 cycles of sensor readings of an engine, predict its **Remaining Useful Life (RUL)**, the number of operating cycles left before failure (a regression task).
**Cost of a wrong prediction:** an error in either direction is costly. Predicting too *little* life triggers an early, unnecessary maintenance and wastes engine life. Predicting too *much* life (a *late* prediction) is worse, because the engine may fail before it is serviced.

## 2\. Dataset

|||
|-|-|
|Name|NASA C-MAPSS turbofan engine degradation simulation, subset **FD001**|
|Content|Run-to-failure sensor data of simulated engines: 1 operating condition, 1 fault mode (HPC degradation)|
|Files|`PM\_train.csv` (20,631 rows, 100 engines), `PM\_test.csv` (13,096 rows, 100 engines), `PM\_truth.csv` (true RUL of the 100 test engines)|
|Columns|engine `id`, `cycle`, 3 operational settings, 21 sensors|
|Source|NASA Prognostics Center of Excellence Data Repository: [https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)|
|Terms|Publicly released by NASA for research. The data owners ask users to cite the source (see [References](#10-references)).|
|Data quality|No missing values and no duplicate rows. The sensor readings are noisy, and 7 of the 24 settings/sensors are constant.|

The raw data is **not stored in this repository**. See [How to run](#6-how-to-run).

## 3\. Task definition and metrics

* **Input:** a window of 30 consecutive cycles x 18 features, shape `(30, 18)`.
* **Output:** one number, the predicted RUL in cycles.
* **Loss:** mean squared error (MSE) for the Neural Networks.
* **Primary metric:** **RMSE** in cycles on the 100 test engines. It penalises large errors, which are the costly ones for maintenance planning.
* **Secondary metrics:** MAE (cycles), R2, and the **NASA asymmetric score**, which penalises *late* predictions more than early ones, matching the cost of errors above. Lower is better for RMSE, MAE and NASA score.
* **Test set:** the last 30 cycles of each test engine, with the true RUL from `PM\_truth.csv`. It is used **once, for final reporting only**. Models are chosen on the validation set.

## 4\. Data preparation (leak-free)

Implemented in `src/data.py`, run from `notebooks/02\_data\_preprocessing.ipynb`.

1. **Target:** `RUL = last cycle of the engine - current cycle` for each training row, **capped at 125 cycles**. The cap is the decision taken in the EDA: the sensors of a healthy engine barely move during its first 125 cycles, so an uncapped target (up to 361 cycles) asks the model for a number its input does not contain. The cap is applied once, in `add\_rul(cap=125)`, and every model in this project, the three baselines and the three Neural Networks, is trained and scored on that same target. After the cap the mean training RUL is 80.81, which is the number the trivial baseline predicts.
2. **Split by engine:** 80 training engines / 20 validation engines (`GroupShuffleSplit`, seed 42). No engine appears in both sets, so no engine leaks across the split.
3. **Constant features removed** (decided on the training engines only): `setting3, s1, s5, s10, s16, s18, s19`. This leaves 18 input features.
4. **Scaling:** `StandardScaler` fitted on the training engines only, then applied to validation and test.
5. **Windows:** sliding windows of 30 cycles over each engine, target = RUL at the last cycle of the window (14,241 training windows). For the test set, only the last window of each engine is used, because the true RUL refers to the end of the observed trajectory.
6. **Export:** the prepared arrays are saved to `prepared\_data.npz`, so that every model starts from the same data.
7. **Validation protocol:** no engine and no fitted statistic crosses from validation into training. Validation is scored in two views. **(a) All validation windows** (3,490 windows): this is what Early Stopping monitors, because thousands of windows give a stable stopping signal. **(b) Per-engine cutoffs** (100 rows, 5 evenly spaced points along each of the 20 validation engines): one prediction per trajectory, which is the shape of the test set, so this is the view used to compare models and choose hyperparameters. The test set is scored once, at the end, and never used for a choice.

## 5\. Results (test set, 100 engines)

Implemented in `src/models.py` and `src/evaluate.py`, run from `notebooks/BaselineModels.ipynb`. All three baselines use the flattened window (540 values). Hyperparameters were chosen on the validation set only. The three Neural Networks are trained in `notebooks/03\_model\_a\_simplernn.ipynb` and `notebooks/04\_models\_b\_c\_lstm\_gru.ipynb`, on the same windows, the same engine split and the same capped target, and scored with the same metrics on the same 100 test engines.

|Model|Test RMSE|Test MAE|Test R2|Test NASA score|
|-|-|-|-|-|
|Trivial (always predicts the mean training RUL, 80.81)|41.89|36.14|-0.016|19,106|
|Ridge Regression (alpha = 1000)|17.32|14.22|0.826|**441**|
|Random Forest (100 trees)|18.04|13.48|0.811|536|
|Model A, SimpleRNN (6,369 parameters)|16.70|12.00|0.838|575|
|Model B, LSTM (34,209 parameters)|17.40|12.46|0.825|477|
|Model C, GRU (26,081 parameters)|**16.36**|**11.87**|**0.845**|464|

The two learned baselines cut the RMSE by about 57-59% compared with the trivial baseline (41.89 to 17.32 and to 18.04). The SimpleRNN and the GRU beat both baselines on RMSE; the LSTM (17.40) is a hair behind Ridge (17.32) and ahead of the Random Forest. The GRU is the best model on RMSE, MAE and R2. Ridge keeps the best NASA score (441), so RMSE and the NASA score disagree on that metric; both are reported because which one matters depends on whether an early or a late prediction is the more expensive mistake.

Every run is one row of `experiments/experiment\_log.csv`, with its hyperparameters, parameter count, epochs, training time and both validation views. `experiments/baseline\_results.csv` keeps the baseline table in the older wide format.

**Single seed.** Every number above is one run with seed 42. TensorFlow on a GPU is not bit-reproducible, so re-running the same notebook with the same seed moves the numbers: a second run of Model A moved its test RMSE from 18.26 to 16.70. Differences of about one cycle are noise, and this table is a first comparison rather than a final ranking. Three-seed means and standard deviations are the next step (see [Project status](#8-project-status)).
### Experiments and optimization

Implemented in `notebooks/05_experiment_optimization.ipynb`. This stage compares recurrent architectures, tunes the training configuration, performs ablation studies, demonstrates a manual training step with `tf.GradientTape`, and evaluates the final configuration across three random seeds.

**Architecture comparison (validation selection set):** LSTM achieved an RMSE of 26.529, while GRU achieved 26.500. The results were very close; GRU was selected as the more parameter-efficient option (26,081 parameters compared with 34,209 for LSTM).

**Hyperparameter experiments:** the notebook tested learning rates (0.0003, 0.001, 0.003), batch sizes (128, 256, 512), four optimizers (SGD, SGD with momentum, RMSprop, Adam), optimizer-specific learning rates, and recurrent layer widths (32/16, 64/32, 128/64). RMSprop achieved the best optimizer-comparison validation selection RMSE (25.696). The selected combined configuration used a GRU with 2 recurrent layers (64/32 units), Dense(16), dropout 0.2, RMSprop, learning rate 0.001, gradient clipping (`clipnorm=1`), batch size 128, and a 30-cycle input window.

**Ablation studies:** removing dropout increased validation selection RMSE from 25.466 to 27.470; using one recurrent layer increased it to 26.538; and removing the cycle feature increased it to 25.926. Removing gradient clipping made almost no difference to this metric (25.466). Disabling Early Stopping increased validation selection RMSE to 31.766, although its results on the separate small validation view differed, so the observations should be interpreted across both validation views.

**Final three-seed results:** the final configuration was evaluated with seeds 42, 123 and 2026. The following results are reported as mean ± standard deviation:

|Metric|Validation mean|Validation std|Test mean|Test std|
|-|-:|-:|-:|-:|
|RMSE|17.026|3.307|25.377|2.496|
|MAE|12.465|2.770|19.151|1.771|
|R2|0.889|0.043|0.625|0.072|
|NASA score|167.2|105.421|3598.326|1787.003|

The deployment seed was selected using validation results only (seed 2026). The test results above belong to the final evaluation stage and were not used to tune or select the configuration. These Member 5 results are reported separately from the Section 5 comparison table; the preprocessing and target setup should be aligned across the project before combining the numbers into one direct model ranking.

The notebook also saves the experiment log at `experiments/experiment_log.csv`, optimizer learning-rate results at `experiments/member5/optimizer_lr_results.csv`, the final model at `models/member5/final_model.keras`, and its configuration at `models/member5/best_configuration.json`.

## 6\. How to run

**Requirements:** Python 3.12 (the version the pinned packages were tested with) and either Google Colab or Jupyter. The three Neural Network notebooks also need TensorFlow 2.x; it is preinstalled on Colab, and locally `pip install tensorflow` is enough.

```bash
git clone https://github.com/yomna-0/nasa-predictive-maintenance-rul.git
cd nasa-predictive-maintenance-rul
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install jupyterlab
```

1. **Get the data.** Run `python data/download_data.py`. It downloads the FD001 files and writes `PM\_train.csv`, `PM\_test.csv` and `PM\_truth.csv` into `data/`.
2. **Prepare the data.** Run all cells of `notebooks/02\_data\_preprocessing.ipynb`. It creates `prepared\_data.npz` next to the notebook.
3. **Run the baselines.** Run all cells of `notebooks/BaselineModels.ipynb`. It reads `prepared\_data.npz` from the same folder and writes the result tables next to the notebook.
4. **Run the Neural Network notebooks.** Run all cells of `notebooks/03\_model\_a\_simplernn.ipynb` and `notebooks/04\_models\_b\_c\_lstm\_gru.ipynb`. Both read `rul\_cap`, `train` and `models` from `configs/default.json`, and notebook 04 also defines the shared functions itself when the milestone-3 modules are not in `src/` yet. They download the data if it is missing, save their histories, their learning curves and their parameter-count tables under `experiments/runs/`, and add their rows to `experiments/experiment\_log.csv`.
5. **Run Member 5 experiments.** Run all cells of `notebooks/05-experiments.ipynb` from top to bottom. It performs the architecture comparison, hyperparameter tuning, ablation studies, three-seed final runs and final test evaluation. It requires `PM_train.csv`, `PM_test.csv` and `PM_truth.csv`; the notebook includes the setup cells it needs from Members 1, 2 and 4.

**On Google Colab:** open the notebook from GitHub (File > Open notebook > GitHub), run it, and upload the files when asked. Notebook 02 asks for the three CSV files, and `BaselineModels.ipynb` asks for `prepared\_data.npz`. Notebooks 03 and 04 clone the repository and download the data themselves.

All random seeds are fixed (`42`).

## 7\. Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/                              shared project code (imported by the notebooks)
│   ├── data.py                       loading, RUL, split, scaling, sequences
│   ├── models.py                     baseline model builders
│   └── evaluate.py                   RMSE, MAE, R2, NASA score
├── configs/
│   └── default.json                  seeds, window size, split, model settings
├── notebooks/
│   ├── 01\_eda.ipynb                  exploratory analysis and the cap decision
│   ├── 02\_data\_preprocessing.ipynb   data preparation
│   ├── BaselineModels.ipynb          trivial, Ridge and Random Forest baselines
│   ├── 03\_model\_a\_simplernn.ipynb    Model A: SimpleRNN, end to end
│   ├── 04_models_b_c_lstm_gru.ipynb  Models B and C: LSTM and GRU, end to end
│   └── 05_experiment_optimization.ipynb  Experiments and Optimization
├── experiments/
│   ├── baseline\_results.csv          baseline results (validation and test)
│   └── experiment\_log.csv            every run: hyperparameters, parameters, epochs, metrics
├── models/                           fitted artifacts (e.g. scaler.joblib, not in git)
├── report/
│   └── section\_baselines.md          report section: baselines
├── data/
│   └── download\_data.py              downloads FD001 and writes the PM\_*.csv files
```

**Member 5 files:** `notebooks/05-experiments.ipynb` contains the experiments and optimization workflow. Its additional outputs are `experiments/member5/optimizer_lr_results.csv`, `models/member5/final_model.keras`, and `models/member5/best_configuration.json`. The shared experiment log remains `experiments/experiment_log.csv`.

## 8\. Project status

|Milestone|Status|
|-|-|
|1. Topic settled (problem, dataset, metric, roles)|Done|
|2. Baselines ready (EDA, leak-free preprocessing, two baselines)|Done|
|3. Neural Networks (3 architectures, hand parameter counts, first curves)|Done for the three architectures, single seed|
|4. Tuning, ablations, 3-seed final result, error analysis|Planned|
|Final: inference pipeline (`predict.py`), demo, report, slides|Planned|

Training runs from the notebooks, or from the terminal with `python -m src.train --model all` once `src/train.py` is merged; the demo command will be added with the inference pipeline.
**Member 5 progress:** Architecture comparison, hyperparameter tuning, optimizer-specific learning-rate experiments, ablation studies, the `tf.GradientTape` demonstration, three-seed final runs, learning curves and final test evaluation have been completed in `notebooks/05-experiments.ipynb`. The inference pipeline, demo and final project integration remain separate project tasks.

**Still to do**

* Hyperparameter sweeps (units, learning rate, window size, batch size) and ablations (with and without the cap, with and without the constant-feature removal, the `tf.GradientTape` loop versus `model.fit`).
* Three-seed runs for every model, so that the table in section 5 carries a mean and a standard deviation instead of a single run.
* Merge the milestone-3 shared modules (`src/train.py`, the sequence builders in `src/models.py`, the capped `src/data.py`, the new `src/evaluate.py` and the new `configs/default.json`) and add `tensorflow` to `requirements.txt`, so that notebooks 03 and 04 run from a fresh clone.
* `predict.py`: load a saved model and score a raw window of sensor readings.
* Demo, report and slides.

## 9\. Team

|Member|Name|GitHub|Work package|
|-|-|-|-|
|1|*Rahma Ahmed*|*@ra3944944-crypto*|Data preprocessing|
|2|*Yomna Ayman*|*@yomna-0*|Baseline models|
|3|*Salma Waleed*|*@SalmaWaleed-28*|Neural Network model 1|
|4|*Malak Mahmoud*|*@malakmahmoud0006-cell*|Neural Network models 2 and 3|
|5|*Heba Mohammed*|*@heba-mansour6*|Experiments and optimization|
|6|*Noor Refaat*|*@NoorRefaat2006*|Evaluation and deployment|

## 10\. References

1. A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
2. A. Saxena, K. Goebel, D. Simon and N. Eklund (2008). "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO.
