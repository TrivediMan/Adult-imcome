<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:CC0000,100:2C2C2C&height=220&section=header&text=Adult%20Income%20Prediction&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Artificial%20Neural%20Network%20%E2%80%A2%20TensorFlow%20%2F%20Keras&descAlignY=58&descSize=18" width="100%"/>

<a href="https://github.com/TrivediMan/Adult-imcome">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=CC0000&center=true&vCenter=true&width=650&lines=Will+this+person+earn+more+than+%2450K%3F;48%2C842+census+records+%E2%86%92+1+prediction;Activations+%E2%80%A2+Initialisers+%E2%80%A2+Losses+%E2%80%A2+Optimizers;ROC-AUC+0.89+with+Weighted+BCE" alt="Typing animation"/>
</a>

<br/>

<a href="https://adult-imcome-9pln3okqq6zb4nkdqfdmgd.streamlit.app/">
  <img src="https://img.shields.io/badge/App%20Link-Open%20Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="App link"/>
</a>

<br/><br/>

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>

<br/>

<img src="https://img.shields.io/badge/ROC--AUC-0.8648-success?style=flat-square"/>
<img src="https://img.shields.io/badge/Recall%20(%3E50K)-0.6922-blue?style=flat-square"/>
<img src="https://img.shields.io/badge/Dataset-UCI%20Adult-lightgrey?style=flat-square"/>
<img src="https://img.shields.io/github/last-commit/TrivediMan/Adult-imcome?style=flat-square"/>
<img src="https://img.shields.io/github/stars/TrivediMan/Adult-imcome?style=flat-square"/>

<br/><br/>

**[App Link](#-app-link) • [Overview](#-overview) • [Dataset](#-dataset) • [Pipeline](#-pipeline) • [Experiments](#-experiments) • [Results](#-final-model-results) • [Getting Started](#-getting-started)**

</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%"/>

## 🌐 App Link

**Live app:** https://adult-imcome-9pln3okqq6zb4nkdqfdmgd.streamlit.app/

## 🧠 Overview

Predict whether a person earns **more than $50K per year** from census attributes, using a feed-forward neural network built with TensorFlow/Keras. The notebook is also a hands-on study of how each design choice in a neural network (activation, weight initialisation, loss function, batch normalisation, optimizer, learning rate) affects performance on a real, imbalanced dataset.

## 📁 Repository Structure

```
Adult-imcome/
├── Data/
│   └── adult.csv              # UCI Adult (Census Income) dataset, 48,842 rows × 15 columns
├── Model/
│   └── Best_model.pkl         # Final trained Keras model (saved with joblib)
├── Notebook/
│   └── Adult Income .ipynb    # Full pipeline: EDA → preprocessing → experiments → final model
├── app.py                     # Streamlit web app
└── requirements.txt
```

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📄 adult.csv<br/>48,842 rows] --> B[🧹 Clean<br/>drop ? rows]
    B --> C[✂️ Drop fnlwgt<br/>& education]
    C --> D[🔤 One-hot<br/>54 features]
    D --> E[⚖️ Scale numeric<br/>train-only fit]
    E --> F[🧪 Experiments]
    F --> G[🏆 Final ANN]
    G --> H[💾 Best_model.pkl]
```

## 📊 Dataset

The [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) contains demographic and employment information from the 1994 US Census. Each row is one person, and the target column `income` is either `<=50K` or `>50K`.

Features include age, workclass, education, marital status, occupation, relationship, race, gender, capital gain/loss, hours per week, and native country.

## 🧹 Preprocessing

1. Renamed columns (`-` → `.`, `educational-num` → `education.num`, `gender` → `sex`) and stripped whitespace from text columns.
2. Replaced `?` with missing values and dropped those rows, leaving **45,222 rows**.
3. Dropped `fnlwgt` (sampling weight, not predictive) and `education` (duplicate of `education.num`).
4. Grouped countries with fewer than 100 records into `Other`.
5. Encoded the target as `1` for `>50K` and `0` for `<=50K` (class split roughly **75% / 25%**).
6. One-hot encoded categorical features (`drop_first=True`) → **54 features**.
7. Stratified 80/20 train-test split.
8. Scaled only the true numeric columns with `StandardScaler`, fitted on the training set only.

## 🏗️ Model

The base network is built with a reusable `build_ann()` function:

```
Input (54) → Dense(128) → Dense(64) → Dense(1, sigmoid)
```

The final model combines the best findings from the experiments:

| Setting | Choice |
|---|---|
| Hidden layers | 128 → 64 |
| Layer order | Dense → BatchNorm → ReLU |
| Initialiser | He Normal |
| Loss | Weighted Binary Cross-Entropy (class weights ≈ 0.665 : 2.017) |
| Optimizer | Adam |
| Epochs | 80 |

## 🧪 Experiments

The notebook compares each design choice against the baseline, measuring test accuracy, precision, recall, F1 for the `>50K` class, and ROC-AUC. Because the data is imbalanced, **class-1 F1** is the main metric (a model that always predicts `<=50K` already gets ~75% accuracy).

<details>
<summary><b>Activation functions</b></summary>

ReLU, Tanh, Sigmoid and ELU, plus an analysis of dead ReLU neurons and vanishing gradients with sigmoid hidden layers.

| Activation | Val Accuracy | Val F1 (class 1) |
|---|---|---|
| ReLU | 0.8433 | 0.6480 |
| Tanh | 0.8477 | 0.6613 |
| Sigmoid | 0.8549 | 0.6761 |
| ELU | 0.8535 | 0.6744 |

</details>

<details>
<summary><b>Weight initialisation</b></summary>

Glorot Uniform/Normal and He Uniform/Normal all reach about 84% validation accuracy. Zeros initialisation fails completely (~75%, the majority-class rate), because every neuron stays identical and the model outputs the same probability for everyone.

</details>

<details>
<summary><b>Loss functions</b></summary>

| Loss | Test Acc | Precision (1) | Recall (1) | F1 (1) | ROC-AUC |
|---|---|---|---|---|---|
| BCE (baseline) | 0.8300 | 0.6771 | 0.6004 | 0.6364 | 0.8846 |
| MSE | — | — | — | 0.6500 | — |
| Weighted BCE | 0.8055 | 0.5773 | 0.8042 | 0.6721 | 0.8905 |
| Focal Loss | 0.8223 | 0.7905 | 0.3854 | 0.5181 | 0.8832 |

</details>

<details>
<summary><b>Batch normalisation</b></summary>

compared with the baseline, plus BN placed before vs. after the activation (the difference was within run-to-run noise) and a look at the learned γ/β parameters.

</details>

<details>
<summary><b>Optimizers</b></summary>

SGD, SGD + Momentum, RMSprop and Adam, along with a learning-rate sweep for SGD and Adam.

</details>

**Impact on class-1 F1 relative to the baseline:**

| Change | ΔF1 |
|---|---|
| Activation | +0.0410 |
| Loss (Weighted BCE) | +0.0357 |
| Optimizer | +0.0327 |
| Initialisation | +0.0072 |
| BatchNorm | −0.0100 |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%"/>

## 🏆 Final Model Results

| Metric | Score |
|---|---|
| Test Accuracy | 0.7962 |
| Precision (>50K) | 0.5738 |
| Recall (>50K) | 0.6922 |
| F1 (>50K) | 0.6275 |
| ROC-AUC | 0.8648 |

The final model trades some accuracy for higher recall on the minority `>50K` class, which is the goal of using class weights. Note that results vary slightly between runs.

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%"/>

## 🚀 Getting Started

```bash
git clone https://github.com/TrivediMan/Adult-imcome.git
cd Adult-imcome
pip install -r requirements.txt
```

To run the web app locally:

```bash
streamlit run app.py
```

The notebook saves figures to a `plots/` folder, so create it before running:

```bash
cd Notebook
mkdir plots
jupyter notebook "Adult Income .ipynb"
```

The notebook reads data from `../Data/adult.csv` and writes the model to `../Model/`, so launch it from inside the `Notebook/` folder.

## 💾 Using the Saved Model

The model is a Keras model saved with `joblib`, so TensorFlow must be installed to load it. Input must go through the **same preprocessing** as in the notebook (cleaning, one-hot encoding to the same 54 columns, and scaling with the training-set scaler).

```python
import joblib

model = joblib.load("Model/Best_model.pkl")
probs = model.predict(X_processed)        # probability of earning >50K
preds = (probs > 0.5).astype(int)
```

If `joblib.load` fails on your Python version, see `load_model()` in `app.py`, which reads the model from the same file another way.

The fitted `StandardScaler` and column list aren't saved in the repo, so `app.py` rebuilds them from `adult.csv` at startup.

## 🛠️ Tech Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,sklearn,anaconda,vscode,github" />
</p>

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Seaborn · Streamlit

## 👤 Author

**TrivediMan** — [GitHub](https://github.com/TrivediMan)


<div align="center">

⭐ **If you found this project helpful, give it a star!** ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2C2C2C,100:CC0000&height=120&section=footer" width="100%"/>

</div>
