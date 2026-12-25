"""Streamlit app for the Adult Income ANN.  Run: streamlit run app.py"""
import os
import tempfile
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import keras
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
SCALE_COLS = ["age", "education.num", "capital.gain", "capital.loss", "hours.per.week"]

st.set_page_config(page_title="Adult Income Predictor", page_icon="💼", layout="centered")


def load_model():
    """Read the Keras model stored inside Best_model.pkl.

    The pickle holds a complete .keras archive (a zip). Reading those bytes directly
    avoids unpickling, which fails on some Python versions.
    """
    data = (BASE / "Model" / "Best_model.pkl").read_bytes()
    start, end = data.find(b"PK\x03\x04"), data.rfind(b"PK\x05\x06")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.keras"
        path.write_bytes(data[start:end + 22])  # 22 bytes = zip end record
        return keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner="Loading model and data...")
def load_everything():
    """Rebuild the notebook's preprocessing (the scaler was not saved) and load the model."""
    df = pd.read_csv(BASE / "Data" / "adult.csv")
    df.columns = df.columns.str.replace("-", ".")
    df = df.rename(columns={"educational.num": "education.num", "gender": "sex"})
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()
    df = df.replace("?", np.nan).dropna()

    # Readable education names, in order of their numeric level
    levels = df[["education.num", "education"]].drop_duplicates().sort_values("education.num")
    education = dict(zip(levels["education"], levels["education.num"]))

    df = df.drop(columns=["fnlwgt", "education"])
    counts = df["native.country"].value_counts()
    df["native.country"] = df["native.country"].replace(counts[counts < 100].index, "Other")
    df["income"] = (df["income"] == ">50K").astype(int)

    X = pd.get_dummies(df.drop(columns="income"), drop_first=True)
    X_train, X_test, _, y_test = train_test_split(
        X, df["income"], test_size=0.2, random_state=42, stratify=df["income"])

    scaler = StandardScaler().fit(X_train[SCALE_COLS])
    model = load_model()

    X_test = X_test.copy()
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    prob = model.predict(X_test.values.astype("float32"), batch_size=4096, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    }
    return df, list(X.columns), scaler, model, education, metrics


def predict(person, columns, scaler, model):
    """Encode one person into the training columns and return the score for >50K."""
    # No drop_first here: with one row it would drop every category.
    row = pd.get_dummies(pd.DataFrame([person])).reindex(columns=columns, fill_value=0)
    row[SCALE_COLS] = scaler.transform(row[SCALE_COLS])
    return float(model.predict(row.values.astype("float32"), verbose=0)[0, 0])


try:
    df, columns, scaler, model, education, metrics = load_everything()
except FileNotFoundError as e:
    st.error(f"File not found: {e.filename}. Keep app.py next to the Data and Model folders.")
    st.stop()


def choose(label, column, default):
    options = sorted(df[column].unique())
    return st.selectbox(label, options, index=options.index(default))


st.title("Adult Income Predictor")
st.write("Enter a person's details to estimate whether they earn more than $50K a year. "
         "The model learned from 1994 US Census data.")

with st.form("person"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", 17, 90, 35)
        edu = st.selectbox("Education", list(education), index=list(education).index("Bachelors"))
        workclass = choose("Work class", "workclass", "Private")
        occupation = choose("Occupation", "occupation", "Prof-specialty")
        hours = st.slider("Hours worked per week", 1, 99, 40)
        gain = st.number_input("Capital gain ($)", 0, 99999, 0, step=500)
    with right:
        marital = choose("Marital status", "marital.status", "Never-married")
        relationship = choose("Relationship", "relationship", "Not-in-family")
        race = choose("Race", "race", "White")
        sex = choose("Sex", "sex", "Female")
        country = choose("Native country", "native.country", "United-States")
        loss = st.number_input("Capital loss ($)", 0, 4356, 0, step=100)
    submitted = st.form_submit_button("Predict income", type="primary", use_container_width=True)

if submitted:
    person = {
        "age": age, "workclass": workclass, "education.num": education[edu],
        "marital.status": marital, "occupation": occupation, "relationship": relationship,
        "race": race, "sex": sex, "capital.gain": gain, "capital.loss": loss,
        "hours.per.week": hours, "native.country": country,
    }
    score = predict(person, columns, scaler, model)
    if score > 0.5:
        st.success("### Predicted income: more than $50K")
    else:
        st.info("### Predicted income: $50K or less")
    st.progress(score, text=f"Model score for more than $50K: {score:.1%}")
    st.caption("The score is not a true probability, because class weights used in training "
               "push it upward for the higher-income group.")

with st.expander("How accurate is the model?"):
    for box, (name, value) in zip(st.columns(len(metrics)), metrics.items()):
        box.metric(name, f"{value:.3f}")
    st.caption("Measured on the 20% test split. Precision, recall and F1 refer to the more than $50K group.")

st.caption("A learning project. It uses race, sex and country and can repeat bias in the data, "
           "so do not use it for hiring, lending or other real decisions.")