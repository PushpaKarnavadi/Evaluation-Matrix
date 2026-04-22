import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from data import create_data
from metrics import confusion_matrix_values, accuracy, precision, recall, f1_score

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score as sk_f1, confusion_matrix

st.title("📊 Evaluation Metrics Visualizer")

# ================= PART 1 =================
df = create_data()
st.subheader("Dataset")
st.write(df)

actual = df["Actual"]
predicted = df["Predicted"]

# ================= PART 3 =================
TP, TN, FP, FN = confusion_matrix_values(actual, predicted)

st.subheader("Confusion Matrix Values")
st.write(f"TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")

# ================= PART 2 =================
acc = accuracy(TP, TN, FP, FN)
st.subheader("Accuracy")
st.write(acc)

# ================= PART 4 =================
prec = precision(TP, FP)
rec = recall(TP, FN)

st.subheader("Precision & Recall")
st.write("Precision:", prec)
st.write("Recall:", rec)

# ================= PART 5 =================
f1 = f1_score(prec, rec)
st.subheader("F1 Score")
st.write(f1)

# ================= PART 7 =================
st.subheader("Confusion Matrix Visualization")

cm = [[TN, FP], [FN, TP]]

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"])
st.pyplot(fig)

# ================= PART 8 =================
st.subheader("Library Comparison")

st.write("Accuracy (sklearn):", accuracy_score(actual, predicted))
st.write("Precision (sklearn):", precision_score(actual, predicted))
st.write("Recall (sklearn):", recall_score(actual, predicted))
st.write("F1 Score (sklearn):", sk_f1(actual, predicted))