import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(page_title="AI NIDS Dashboard", layout="wide")

st.title("AI-Powered Network Intrusion Detection System")
st.markdown("""
### Project Overview
This system uses **Machine Learning (Random Forest Algorithm)**  
to analyze network traffic and detect **intrusions or cyber attacks**.

**Traffic Classification:**
- Benign (Normal Traffic)
- Malicious (Attack Traffic)
""")

# -------------------------------------------------
# DATA LOADING (SIMULATED DATASET)
# -------------------------------------------------
@st.cache_data
def load_data():
    np.random.seed(42)
    samples = 5000

    data = {
        "Destination_Port": np.random.randint(1, 65535, samples),
        "Flow_Duration": np.random.randint(100, 100000, samples),
        "Total_Fwd_Packets": np.random.randint(1, 100, samples),
        "Packet_Length_Mean": np.random.uniform(10, 1500, samples),
        "Active_Mean": np.random.uniform(0, 1000, samples),
        "Label": np.random.choice([0, 1], samples, p=[0.7, 0.3])
    }

    df = pd.DataFrame(data)

    
    df.loc[df["Label"] == 1, "Total_Fwd_Packets"] += np.random.randint(
        50, 200, size=len(df[df["Label"] == 1])
    )
    df.loc[df["Label"] == 1, "Flow_Duration"] = np.random.randint(
        1, 1000, size=len(df[df["Label"] == 1])
    )

    return df


df = load_data()

# -------------------------------------------------
# CONTROL PANEL
# ------------------------------------------------
st.divider()
st.subheader("Control Panel")

train_size = st.slider(
    "Training Data Size (%)",
    50, 90, 80
)

trees = st.slider(
    "Number of Trees (Random Forest)",
    10, 200, 100
)

# -------------------------------------------------
# DATA PREPROCESSING
# -------------------------------------------------
X = df.drop("Label", axis=1)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=(100 - train_size) / 100,
    random_state=42
)

# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
st.divider()
st.subheader("1. Model Training")

if st.button("Train Model"):
    with st.spinner("Training model..."):
        rf_model = RandomForestClassifier(n_estimators=trees)
        rf_model.fit(X_train, y_train)
        st.session_state["model"] = rf_model
    st.success("Model training completed successfully.")

# -------------------------------------------------
# MODEL EVALUATION
# -------------------------------------------------
st.divider()
st.subheader("2. Performance Evaluation")

if "model" in st.session_state:
    model = st.session_state["model"]
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")

    st.write("Confusion Matrix")
    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
    st.pyplot(fig)
else:
    st.info("Please train the model to view performance metrics.")

# -------------------------------------------------
# LIVE TRAFFIC TESTING
# -------------------------------------------------
st.divider()
st.subheader("3. Live Traffic Simulator")

col1, col2, col3, col4 = st.columns(4)

flow = col1.number_input("Flow Duration", 0, 100000, 500)
packets = col2.number_input("Total Forward Packets", 0, 500, 100)
length = col3.number_input("Packet Length Mean", 0, 1500, 500)
active = col4.number_input("Active Mean", 0, 1000, 50)

if st.button("Analyze Traffic"):
    if "model" in st.session_state:
        test_data = np.array([[80, flow, packets, length, active]])
        result = model.predict(test_data)

        if result[0] == 1:
            st.error("Malicious Traffic Detected (Intrusion Found)")
        else:
            st.success("Benign Traffic (No Intrusion)")
    else:
        st.warning("Please train the model first.")