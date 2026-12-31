from pathlib import Path

import joblib
import streamlit as st

PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_FOLDER / "models" / "spam_model.joblib"

st.title("SMS Spam Detector")
st.write("Enter a text message to check whether it looks like spam.")

model = joblib.load(MODEL_FILE)

message = st.text_area("Message")

if st.button("Check message"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        confidence = max(probabilities) * 100

        if prediction == "spam":
            st.error(f"Likely spam · confidence {confidence:.1f}%")
        else:
            st.success(f"Likely not spam · confidence {confidence:.1f}%")

        st.caption("This is a model prediction and can be wrong.")