import streamlit as st
import pickle
import re

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬")

st.title("🎬 Movie Review Sentiment Analysis")

st.write("Enter your movie review below:")

user_input = st.text_area("✍️ Type your review here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
    
        clean = preprocess(user_input)

   
        vector = vectorizer.transform([clean])

        prediction = model.predict(vector)

        if prediction[0] == "positive":
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")

      
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vector)

            st.subheader("Confidence Score")
            st.write(f"Positive: {proba[0][1]*100:.2f}%")
            st.write(f"Negative: {proba[0][0]*100:.2f}%")