import streamlit as st
import pickle

# load model
model = pickle.load(open("model/mood_model.pkl", "rb"))

st.title("Social Mood Matcher")
st.write("Analyze mood from social media text")

user_input = st.text_area("Enter Social Media Text")

if st.button("Predict Mood"):
    if user_input != "":
        prediction = model.predict([user_input])
        st.success("Predicted Mood: " + prediction[0])
    else:
        st.warning("Please enter text")