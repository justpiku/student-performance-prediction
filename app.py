import streamlit as st
import numpy as np
import joblib
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = joblib.load('best_model.pkl')
st.title("Student Performance Predictor")


study_hours = st.slider("Study Hours per Day", 0.0, 12.0, 2.0)
attendance = st.slider("Attendance Percentage", 0.0, 100.0, 80.0)
mental_health = st.slider("Mental Health Score (1-10)", 1, 10, 5)
sleep_hours = st.slider("Sleep Hours per Day", 0.0, 12.0, 7.0)
part_time_job = st.selectbox("Part-time Job", ["No", "Yes"])
ptj_encoded = 1 if part_time_job == "Yes" else 0

if st.button("Predict Performance"):
    input_data = np.array([[study_hours, attendance, mental_health, sleep_hours, ptj_encoded]])
    prediction = model.predict(input_data)[0]
    
    prediction =  max(0, min(100, prediction))  # Ensure prediction is between 0 and 100
    st.success(f"Predicted Performance Score: {prediction:.2f}")
    # --- AI Suggestions using Gemini ---
    with st.spinner("🤖 Generating personalized AI suggestions..."):
        prompt = f"""
        You are an educational performance coach AI.
        A student has the following data:
        - Study Hours per Day: {study_hours}
        - Attendance Percentage: {attendance}
        - Mental Health Score: {mental_health}/10
        - Sleep Hours: {sleep_hours}
        - Part-time Job: {"Yes" if ptj_encoded == 1 else "No"}
        - Predicted Performance Score: {prediction:.2f}

        Based on this information, give a detailed but simple improvement plan.
        Include:
        1. Study routine suggestions
        2. Mental health/wellbeing advice
        3. Time management tips
        4. Sleep optimization
        5. Specific suggestions if the student has a part-time job
        Write in a friendly and motivational tone but do not add any extra lines just the points written up.
        """

        model_gemini = genai.GenerativeModel("models/gemma-3n-e2b-it")
        response = model_gemini.generate_content(prompt)
        ai_suggestion = response.text.strip()

        st.subheader("💡 AI Suggestions to Improve Performance")
        st.markdown(ai_suggestion)