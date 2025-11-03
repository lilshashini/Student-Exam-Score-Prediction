import streamlit as st
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')


model = joblib.load ('student_exam_score_predictor_model.pkl')  

st.title('Student Exam Score Prediction')

study_hours = st.slider('Hours Studied per day', 0.0, 12.0, 5.0)
attendance = st.slider('Attendance Rate (%)', 0.0, 100.0, 80.0)  
mental_health = st.slider('Mental Health Score (1-10)', 1, 10, 5)
sleep_hours = st.slider('Average Sleep Hours per night', 0.0, 12.0, 7.0)
part_time_job = st.selectbox('Part-time Job', ['No', 'Yes'])


ptj_encoded = 1 if part_time_job == 'Yes' else 0  

if st.button('Predict Exam Score'):
    input_data = np.array([[study_hours, attendance, mental_health, sleep_hours, ptj_encoded]])
    prediction = model.predict(input_data)[0]

    prediction =max(0, min(100, prediction))
    st.success(f'Predicted Exam Score: {prediction:.2f}')