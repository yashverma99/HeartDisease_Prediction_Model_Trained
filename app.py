import stremlit as st
import pandas as pd
import joblib

model = joblib.load("LogisticRegression_heart.pkl")
scalar = joblib.load("scalar.pkl")
expected_columns = joblib.load("columns.pkl")


st.title("heart strokes prediction by Yash")
st.markdown("Provide the details Below")
age = st.slider("Age",18,88,40)
sex = st.selectbox["Sex",(" M" , "F")]
chest_pain_type = st.selectbox("Chest Pain Type",("ATA","NAP","ASY","TA"))
resting_blood_pressure = st.slider("Resting Blood Pressure",94,200,120)
cholestoral = st.slider("Serum Cholestoral in mg/dl",126,564,200) 
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl",("True","False"))
resting_ecg = st.selectbox("Resting Electrocardiographic Results",("Normal","ST","LVH"))
max_heart_rate = st.slider("Maximum Heart Rate Achieved",71,202,150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina",("Yes","No"))
st_depression = st.slider("ST Depression Induced by Exercise Relative to Rest",0.0,6.2,1.0)
oldpeak = st.slider("Oldpeak",0.0,6.2,1.0)  
st_slope = st.selectbox("Slope of the Peak Exercise ST Segment",("Up","Flat","Down"))   


if st.button("Predict"):
    raw_data = {
        "age": age,
        "sex":  sex,
        "chest_pain_type": chest_pain_type,
        "resting_blood_pressure": resting_blood_pressure,
        "cholestoral": cholestoral,
        "fasting_blood_sugar": fasting_blood_sugar,
        "resting_ecg": resting_ecg,
        "max_heart_rate": max_heart_rate,
        "exercise_induced_angina": exercise_induced_angina,
        "st_depression": st_depression,
        "oldpeak": oldpeak,
        "st_slope": st_slope
    }
    input_df = pd.DataFrame([raw_data])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scalar.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("The patient is likely to have a heart stroke.")
    else:
        st.success("The patient is unlikely to have a heart stroke.")