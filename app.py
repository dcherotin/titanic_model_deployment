import streamlit as st
import pandas as pd
import joblib

#load the files
model=joblib.load('titanic_model.pkl')
scaler=joblib.load('scaler.pkl')
encoder=joblib.load('titanic_encoder.pkl')
feature_columns=joblib.load('feature_names.pkl')

#streamlit application title
st.title("Titanic Survival Prediction")
st.write("This application predicts the survival of a passenger on the Titanic based on the input features.")
st.write("Please enter the passenger details below;")

#user inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male","female"])
age = st.slider("Age", 0, 100, 30)
sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

#encoding sex using label encoder
sex_encoded=encoder.transform([sex])[0]

#encoding embarked using label encoder
embarked_Q = 1 if embarked == "Q" else 0
embarked_S = 1 if embarked == "S" else 0

#creating a dataframe for the input features
input_data = pd.DataFrame([[pclass, sex_encoded, age, sibsp, parch, fare, embarked_Q, embarked_S]], columns=feature_columns)

#scaling the input features
input_data_scaled = scaler.transform(input_data)

#making predictions
prediction = model.predict(input_data_scaled)[0]

#prediction button
if st.button("Predict"):
    if prediction == 1:
        st.success("The passenger is predicted to survive.")
    else:
        st.error("The passenger is predicted not to survive.")
