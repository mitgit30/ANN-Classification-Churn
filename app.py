import tensorflow as tf
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler , LabelEncoder , OneHotEncoder
import numpy as np
import streamlit as st
import keras

# Load the model

model = tf.keras.models.load_model('model.h5')

## Load the encoder and scaler 
with open('label_encoder_geography.pkl',"rb") as file:
    label_encoder_geography = pickle.load(file)
    
with open('label_encoder_gender.pkl',"rb") as file:
    label_encoder_gender = pickle.load(file)
    
with open('stdscaler.pkl',"rb") as file:
    scaler = pickle.load(file)
    
# Streamlit app

st.title("Customer churn Prediction")

# UserInput

credit_score = st.number_input("Credit Score")
gender = st.selectbox("Gender",list(label_encoder_gender.classes_))
age = st.slider("Age",min_value=18,max_value=95)
geography = st.selectbox("Geography",label_encoder_geography.categories_[0])
tenure = st.slider("Tenure",0,10)
balance = st.number_input("Balance")
num_of_products = st.slider("Number of Products",1,4)
has_cr_card = st.selectbox("Has Credit Card",[0,1])
is_active_member = st.selectbox("Is Active Member",[0,1])
estiated_salary = st.number_input("Estimated Salary")



input_data =pd.DataFrame( {
    "CreditScore" : [credit_score],
    "Gender":[label_encoder_gender.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts" :[num_of_products],
    "HasCrCard" : [has_cr_card],
    "IsActiveMember" : [is_active_member],
    "EstimatedSalary" : [estiated_salary]
} )
# one hot encode 'Geography'

geo_encode = label_encoder_geography.transform([[geography]])
geo_encoded_df = pd.DataFrame(geo_encode,columns=label_encoder_geography.get_feature_names_out(['Geography']))

# combine above data to input data

input_data = pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

# Scale the input data
input_data_scaled = scaler.transform(input_data)

# predict churn
predict = model.predict(input_data_scaled)
st.write("Churn Probablity", predict)

if predict > 0.5:
    st.write("The Person is likely to churn")
else:
    st.write("The Person is not likely to churn")