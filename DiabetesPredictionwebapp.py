import numpy as np
import pickle
import streamlit as st
import os
model_path=os.path.join(os.path.dirname(__file__),"trained_model.sav")

loaded_model=pickle.load(open(model_path,'rb'))
def diabetes_prediction(input_data):
    
    input_data_as_numpy_array=np.asarray(input_data)
    input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)


    prediction=loaded_model.predict(input_data_reshaped)
    if(prediction[0]==0):
      return 'the person is nondiabetic'
    else:
      return 'the person is diabetic'
def main():
    st.title('diabetic prediction web app') # Pregnancies	Glucose	BloodPressure	SkinThickness	Insulin	BMI	DiabetesPedigreeFunction	Age	
    Pregnancies=st.text_input('no of pregnancies')
    Glucose=st.text_input('Glucose level')

    BloodPressure=st.text_input('blood pressureb value')

    SkinThickness=st.text_input('skin thickness value')
    Insulin=st.text_input('Insulin level')
    BMI=st.text_input('BMI value')
    DiabetesPedigreeFunction=st.text_input('DiabetesPedigreeFunction value')
    Age=st.text_input('age of persom')
    diagnosis=''
    if st.button('diabetes test result'):
        diagnosis=diabetes_prediction([Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age])
    st.success(diagnosis)


if __name__ =='__main__':
    main()
    
    
    
    

