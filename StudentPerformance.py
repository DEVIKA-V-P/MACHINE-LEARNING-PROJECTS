import streamlit as st
import pickle
import numpy as np
from PIL import Image
import pandas as pd

# create a function
model=pickle.load(open("lrmodel.save","rb"))
sc=pickle.load(open("lrscaler.save","rb"))

def new(data):
    f=['HoursStudied', 'PreviousScores', 'SleepHours',
       'SampleQuestionPapersPracticed', 'ExtracurricularActivities_Yes'
       ]
    input_data=pd.DataFrame([data],columns=f)
    scaled=sc.transform(input_data)

    return model.predict(scaled)[0]
st.set_page_config(
    page_title="STUDENT DETAILS",
    page_icon="📝",
    layout="centered"


)
image=Image.open("F1/ac.jpg")
st.image(image,use_container_width=True)
st.title("STUDENT PERFORMANCE")
st.write("ENTER THE STUDENT DETAILS BELOW")
Hours=st.text_input('HoursStudied','Type Here')
Score=st.text_input('PreviousScores','Type Here')
previous=st.text_input('SleepHours','Type Here')
sample=st.text_input('SampleQuestionPapersPracticed','Type Here')
extra=st.selectbox('ExtracurricularActivities_Yes',['Yes','No'])



if st.button("Predict"):

    extra_en=1 if extra == "Yes" else 0

    input_data = [Hours,Score,previous,sample,extra_en]
    prediction = new(input_data)
    st.success(f"Predicted Student Score: {prediction:.2f}")



