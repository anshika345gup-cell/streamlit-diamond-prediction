import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.background_color = "red"

if st.button("About"):
    st.balloons()
    st.markdown(":moon: :star: :rainbow:")
    st.markdown(":heart: :heart: :heart: :heart: :heart: :heart: :heart: :heart:")
    
st.title("web app using  streamlit")
st.image("streamlit.png", width=500)
st.title("case study of diamond data set")

data= sns.load_dataset("diamonds")
st.write("Data Set ",data)
st.write("Data Set ",data.shape)

menu =st.sidebar.radio("MENU",["Home","Prediction price"])
if menu =="Home":
    st.image("diamong.png", width=500)
    st.header("Tabular data of Diamonds")
    if st.checkbox("tabular data"):
        st.table(data.head(50))
    
        st.header("statistical data of Diamonds")
    if st.checkbox("statistical data"):
        st.table(data.describe())

    if st.header("correlation of Diamonds"):
       fig, ax = plt.subplots(figsize=(5,2.5))
       numeric_data = data.select_dtypes(include=[np.number])
       sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm')
       st.pyplot(fig)
       
       st.title("graphs")
       graph=st.selectbox("select the graph",["scatter plot","bar plot","line plot","histogram"])
       
    if graph=="scatter plot":
               st.subheader("scatter plot")
               fig, ax = plt.subplots(figsize=(10,5))
               sns.scatterplot(data=data, x="carat" , y="price", hue="cut")           
               st.pyplot(fig)

             
    if graph=="bar plot":
               st.subheader("bar plot")
               fig, ax = plt.subplots(figsize=(10,5))
               sns.barplot(data=data, x="carat" , y="price", hue="cut")           

               st.pyplot(fig)

    if graph=="line plot":
               st.subheader("line plot")
               fig, ax = plt.subplots(figsize=(10,5))
               sns.lineplot(data=data, x="carat" , y="price", hue="cut")           
               st.pyplot(fig)

    if graph=="histogram":
               st.subheader("histogram")
               fig, ax = plt.subplots(figsize=(10,5))
               sns.histplot(data["price"], bins=20)
               st.pyplot(fig)
        
    st.header("prediction price of a model")
        
    from sklearn.linear_model import LinearRegression
    lr=LinearRegression()
    x=np.array(data["carat"]).reshape(-1,1)
    y=np.array(data["price"].values).reshape(-1,1)
    lr.fit(x,y)
    value=st.number_input("enter the value" , 0.20 ,5.01,step=0.15)
    prediction=lr.predict([[value]])
    
    if st.button("price prediction($)"):
        st.write(f"the price of the diamond is :{prediction}")
        
    if st.button("exit"):
        st.balloons()
        st.markdown(":moon: :star: :rainbow:")
        st.markdown(":heart: :heart: :heart: :heart: :heart: :heart: :heart: :heart:")