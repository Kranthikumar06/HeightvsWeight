import streamlit as st
st.title("Linear Regression")
#dataset taking as input from user
import pandas as pd
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    #selecting features and target variable
    x=data.iloc[:,:-1]
    y=data.iloc[:,-1]
    #splitting the dataset into training and testing sets
    from sklearn.model_selection import train_test_split
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
    #training the linear regression model
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(x_train,y_train)
    #making predictions
    st.number_input("Enter height in feet", key="height")
    model.predict([[st.session_state.height]])
    if st.button("Predict weight"):
        st.write("Predicted weight:", model.predict([[st.session_state.height]])[0],"in kg")
        #evaluating the model
        from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
        y_pred = model.predict(x_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        st.write("Mean Squared Error:", mse)
        st.write("R-squared:", r2)
        st.write("Mean Absolute Error:", mae)

