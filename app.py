import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Housing Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Model
model = joblib.load("house_price_model.pkl")


st.title("🏠 Housing Price Prediction (King County, USA)")
st.write("Enter the details below to predict the house price.")

# ==========================
# User Inputs
# ==========================

bedrooms = st.sidebar.number_input("Bedrooms", 1, 10, 3)

bathrooms = st.sidebar.number_input("Bathrooms", 1.0, 10.0, 2.0)

sqft_living = st.sidebar.number_input("Living Area (sqft)", 300, 15000, 2000)

sqft_lot = st.sidebar.number_input("Lot Area (sqft)", 500, 200000, 5000)

floors = st.sidebar.selectbox("Floors", [1, 2, 3])

waterfront = st.sidebar.selectbox("Waterfront", [0, 1])

view = st.sidebar.slider("View Rating", 0, 4, 0)

condition = st.sidebar.slider("Condition", 1, 5, 3)

grade = st.sidebar.slider("Grade", 1, 13, 7)

sqft_above = st.sidebar.number_input("Above Ground Area", 300, 10000, 1500)

sqft_basement = st.sidebar.number_input("Basement Area", 0, 5000, 500)

latitude = st.sidebar.number_input("Latitude", value=47.50)

longitude = st.sidebar.number_input("Longitude", value=-122.20)

sqft_living15 = st.sidebar.number_input("Neighbour Living Area", 300, 10000, 1800)

sqft_lot15 = st.sidebar.number_input("Neighbour Lot Area", 500, 200000, 5000)

house_age = st.sidebar.number_input("House Age", 0, 150, 20)

sale_year = st.sidebar.number_input("Sale Year", 2014, 2035, 2015)

sale_month = st.sidebar.selectbox(
    "Sale Month",
    [1,2,3,4,5,6,7,8,9,10,11,12]
)

is_renovated = st.sidebar.selectbox(
    "Renovated?",
    [0,1]
)

zipcode = st.sidebar.selectbox(
    "Zip Code",
    [
98002,98003,98004,98005,98006,98007,98008,
98010,98011,98014,98019,98022,98023,98024,
98027,98028,98029,98030,98031,98032,98033,
98034,98038,98039,98040,98042,98045,98052,
98053,98055,98056,98058,98059,98065,98070,
98072,98074,98075,98077,98092,98102,98103,
98105,98106,98107,98108,98109,98112,98115,
98116,98117,98118,98119,98122,98125,98126,
98133,98136,98144,98146,98148,98155,98166,
98168,98177,98178,98188,98198,98199
]
)
# ==========================
# Prepare Input Data
# ==========================

data = {
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "sqft_living": sqft_living,
    "sqft_lot": sqft_lot,
    "floors": floors,
    "waterfront": waterfront,
    "view": view,
    "condition": condition,
    "grade": grade,
    "sqft_above": sqft_above,
    "sqft_basement": sqft_basement,
    "lat": latitude,
    "long": longitude,
    "sqft_living15": sqft_living15,
    "sqft_lot15": sqft_lot15,
    "House_Age": house_age,
    "Sale_Year": sale_year,
    "Sale_Month": sale_month,
    "Is_Renovated": is_renovated
}

# Create all zipcode columns
zipcodes = [
98002,98003,98004,98005,98006,98007,98008,
98010,98011,98014,98019,98022,98023,98024,
98027,98028,98029,98030,98031,98032,98033,
98034,98038,98039,98040,98042,98045,98052,
98053,98055,98056,98058,98059,98065,98070,
98072,98074,98075,98077,98092,98102,98103,
98105,98106,98107,98108,98109,98112,98115,
98116,98117,98118,98119,98122,98125,98126,
98133,98136,98144,98146,98148,98155,98166,
98168,98177,98178,98188,98198,98199
]

for z in zipcodes:
    data[f"zipcode_{z}"] = 1 if zipcode == z else 0

input_df = pd.DataFrame([data])
# Make prediction
prediction = model.predict(input_df)[0]

# Show result
if st.button("Predict Price"):

    st.success("✅ Prediction Generated Successfully!")

    st.markdown("## 🏠 Estimated Property Price")
    st.markdown(
        f"""
        <div style="
            background-color:#1E1E1E;
            padding:25px;
            border-radius:12px;
            border:2px solid #00FF7F;
            text-align:center;
        ">
            <h1 style="color:#00FF7F;">${prediction:,.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📊 Model Information")

col1, col2, col3 = st.columns([2,1,1])

with col1:
    st.write("**Model**")
    st.success("Gradient Boosting Regressor")

with col2:
    st.write("**R² Score**")
    st.success("87.92%")

with col3:
    st.write("**Features**")
    st.success("59")