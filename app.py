import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import os

# ----------------- SETTINGS -----------------
MODEL_PATH = "cnn5_model.h5"
USER_DB_FILE = "users.txt"  # simple text file for demo, replace with database for production

# Load the trained CNN model
model = load_model(MODEL_PATH)

# ----------------- FUNCTIONS -----------------
def load_users():
    if not os.path.exists(USER_DB_FILE):
        return {}
    with open(USER_DB_FILE, "r") as f:
        lines = f.readlines()
    return dict(line.strip().split(",") for line in lines)

def save_users(users):
    with open(USER_DB_FILE, "w") as f:
        for user, pwd in users.items():
            f.write(f"{user},{pwd}\n")

def preprocess_image(image, target_size=(64, 64)):
    image = image.resize(target_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0) / 255.0
    return image

def predict(image):
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)
    return prediction[0][0]

def add_bg_image():
    st.markdown(
        """
        <style>
        .stApp {
            background: url("https://images.unsplash.com/photo-1576765607924-4d73a5ff1aaf");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

def doctor_recommendation(pred_label):
    if pred_label == "Cancerous":
        return "Dr. Anita Sharma – Oncologist (Specialist in Skin Cancer)"
    else:
        return "No specialist required. Maintain regular skin checkups."

# ----------------- PAGES -----------------
def home_page():
    st.title("🏠 Welcome to Skin Cancer Prediction")
    choice = st.radio("Choose an option:", ["Login", "Register"])
    if choice == "Login":
        login_page()
    elif choice == "Register":
        register_page()

def login_page():
    st.subheader("🔐 Login")
    username = st.text_input("Username", key="login_user")
    password = st.text_input("Password", type="password", key="login_pass")
    if st.button("Login"):
        users = load_users()
        if username in users and users[username] == password:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success(f"Welcome back, {username}!")
            st.session_state.page = "Prediction"  # redirect to prediction
        else:
            st.error("Invalid username or password.")

def register_page():
    st.subheader("📝 Register")
    username = st.text_input("Choose a Username", key="reg_user")
    password = st.text_input("Choose a Password", type="password", key="reg_pass")
    if st.button("Register"):
        users = load_users()
        if username in users:
            st.error("Username already exists.")
        else:
            users[username] = password
            save_users(users)
            st.success("Registration successful! Please log in.")
            st.session_state.page = "Login"  # redirect to login

def prediction_page():
    add_bg_image()
    st.markdown("<h1 style='text-align: center; color: #00416A;'>Skin Cancer Prediction Using Deep Learning</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='text-align: center;'>Logged in as: <b>{st.session_state.username}</b></p>", unsafe_allow_html=True)

    uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if st.button("Predict"):
            prediction_val = predict(image)
            result = "Cancerous" if prediction_val > 0.5 else "Benign"
            confidence = prediction_val * 100 if prediction_val > 0.5 else (1 - prediction_val) * 100
            color = "#E74C3C" if prediction_val > 0.5 else "#27AE60"
            icon = "🚨" if prediction_val > 0.5 else "✅"
            doctor = doctor_recommendation(result)

            st.markdown(f"<h2 style='text-align: center; color: {color};'>{icon} {result}</h2>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align: center; font-size: 18px;'>Confidence: <b>{confidence:.2f}%</b></p>", unsafe_allow_html=True)

            st.subheader("📄 Prediction Report")
            st.write(f"**Result:** {result}")
            st.write(f"**Confidence:** {confidence:.2f}%")
            st.write(f"**Doctor Recommendation:** {doctor}")

# ----------------- MAIN APP -----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page == "Home":
    home_page()
elif st.session_state.page == "Login":
    login_page()
elif st.session_state.page == "Register":
    register_page()
elif st.session_state.page == "Prediction":
    if st.session_state.logged_in:
        prediction_page()
    else:
        st.warning("Please log in to access predictions.")
        st.session_state.page = "Login"
