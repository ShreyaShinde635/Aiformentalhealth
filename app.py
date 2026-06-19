import streamlit as st
import json, os, datetime
import pandas as pd
import plotly.express as px
import cv2
from PIL import Image
import numpy as np
import speech_recognition as sr

# ---------- PAGE ----------
st.set_page_config(page_title="Mental Health AI", layout="wide")

# ---------- STYLE ----------
st.markdown("""
<style>
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

body {background-color:#f4f6fb;}

.header {
    display:flex;
    justify-content:space-between;
    background:#4f46e5;
    color:white;
    padding:15px;
    border-radius:10px;
}

.box {
    padding:10px;
    border-radius:10px;
    background:#ffffff;
    margin:5px 0;
    box-shadow:0 2px 5px rgba(0,0,0,0.1);
}

.sidebar-button {
    background:#e5e7eb;
    padding:10px;
    border-radius:8px;
    margin:5px 0;
    text-align:center;
    cursor:pointer;
}

.sidebar-button:hover {
    background:#c7d2fe;
}
</style>
""", unsafe_allow_html=True)

# ---------- USERS ----------
USER_FILE = "users.json"
if not os.path.exists(USER_FILE):
    json.dump({}, open(USER_FILE, "w"))

def load_users():
    return json.load(open(USER_FILE))

def save_users(users):
    json.dump(users, open(USER_FILE, "w"))

if "user" not in st.session_state:
    st.session_state.user = None

# ---------- LOGIN ----------
if st.session_state.user is None:
    st.title("🧠 Mental Health AI")

    users = load_users()
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if u in users and users[u] == p:
            st.session_state.user = u
            st.rerun()
        else:
            st.error("Invalid login")

    if st.button("Signup"):
        users[u] = p
        save_users(users)
        st.success("Account created")

# ---------- MAIN ----------
else:
    user = st.session_state.user
    file_name = f"{user}_data.csv"

    # HEADER
    st.markdown(f"""
    <div class="header">
        <h3>🧠 Mental Health Dashboard</h3>
        <h5>👤 {user}</h5>
    </div>
    """, unsafe_allow_html=True)

    # ---------- NAVIGATION (BOX STYLE) ----------
    menu = st.sidebar.selectbox(
        "Select",
        ["🏠 Dashboard","💬 Chat","🎤 Voice","📷 Face","📊 Analytics"]
    )

    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.rerun()

    # ---------- AI LOGIC ----------
    def analyze(text):
        text = text.lower()
        if "sad" in text or "alone" in text or "tired" in text:
            return "Sad"
        elif "happy" in text or "good" in text:
            return "Happy"
        elif "angry" in text:
            return "Angry"
        else:
            return "Neutral"

    def chatbot(emotion):
        if emotion == "Sad":
            return "💙 I understand your problem. Try talking to someone you trust, go for a walk, and take rest."
        elif emotion == "Happy":
            return "😊 That's great! Keep doing what makes you happy."
        elif emotion == "Angry":
            return "😌 Try deep breathing, drink water, and take a short break."
        else:
            return "🙂 You seem neutral. Try doing something you enjoy like music or talking to a friend."

    # ---------- SAVE ----------
    def save_data(text, emotion):
        df = pd.DataFrame([{
            "Date": datetime.datetime.now(),
            "Text": text,
            "Emotion": emotion
        }])

        if os.path.exists(file_name):
            df.to_csv(file_name, mode='a', header=False, index=False)
        else:
            df.to_csv(file_name, index=False)

    # ---------- DASHBOARD ----------
    if menu == "🏠 Dashboard":
        st.title("Overview")

        if os.path.exists(file_name):
            df = pd.read_csv(file_name)

            col1, col2 = st.columns(2)

            with col1:
                fig = px.pie(df, names="Emotion", title="Emotion Distribution")
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig2 = px.bar(df["Emotion"].value_counts(), title="Mood Count")
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No data yet")

    # ---------- CHAT ----------
    elif menu == "💬 Chat":
        st.title("Chat")

        text = st.text_area("Talk here")

        if st.button("Send"):
            if text:
                emotion = analyze(text)
                reply = chatbot(emotion)

                st.markdown(f"<div class='box'><b>You:</b> {text}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='box'><b>AI:</b> {reply}</div>", unsafe_allow_html=True)

                save_data(text, emotion)

    # ---------- VOICE ----------
    elif menu == "🎤 Voice":
        st.title("Voice Analysis")

        if st.button("Start Speaking"):
            r = sr.Recognizer()
            with sr.Microphone() as source:
                st.info("Listening...")
                audio = r.listen(source)

            try:
                text = r.recognize_google(audio)
                st.success(f"You said: {text}")

                emotion = analyze(text)
                reply = chatbot(emotion)

                st.write(f"Emotion: {emotion}")
                st.write(f"AI: {reply}")

                save_data(text, emotion)

            except:
                st.error("Could not understand")

    # ---------- FACE ----------
    elif menu == "📷 Face":
     st.title("Emotion Detection (AI)")

    img = st.camera_input("Take a photo")

    if img is not None:
        image = Image.open(img)
        img_array = np.array(image)

        st.image(img_array)

        try:
            from deepface import DeepFace

            result = DeepFace.analyze(
                img_path = img_array,
                actions = ['emotion'],
                enforce_detection = False
            )

            # handle both dict & list cases
            if isinstance(result, list):
                result = result[0]

            emotion = result["dominant_emotion"]

            st.success(f"Detected Emotion: {emotion}")

            save_data("Face", emotion)

        except Exception as e:
            st.error(f"Error: {e}")
    # ---------- ANALYTICS ----------
    elif menu == "📊 Analytics":
        st.title("Reports")

        if os.path.exists(file_name):
            df = pd.read_csv(file_name)
            df["Date"] = pd.to_datetime(df["Date"])

            st.subheader("Daily")
            st.dataframe(df.groupby(df["Date"].dt.date)["Emotion"].value_counts().unstack().fillna(0))

            st.subheader("Weekly")
            st.dataframe(df.groupby(df["Date"].dt.to_period("W"))["Emotion"].value_counts().unstack().fillna(0))

            st.subheader("Monthly")
            st.dataframe(df.groupby(df["Date"].dt.to_period("M"))["Emotion"].value_counts().unstack().fillna(0))

            fig = px.line(df, x="Date", y="Emotion", title="Mood Trend")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet")

# ---------- FOOTER ----------
st.markdown("---")