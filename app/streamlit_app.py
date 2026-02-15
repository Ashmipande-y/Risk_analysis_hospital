import streamlit as st
import speech_recognition as sr
import tempfile
import pandas as pd
from prediction import predict
from utils import risk_label

# ===========================
# INITIALIZATION
# ===========================
recognizer = sr.Recognizer()
st.set_page_config(page_title="AI Patient Risk System", layout="wide")

# ===========================
# DARK MODE TOGGLE
# ===========================
dark_mode = st.toggle("🌙 Dark Lavender Mode", value=False)

# ===========================
# CSS / STYLING
# ===========================
st.markdown(f"""
<style>
:root {{
    --lav1: #E6E6FA;
    --lav2: #D8BFD8;
    --lav3: #CDB4DB;
    --accent: #9F7AEA;
    --darkbg: #1E1B2E;
}}

.stApp {{
    background: {"linear-gradient(135deg, #1E1B2E, #2A2438)" if dark_mode else "linear-gradient(135deg, #E6E6FA, #D8BFD8)"};
    color: {"white" if dark_mode else "black"} !important;
    font-family: 'Inter', sans-serif;
}}

.card {{
    background: {"#2A2438" if dark_mode else "rgba(255,255,255,0.85)"};
    padding: 25px;
    border-radius: 20px;
    margin-bottom: 25px;
}}

.progress-container {{
    background: #ddd;
    border-radius: 50px;
    overflow: hidden;
}}

.progress-bar {{
    height: 18px;
    background: linear-gradient(90deg, #9F7AEA, #F56565);
    width: 0%;
    animation: fillBar 1.5s ease forwards;
}}

.gauge {{
    width: 160px;
    height: 160px;
    border-radius: 50%;
    background: conic-gradient(#9F7AEA calc(var(--value) * 1%), #ddd 0%);
    display:flex;
    align-items:center;
    justify-content:center;
    font-weight:700;
    font-size:22px;
    margin:auto;
}}

.gauge span {{
    background: {"#1E1B2E" if dark_mode else "white"};
    width:120px;
    height:120px;
    border-radius:50%;
    display:flex;
    align-items:center;
    justify-content:center;
}}
</style>
""", unsafe_allow_html=True)

# ===========================
# SIDEBAR
# ===========================
with st.sidebar:
    st.title("🏥 AI Risk System")
    st.markdown("---")
    st.markdown("### 📌 Navigation")
    st.write("• Upload EHR")
    st.write("• Patient Info")
    st.write("• Prediction")
    st.markdown("---")
    st.info("Clinical Risk Engine v2.0")

# ===========================
# TOP METRICS
# ===========================
st.markdown('<div class="card">', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
col1.markdown("### 🟢 System Status\nActive")
col2.markdown("### 🤖 Model Version\nv2.1")
col3.markdown("### 📡 Predictions\nLive")
st.markdown('</div>', unsafe_allow_html=True)

# ===========================
# SPEECH → TEXT
# ===========================
def speech_to_text(audio):
    if audio is None:
        return None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio.read())
        path = tmp.name
    try:
        with sr.AudioFile(path) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except:
        return None

def voice_input(label, key, placeholder=""):
    """Voice + text input in card"""
    st.markdown(f"**🎤 {label}**")
    audio = st.audio_input("Speak", key=key)
    spoken = speech_to_text(audio) if audio else None
    typed = st.text_input(f"Or type {label}", key=f"text_{key}", value=placeholder)
    value = typed if typed else spoken
    if spoken and typed != spoken:
        st.success(f"Recognized voice: {spoken}")
    return value

# ===========================
# VALIDATION
# ===========================
def valid_int(value, low=None, high=None):
    try:
        v = int(value)
        if low is not None and not (low <= v <= high):
            return None
        return v
    except:
        return None

def valid_float(value, low=None, high=None):
    try:
        v = float(value)
        if low is not None and not (low <= v <= high):
            return None
        return v
    except:
        return None

def valid_bp(bp):
    try:
        clean = bp.replace("over", "/").replace(" ", "")
        sys, dia = map(int, clean.split("/"))
        if sys <= dia:
            return None
        if not (80 <= sys <= 200 and 50 <= dia <= 130):
            return None
        return clean
    except:
        return None

# ===========================
# UPLOAD EHR
# ===========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("### 📁 Upload Health Record", unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose CSV, Excel, or TXT", type=["csv", "xlsx", "xls", "txt"])
ehr_data = None
if uploaded_file:
    try:
        if uploaded_file.name.endswith((".csv", ".txt")):
            ehr_data = pd.read_csv(uploaded_file)
        else:
            ehr_data = pd.read_excel(uploaded_file)
        st.success("File loaded successfully!")
        st.dataframe(ehr_data.head())
    except Exception as e:
        st.error(f"Error loading file: {e}")
st.markdown('</div>', unsafe_allow_html=True)

# ===========================
# PATIENT INFO
# ===========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("### 🧾 Patient Information", unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    patient_id = voice_input("Patient ID", "id")
    age = voice_input("Age", "age")
with col2:
    gender = voice_input("Gender", "gender")
st.markdown('</div>', unsafe_allow_html=True)

# ===========================
# VITALS
# ===========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("### 🩺 Vitals", unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    bp = voice_input("Blood Pressure (120/80)", "bp")
with col2:
    heart_rate = voice_input("Heart Rate (40–180)", "hr")
with col3:
    temperature = voice_input("Temperature °F (95–105)", "temp")
st.markdown('</div>', unsafe_allow_html=True)

# ===========================
# CLINICAL DETAILS
# ===========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("### 🤒 Clinical Details", unsafe_allow_html=True)
symptoms = voice_input("Symptoms (comma separated)", "symptoms")
conditions = voice_input("Pre-existing Conditions", "conditions")
st.markdown('</div>', unsafe_allow_html=True)

# ===========================
# PREDICTION BUTTON
# ===========================
if st.button("🔍 Predict Risk"):

    # Check required fields
    required = [age, gender, symptoms, bp, heart_rate, temperature]
    if any(v is None or str(v).strip() == "" for v in required):
        st.warning("Please fill all required fields")
        st.stop()

    # Validate
    age_val = valid_int(age, 0, 120)
    hr_val = valid_int(heart_rate, 40, 180)
    temp_val = valid_float(temperature, 95, 105)
    bp_clean = valid_bp(bp)
    if None in [age_val, hr_val, temp_val] or not bp_clean:
        st.error("Invalid input detected. Please check values.")
        st.stop()

    data = {
        "Age": age_val,
        "Gender": gender.title(),
        "Symptoms": symptoms.title(),
        "Blood_Pressure": bp_clean,
        "Heart_Rate": hr_val,
        "Temperature_F": temp_val,
        "Pre_Existing_Conditions": conditions if conditions else "None"
    }

    with st.spinner("Analyzing patient data..."):
        prediction = predict(data)
        risk = risk_label(prediction)

    priority_score = round(float(prediction) * 100, 2)

    if priority_score >= 80:
        triage = "Critical"
    elif priority_score >= 50:
        triage = "Urgent"
    else:
        triage = "Stable"

    abnormal = any([
        hr_val < 60 or hr_val > 100,
        temp_val > 100.4,
        int(bp_clean.split("/")[0]) > 140
    ])

    # Department recommendation
    department = "🏥 General Consultation"
    if "chest pain" in symptoms.lower():
        department = "❤️ Cardiology"
    elif "shortness of breath" in symptoms.lower():
        department = "🫁 Pulmonology"
    elif "headache" in symptoms.lower():
        department = "🧠 Neurology"

    summary = f"Patient aged {age_val}, presenting with {symptoms}. Vitals: BP {bp_clean}, HR {hr_val} bpm, Temp {temp_val}°F. Risk: {risk}, Priority: {triage}."

    # Result card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"""
    <h3 style="text-align:center;">📊 Patient Risk Dashboard</h3>

    <!-- Circular Gauge -->
    <div class="gauge" style="--value:{priority_score};">
        <span>{priority_score}%</span>
    </div>

    <br>

    <!-- Animated Progress -->
    <div class="progress-container">
        <div class="progress-bar" style="--progress:{priority_score}%;"></div>
    </div>

    <br>

    <h4>🧮 Priority Score: {priority_score}%</h4>
    <p><strong>Risk Level:</strong> {risk}</p>
    <p><strong>Triage Category:</strong> {triage}</p>
    <p><strong>Recommended Department:</strong> {department}</p>
    <p><strong>Abnormal Vitals:</strong> {abnormal}</p>
    <hr>
    <h4>📝 Clinical Summary</h4>
    <p>{summary}</p>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
