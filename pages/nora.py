# ----------------------------
# 📦 Imports
# ----------------------------

import streamlit as st
import pandas as pd  # أو أي مكتبة تانية
import time

# لازم تيجي هنا، قبل أي حاجة من st.*
import streamlit as st

st.set_page_config(
    page_title="DataScope AI",
    layout="centered",
    initial_sidebar_state="auto",
    page_icon="📊",
   
)
# Rest of your code...
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@700&display=swap');

.fancy-title {
    font-family: 'Poppins', sans-serif;
    font-size: 3.5em;
    text-align: center;
    color: #ffffff;
    margin: 40px 0 20px 0;
    background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #FFD700);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: glow 2.5s ease-in-out infinite;
}

@keyframes glow {
    0%, 100% { text-shadow: 0 0 10px rgba(255,255,255,0.2); }
    50% { text-shadow: 0 0 20px rgba(255,255,255,0.6); }
}
</style>

<h1 class="fancy-title">🚀 Welcome to <span style="color:#9B59B6;">DataScope AI</span> ✨</h1>
""", unsafe_allow_html=True)




import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import base64

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, classification_report
from sklearn.preprocessing import (
    LabelEncoder, StandardScaler, MinMaxScaler,
    MaxAbsScaler, PowerTransformer
)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.ensemble import (
    RandomForestClassifier, IsolationForest
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import DBSCAN
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
from scipy import stats
from scipy.stats.mstats import winsorize

from ydata_profiling import ProfileReport  # type: ignore
from streamlit_pandas_profiling import st_profile_report  # type: ignore


# التهيئة
if 'df' not in st.session_state:
    st.session_state.df = pd.DataFrame()

# الاستخدام
if not st.session_state.df.empty:
    st.write("Data is available.")
else:
    st.write("No data available at the moment.")


# --------------------------------------------------------------------------------------------------------------------------------

# إضافة هذا الكود بعد الـ imports وقبل st.set_page_config

# ----------------------------
# 🎨 Custom CSS للواجهة الجذابة
# ----------------------------
def load_custom_css():
 st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800;900&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&display=swap');
    
    /* Reset and base styles */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 25%, #16213e 50%, #0f0f23 100%) !important;
        font-family: 'Poppins', sans-serif !important;
        overflow-x: hidden;
    }
    
    /* Landing page container */
    .landing-container {
        min-height: 100vh;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        position: relative;
        overflow: hidden;
    }
    .landing-container {
    background: linear-gradient(135deg, #1e1e2f 0%, #222244 100%) !important;
    }

    
    
    /* صندوق رفع الملفات المطور */
    .stFileUploader {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%) !important;
        border-radius: 20px !important;
        padding: 2rem !important;
        border: 2px dashed #667eea !important;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease !important;
    }
    
    .stFileUploader::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(102, 126, 234, 0.1), transparent);
        transform: rotate(45deg);
        transition: all 0.5s ease;
    }
    
    .stFileUploader:hover::before {
        animation: shimmer 1.5s ease-in-out infinite;
    }
    
    @keyframes shimmer {
        0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
        100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
    }
    
    .stFileUploader:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 30px rgba(102, 126, 234, 0.3);
        border-color: #764ba2 !important;
    }
    
    /* Animated background particles */
    /* Animated background particles */
    .particles {
        position: fixed;
        top: 100px;  /* ← بدل 0px، نزلها 100 بيكسل لتظهر بوضوح داخل الصفحة */
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 1;
    }

    
    .particle {
        position: absolute;
        border-radius: 50%;
        animation: float 6s ease-in-out infinite;
        opacity: 0.7;
    }
    
    .particle:nth-child(1) { left: 10%; width: 6px; height: 6px; background: #00f5ff; animation-delay: 0s; }
    .particle:nth-child(2) { left: 20%; width: 8px; height: 8px; background: #ff6b6b; animation-delay: 1s; }
    .particle:nth-child(3) { left: 30%; width: 4px; height: 4px; background: #ffd700; animation-delay: 2s; }
    .particle:nth-child(4) { left: 40%; width: 10px; height: 10px; background: #9b59b6; animation-delay: 0.5s; }
    .particle:nth-child(5) { left: 50%; width: 6px; height: 6px; background: #3498db; animation-delay: 1.5s; }
    .particle:nth-child(6) { left: 60%; width: 8px; height: 8px; background: #e74c3c; animation-delay: 2.5s; }
    .particle:nth-child(7) { left: 70%; width: 5px; height: 5px; background: #2ecc71; animation-delay: 3s; }
    .particle:nth-child(8) { left: 80%; width: 7px; height: 7px; background: #f39c12; animation-delay: 1.8s; }
    .particle:nth-child(9) { left: 90%; width: 9px; height: 9px; background: #1abc9c; animation-delay: 0.8s; }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        33% { transform: translateY(-20px) rotate(120deg); }
        66% { transform: translateY(10px) rotate(240deg); }
    }
    
    /* Hero section */
    .hero-section {
        text-align: center;
        z-index: 10;
        position: relative;
        padding: 4rem 2rem;
        max-width: 1200px;
    }
    
    .main-title {
        font-family: 'Orbitron', monospace !important;
        font-size: 4.5rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #00f5ff, #ff6b6b, #ffd700, #9b59b6) !important;
        background-size: 400% 400% !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        margin-bottom: 1rem !important;
        animation: gradientShift 3s ease-in-out infinite, glow 2s ease-in-out infinite alternate !important;
        text-shadow: 0 0 30px rgba(0, 245, 255, 0.5) !important;
        line-height: 1.2 !important;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes glow {
        0% { text-shadow: 0 0 20px rgba(0, 245, 255, 0.5), 0 0 40px rgba(255, 107, 107, 0.3); }
        100% { text-shadow: 0 0 30px rgba(255, 107, 107, 0.8), 0 0 60px rgba(0, 245, 255, 0.5); }
    }
    
    .subtitle {
        font-size: 1.8rem !important;
        color: rgba(255, 255, 255, 0.9) !important;
        margin-bottom: 3rem !important;
        font-weight: 300 !important;
        animation: fadeInUp 1s ease-out 0.5s both !important;
    }
    
    .subtitle span {
        background: linear-gradient(90deg, #00f5ff, #ffd700) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        font-weight: 600 !important;
    }
    
    /* Feature cards */
    .features-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 2rem;
        margin: 4rem 0;
        padding: 0 2rem;
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(15px) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 20px !important;
        padding: 2.5rem !important;
        text-align: center !important;
        transition: all 0.4s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
        position: relative !important;
        overflow: hidden !important;
        animation: fadeInUp 1s ease-out both !important;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        transition: left 0.6s ease;
    }
    
    .feature-card:hover::before {
        left: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-15px) scale(1.02) !important;
        box-shadow: 0 25px 50px rgba(0, 245, 255, 0.2) !important;
        border-color: rgba(0, 245, 255, 0.5) !important;
    }
    
    .feature-icon {
        font-size: 4rem !important;
        margin-bottom: 1.5rem !important;
        display: block !important;
        animation: bounce 2s infinite !important;
    }
    
    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-10px); }
        60% { transform: translateY(-5px); }
    }
    
    .feature-title {
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #00f5ff !important;
        margin-bottom: 1rem !important;
    }
    
    .feature-desc {
        color: rgba(255, 255, 255, 0.8) !important;
        line-height: 1.6 !important;
        font-size: 1rem !important;
    }
    
    /* CTA Button */
    .cta-container {
        margin: 4rem 0 2rem 0;
        text-align: center;
    }
    
    .cta-button {
        background: linear-gradient(135deg, #00f5ff, #ff6b6b) !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 1.2rem 3rem !important;
        font-size: 1.3rem !important;
        font-weight: 700 !important;
        color: white !important;
        cursor: pointer !important;
        transition: all 0.4s ease !important;
        position: relative !important;
        overflow: hidden !important;
        box-shadow: 0 15px 35px rgba(0, 245, 255, 0.3) !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
        animation: pulse 2s infinite !important;
    }
    
    .cta-button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.4), transparent);
        transition: left 0.5s ease;
    }
    
    .cta-button:hover::before {
        left: 100%;
    }
    
    .cta-button:hover {
        transform: translateY(-5px) scale(1.05) !important;
        box-shadow: 0 20px 40px rgba(255, 107, 107, 0.4) !important;
        background: linear-gradient(135deg, #ff6b6b, #00f5ff) !important;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 15px 35px rgba(0, 245, 255, 0.3); }
        50% { box-shadow: 0 15px 35px rgba(255, 107, 107, 0.4); }
        100% { box-shadow: 0 15px 35px rgba(0, 245, 255, 0.3); }
    }
    
    /* Stats section */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 2rem;
        margin: 3rem 0;
        padding: 0 2rem;
    }
    
    .stat-item {
        text-align: center;
        padding: 2rem;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    .stat-number {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00f5ff, #ffd700);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        color: rgba(255, 255, 255, 0.7);
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    /* Footer */
    .landing-footer {
        margin-top: 4rem;
        padding: 2rem;
        text-align: center;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        background: rgba(0, 0, 0, 0.2);
    }
    
    .footer-text {
        color: rgba(255, 255, 255, 0.6);
        font-size: 0.9rem;
    }
    
    /* Animation delays for cards */
    .feature-card:nth-child(1) { animation-delay: 0.2s; }
    .feature-card:nth-child(2) { animation-delay: 0.4s; }
    .feature-card:nth-child(3) { animation-delay: 0.6s; }
    .feature-card:nth-child(4) { animation-delay: 0.8s; }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(50px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-title {
            font-size: 3rem !important;
        }
        .subtitle {
            font-size: 1.4rem !important;
        }
        .features-grid {
            grid-template-columns: 1fr;
            padding: 0 1rem;
        }
        .hero-section {
            padding: 2rem 1rem;
        }
    }
    
    section[data-testid="stSidebar"] {
        background: linear-gradient(135deg, rgba(31, 40, 77, 0.3), rgba(58, 66, 111, 0.3)) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        box-shadow: 5px 0 20px rgba(0, 245, 255, 0.1) !important;
        transition: all 0.5s ease-in-out !important;
    }


    }
    
    
    

    
    
    </style>
    """, unsafe_allow_html=True)






def add_ai_robot():
    st.markdown("""
    <style>
    .ai-robot {
        position: fixed;
        bottom: 20px;
        right: 20px;
        width: 170px;
        z-index: 1000;
        animation: float 3s ease-in-out infinite;
    }

    @keyframes float {
        0% { transform: translatey(0px); }
        50% { transform: translatey(-10px); }
        100% { transform: translatey(0px); }
    }
    </style>

    <img src="https://img.freepik.com/free-photo/3d-rendering-biorobots-concept_23-2149524396.jpg?uid=R156157526&ga=GA1.1.946530789.1727190018&semt=ais_hybrid&w=740" class="ai-robot">
    """, unsafe_allow_html=True)






# ----------------------------
# 🌟 إضافة شارة مميزة للمشروع
# ----------------------------
def add_project_badge():
    st.markdown("""
    <div class="project-badge">
        🚀 Premium ML Platform
    </div>
    """, unsafe_allow_html=True)

# ----------------------------
# ✨ إضافة تأثير الجسيمات المتحركة
# ----------------------------
def add_floating_particles():
    st.markdown("""
    <div class="particles">
        <div class="particle" style="left: 10%; width: 6px; height: 6px; background: #4ECDC4; animation-delay: 0s;"></div>
        <div class="particle" style="left: 20%; width: 4px; height: 4px; background: #FF6B6B; animation-delay: 1s;"></div>
        <div class="particle" style="left: 30%; width: 8px; height: 8px; background: #FFD700; animation-delay: 2s;"></div>
        <div class="particle" style="left: 40%; width: 5px; height: 5px; background: #9B59B6; animation-delay: 3s;"></div>
        <div class="particle" style="left: 50%; width: 7px; height: 7px; background: #3498DB; animation-delay: 4s;"></div>
        <div class="particle" style="left: 60%; width: 6px; height: 6px; background: #E74C3C; animation-delay: 0.5s;"></div>
        <div class="particle" style="left: 70%; width: 4px; height: 4px; background: #2ECC71; animation-delay: 1.5s;"></div>
        <div class="particle" style="left: 80%; width: 8px; height: 8px; background: #F39C12; animation-delay: 2.5s;"></div>
        <div class="particle" style="left: 90%; width: 5px; height: 5px; background: #1ABC9C; animation-delay: 3.5s;"></div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------
# 🎯 دالة إنشاء بطاقات معلومات جذابة
# ----------------------------
def create_info_card(title, value, icon, color):
    st.markdown(f"""
    <div class="metric-card" style="background: linear-gradient(135deg, {color}22, {color}44);">
        <div style="font-size: 3em; margin-bottom: 10px;">{icon}</div>
        <div style="font-size: 2em; font-weight: bold; margin-bottom: 5px;">{value}</div>
        <div style="font-size: 1.2em; opacity: 0.8;">{title}</div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------
# 🎨 دالة إنشاء عنوان مميز بتأثيرات
# ----------------------------
def create_animated_title(title, subtitle=""):
    st.markdown(f"""
    <style>
    @keyframes pulse {{
        0% {{ transform: scale(1); opacity: 0.9; }}
        50% {{ transform: scale(1.03); opacity: 1; }}
        100% {{ transform: scale(1); opacity: 0.9; }}
    }}
    .animated-title {{
        text-align: center;
        padding: 50px 20px 30px 20px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 25px;
        backdrop-filter: blur(10px);
        box-shadow: 0 0 30px rgba(255, 255, 255, 0.1);
        animation: fadeIn 1s ease-in-out;
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(-20px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    </style>

    <div class="animated-title">
        <div style="font-size: 2em;">📊</div>
        <h1 style="
            font-size: 3.2em; 
            background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #FFD700);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: pulse 3s infinite;
            margin-bottom: 10px;
        ">{title}</h1>
        {f'<p style="font-size: 1.3em; color: rgba(255,255,255,0.85); font-style: italic; margin-top: 10px;">{subtitle}</p>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)



# ----------------------------
# 📊 دالة إنشاء قسم إحصائيات جذاب
# ----------------------------
def create_stats_section(df):
    st.markdown("<h2 style='text-align: center; margin: 30px 0;'>📊 Data Overview</h2>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        create_info_card("Number of Rows", f"{df.shape[0]:,}", "📊", "#FF6B6B")
    
    with col2:
        create_info_card("Number of Columns", df.shape[1], "📈", "#4ECDC4")
    
    with col3:
        missing_values = df.isnull().sum().sum()
        create_info_card("Missing Values", f"{missing_values:,}", "🕳️", "#FFD700")
    
    with col4:
        numeric_cols = len(df.select_dtypes(include='number').columns)
        create_info_card("Numeric Columns", numeric_cols, "🔢", "#9B59B6")

# At the beginning of the main script, after st.set_page_config:
load_custom_css()
add_project_badge()
add_floating_particles()
add_ai_robot()


# Replace the current title with:
create_animated_title("Advanced Data Analytics Platform", "An Intelligent System for Comprehensive Data Analysis and Machine Learning")


# In the data display section, add:
# if not st.session_state.df.empty:
#     create_stats_section(st.session_state.df)

    
    
# --------------------------------------------------------------------------------------------------------------------------------











# 🛠️ Custom Modules
from models import (
    detect_task_type, evaluate_model, get_metrics, get_models,
    load_data, load_model, predict_new_data, prepare_data,
    save_model, train_single_model
)

# ----------------------------
# ⬇️ Download Button Utility
# ----------------------------
def get_table_download_link(df, filename="processed_data.csv"):
    """Generates a link allowing the data in the given dataframe to be downloaded"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">💾 Download Processed Data as CSV</a>'
    return href

# ----------------------------
# ⚙️ Page Configuration
# ----------------------------
# st.set_page_config(
#     page_title="Data Analysis Project",
#     layout="wide"
# )
# st.title("📈 Telecom Customer Churn Prediction")

# ----------------------------
# 📂 File Upload
# ----------------------------
uploaded_file = st.sidebar.file_uploader(
    "Upload your data:",
    type=["csv", "xlsx", "xls"]
)

if not uploaded_file:
    st.info("📂 Please upload a CSV or Excel file to get started.")

# ----------------------------
# 📊 Session State Initialization
# ----------------------------
for key in ['data', 'df']:
    if key not in st.session_state:
        st.session_state[key] = pd.DataFrame()

if 'uploaded_file_name' not in st.session_state:
    st.session_state.uploaded_file_name = ""

# ----------------------------
# 📈 Gauge Chart Utility
# ----------------------------
def create_gauge(value, title, color):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={'text': title},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 50], 'color': "red"},
                    {'range': [50, 100], 'color': "blue"}
                ]
            }
        )
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# 📥 Load Data
# ----------------------------
if uploaded_file:
    if st.session_state.uploaded_file_name != uploaded_file.name:
        df_raw = load_data(uploaded_file)
        st.session_state.data = df_raw.copy()
        st.session_state.df = df_raw.copy()
        st.session_state.uploaded_file_name = uploaded_file.name
        st.success("✅ Data loaded successfully!")

# ----------------------------
# 🧾 Main App Logic
# ----------------------------
if not st.session_state.df.empty:
    df = st.session_state.df.copy()

    # 📋 Raw Data Preview
    st.subheader("📋 Raw Data Preview")
    num_rows = st.slider(
        "Choose the number of rows to display:",
        min_value=1,
        max_value=len(df),
        value=5
    )
    st.dataframe(df.head(num_rows))

    # ----------------------------
    # 🔖 Tabs
    # ----------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📑 Report About Data",
        "🧹 Data Preprocessing",
        "📊 Data Visualization",
        "🤖 Model Setup & Train"
    ])

    with tab1:
        st.header("📑 Automated Data Profiling Report")

        # Check if preprocessed data is available
        if "df" not in st.session_state or st.session_state.df.empty:
            st.warning("⚠️ Please upload and preprocess the dataset to proceed with profiling.")
            st.stop()

        df = st.session_state.df.copy()
        st.success(f"✅ Dataset loaded successfully with **{df.shape[0]} rows** and **{df.shape[1]} columns**.")

        st.markdown("### 📊 Overview")
        st.info("This report includes a comprehensive analysis of the dataset, covering missing values, data types, distributions, correlations, and more.")

        # Report generation trigger
        if st.button("🧾 Generate Profiling Report"):
            try:
                max_rows = 10000
                if df.shape[0] > max_rows:
                    st.warning(f"⚠️ The dataset contains more than {max_rows} rows. Profiling may take longer and has been limited to a random sample.")
                    df_sample = df.sample(max_rows, random_state=42)
                else:
                    df_sample = df

                with st.spinner("🔄 Generating report. Please wait..."):
                    profile = ProfileReport(df_sample, title="Automated Data Profiling Report", explorative=True)
                    st_profile_report(profile)

                    # Download option
                    report_html = profile.to_html()
                    st.download_button(
                        label="⬇️ Download Report (HTML)",
                        data=report_html,
                        file_name="data_profiling_report.html",
                        mime="text/html"
                    )
            except Exception as e:
                st.error(f"❌ An error occurred while generating the report:\n\n`{e}`")
        else:
            st.info("ℹ️ Click the **'Generate Profiling Report'** button above to begin.")

    with tab2:
        tab_clean, tab_impute, tab_scale, tab_adv = st.tabs(["🧼 Cleaning", "🧩 Imputation", "📐 Scaling", "🛠️ Advanced"])
        with tab_clean:
            st.subheader("🧼 Data Cleaning")
            st.markdown("---")
            # --- NULLS SECTION ---
            st.markdown("### 🕳️ Missing Values")

            null_columns = st.multiselect(
                "Select columns to check for null values:",
                options=["All Columns"] + df.columns.tolist(),
                key="null_columns"
            )

            if st.button("Check Nulls"):
                if not null_columns:
                    st.warning("Please select at least one option.")
                else:
                    columns_to_check = df.columns if "All Columns" in null_columns else null_columns
                    null_counts = df[columns_to_check].isnull().sum()
                    null_counts = null_counts[null_counts > 0]

                    if null_counts.empty:
                        st.success("No missing values found in selected columns.")
                    else:
                        null_df = null_counts.reset_index()
                        null_df.columns = ['Column Name', 'Missing Values']
                        st.dataframe(null_df)

            # --- DUPLICATES SECTION ---
            st.markdown("---")
            st.markdown("### 🧬 Duplicates")

            dup_columns = st.multiselect(
                "Select columns to check/remove duplicates:",
                options=["All Columns"] + df.columns.tolist(),
                key="dup_columns"
            )

            if st.button("Check Duplicates"):
                if not dup_columns:
                    st.warning("Please select at least one option.")
                else:
                    duplicate_rows = (
                        df[df.duplicated()] if "All Columns" in dup_columns
                        else df[df.duplicated(subset=dup_columns)]
                    )

                    if duplicate_rows.empty:
                        st.success("No duplicate rows found.")
                    else:
                        st.error(f"Found {duplicate_rows.shape[0]} duplicate rows:")
                        st.dataframe(duplicate_rows)

            if st.button("Remove Duplicates"):
                if not dup_columns:
                    st.warning("Please select at least one option.")
                else:
                    initial_count = df.shape[0]
                    df = (
                        df.drop_duplicates().copy() if "All Columns" in dup_columns
                        else df.drop_duplicates(subset=dup_columns).copy()
                    )
                    final_count = df.shape[0]
                    removed = initial_count - final_count
                    st.session_state.df = df.copy()

                    if removed == 0:
                        st.info("No duplicates were removed.")
                    else:
                        st.success(f"Removed {removed} duplicate row(s).")

            # --- DROP COLUMNS SECTION ---
            st.markdown("---")
            st.markdown("### 🧹 Drop Columns")

            drop_cols = st.multiselect(
                "Select columns to drop:",
                options=["All Columns"] + df.columns.tolist(),
                key="drop_columns"
            )

            if st.button("Drop Selected Columns"):
                if not drop_cols:
                    st.warning("Please select at least one option.")
                else:
                    cols_to_drop = df.columns if "All Columns" in drop_cols else drop_cols
                    df = df.drop(columns=cols_to_drop).copy()
                    st.session_state.df = df.copy()
                    st.success(f"Dropped {len(cols_to_drop)} column(s): {', '.join(cols_to_drop)}")

            st.markdown("---")
            # --- DOWNLOAD BUTTON ---
            if not df.empty:
                csv = st.session_state.df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Cleaned Data",
                    data=csv,
                    file_name='cleaned_data.csv',
                    mime='text/csv'
                )

        with tab_impute:
            st.subheader("🧩 Missing Value Imputation")
            st.markdown("---")

            method = st.selectbox("Select Imputation Method", ["Simple", "KNN", "Iterative"])
            df_copy = df.copy()

            num_cols = df.select_dtypes(include='number').columns.tolist()
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

            # ---------------- NUMERICAL ---------------- #
            st.markdown("### 🔢 Numerical Imputation")
            
            num_selection = st.radio("Choose columns for numerical imputation:", ["All Numerical", "Select Specific"])
            selected_num_cols = num_cols if num_selection == "All Numerical" else st.multiselect("Select numerical columns:", num_cols)

            if method == "Simple":
                strategy = st.selectbox("Select strategy for numerical imputation:", ["mean", "median", "most_frequent"])
            elif method == "KNN":
                n_neighbors = st.slider("Number of neighbors (K)", min_value=1, max_value=10, value=5)
            elif method == "Iterative":
                pass  # no additional parameters

            st.markdown("---")

            # ---------------- CATEGORICAL ---------------- #
            if method == "Simple":
                st.markdown("### 🔠 Categorical Imputation")

                cat_selection = st.radio("Choose columns for categorical imputation:", ["All Categorical", "Select Specific"])
                selected_cat_cols = cat_cols if cat_selection == "All Categorical" else st.multiselect("Select categorical columns:", cat_cols)

                st.info("Categorical strategy is fixed to: **most_frequent**")

            else:
                selected_cat_cols = []

            st.markdown("---")

            # ---------------- APPLY BUTTON ---------------- #
            if st.button("🚀 Apply Imputation"):
                try:
                    # Numerical Imputation
                    if selected_num_cols:
                        if method == "Simple":
                            num_imputer = SimpleImputer(strategy=strategy)
                        elif method == "KNN":
                            num_imputer = KNNImputer(n_neighbors=n_neighbors)
                        elif method == "Iterative":
                            num_imputer = IterativeImputer()

                        df_copy[selected_num_cols] = num_imputer.fit_transform(df_copy[selected_num_cols])

                    # Categorical Imputation
                    if selected_cat_cols:
                        cat_imputer = SimpleImputer(strategy="most_frequent")
                        df_copy[selected_cat_cols] = cat_imputer.fit_transform(df_copy[selected_cat_cols])

                    st.session_state.df = df_copy.copy()
                    st.success("✅ Imputation applied successfully.")

                except Exception as e:
                    st.error(f"❌ Error during imputation: {e}")

            # --- DOWNLOAD BUTTON ---
            st.markdown("---")
            csv = st.session_state.df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Imputed Data",
                data=csv,
                file_name="imputed_data.csv",
                mime="text/csv"
            )

        with tab_scale:
            st.subheader("📐 Feature Scaling")
            st.markdown("---")

            scale_method = st.selectbox("Select Scaling Method", ["standard", "minmax", "maxabs", "power", "robust", "log"])
            
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            if not numeric_cols:
                st.warning("No numeric columns found for scaling.")
            else:
                col_selection = st.radio("Columns to scale:", ["All Numeric", "Select Specific"])
                cols_to_transform = numeric_cols if col_selection == "All Numeric" else st.multiselect("Select columns to scale:", numeric_cols)

                st.markdown("---")

                # Scaling parameters
                if scale_method == "standard":
                    st.markdown("**Standard Scaler Options**")
                    with_mean = st.checkbox("Center the data before scaling", value=True)
                    with_std = st.checkbox("Scale to unit variance", value=True)

                elif scale_method == "minmax":
                    st.markdown("**MinMax Scaler Options**")
                    min_val = st.number_input("Minimum value", -10.0, 10.0, 0.0, step=0.1)
                    max_val = st.number_input("Maximum value", -10.0, 10.0, 1.0, step=0.1)

                elif scale_method == "power":
                    st.markdown("**Power Transformer Options**")
                    power_method = st.selectbox("Power method", ["yeo-johnson", "box-cox"])

                elif scale_method == "robust":
                    st.markdown("**Robust Scaler Options**")
                    q_low = st.slider("Lower quantile", 0, 49, 25)
                    q_high = st.slider("Upper quantile", 51, 100, 75)

                elif scale_method == "log":
                    st.markdown("**Log Transformation Options**")
                    log_base = st.selectbox("Log base", ["natural", "10", "2"])

                st.markdown("---")

                if st.button("🚀 Apply Scaling"):
                    try:
                        if not cols_to_transform:
                            st.warning("Please select at least one column.")
                        else:
                            df_copy = df.copy()
                            df_copy[cols_to_transform] = df_copy[cols_to_transform].fillna(df_copy[cols_to_transform].mean())

                            if scale_method == "log":
                                for col in cols_to_transform:
                                    if (df_copy[col] <= 0).any():
                                        df_copy[col] += abs(df_copy[col].min()) + 1

                                    if log_base == "natural":
                                        df_copy[col] = np.log(df_copy[col])
                                    elif log_base == "10":
                                        df_copy[col] = np.log10(df_copy[col])
                                    elif log_base == "2":
                                        df_copy[col] = np.log2(df_copy[col])

                            else:
                                if scale_method == "standard":
                                    scaler = preprocessing.StandardScaler(with_mean=with_mean, with_std=with_std)
                                elif scale_method == "minmax":
                                    scaler = preprocessing.MinMaxScaler(feature_range=(min_val, max_val))
                                elif scale_method == "maxabs":
                                    scaler = preprocessing.MaxAbsScaler()
                                elif scale_method == "power":
                                    scaler = preprocessing.PowerTransformer(method=power_method)
                                elif scale_method == "robust":
                                    scaler = preprocessing.RobustScaler(quantile_range=(q_low, q_high))

                                df_copy[cols_to_transform] = scaler.fit_transform(df_copy[cols_to_transform])

                            st.session_state.df = df_copy.copy()
                            st.success(f"✅ {scale_method.capitalize()} scaling applied successfully.")
                            st.dataframe(df_copy[cols_to_transform].head())

                    except Exception as e:
                        st.error(f"❌ Error during scaling: {e}")

                # Download button
                csv = st.session_state.df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Scaled Data",
                    data=csv,
                    file_name="scaled_data.csv",
                    mime="text/csv"
                )


        with tab_adv:
            # --- 1. Outlier Detection & Treatment ---
            st.markdown("### 🪓 Make It Perfect Now")
            st.markdown("---")
            outlier_method = st.selectbox(
                "Select Outlier Detection/Treatment Method",
                ["zscore", "isolationforest", "dbscan", "winsorizing"],
                key="adv_outlier_method"
            )

            # Parameters based on chosen method
            if outlier_method == "zscore":
                z_threshold = st.slider("Z-Score Threshold", 1.0, 5.0, 3.0, step=0.1)
                treatment_option = st.radio("Treatment Method", ["Remove", "Winsorize"], horizontal=True)

            elif outlier_method == "isolationforest":
                iso_contamination = st.slider("Contamination (Isolation Forest)", 0.01, 0.2, 0.05, step=0.01)

            elif outlier_method == "dbscan":
                dbscan_eps = st.slider("Epsilon (DBSCAN)", 1.0, 10.0, 3.0, step=0.1)
                dbscan_min_samples = st.slider("Min Samples (DBSCAN)", 2, 20, 5)

            elif outlier_method == "winsorizing":
                low_limit = st.slider("Lower limit (%)", 0.0, 20.0, 5.0, 0.5) / 100
                high_limit = st.slider("Upper limit (%)", 0.0, 20.0, 5.0, 0.5) / 100
                cols_to_transform = st.multiselect(
                    "Select columns to transform",
                    df.select_dtypes(include=np.number).columns.tolist(),
                    default=df.select_dtypes(include=np.number).columns.tolist()
                )

            # Process button
            btn_text = "Apply Winsorization" if outlier_method == "winsorizing" else "Process Outliers"
            if st.button(btn_text, key="adv_process_outliers"):
                df_copy = df.copy()  # Work with a copy
                numeric_cols = df_copy.select_dtypes(include=np.number).columns.tolist()

                if not numeric_cols:
                    st.warning("No numeric columns found for outlier processing.")
                else:
                    try:
                        if outlier_method == "zscore":
                            z_scores = np.abs(stats.zscore(df_copy[numeric_cols].fillna(df_copy[numeric_cols].mean())))
                            if treatment_option == "Remove":
                                df_cleaned = df_copy[(z_scores < z_threshold).all(axis=1)]
                                removed_rows = len(df_copy) - len(df_cleaned)
                                st.success(f"✅ Removed {removed_rows} outliers using Z-Score method.")
                                st.session_state.df = df_cleaned.copy()
                            else:
                                # Winsorize outliers
                                for col in numeric_cols:
                                    na_mask = df_copy[col].isna()
                                    non_na_values = df_copy.loc[~na_mask, col].values
                                    col_mean = non_na_values.mean()
                                    col_std = non_na_values.std()
                                    upper_limit = col_mean + z_threshold * col_std
                                    lower_limit = col_mean - z_threshold * col_std
                                    clipped_vals = np.clip(non_na_values, lower_limit, upper_limit)
                                    df_copy.loc[~na_mask, col] = clipped_vals
                                st.success(f"✅ Winsorized outliers using Z-Score method (threshold: {z_threshold}).")
                                st.session_state.df = df_copy.copy()

                        elif outlier_method == "isolationforest":
                            iso_forest = IsolationForest(contamination=iso_contamination, random_state=42)
                            df_numeric_filled = df_copy[numeric_cols].fillna(df_copy[numeric_cols].mean())
                            preds = iso_forest.fit_predict(df_numeric_filled)
                            df_cleaned = df_copy[preds != -1]
                            removed_rows = len(df_copy) - len(df_cleaned)
                            st.success(f"✅ Removed {removed_rows} outliers using Isolation Forest.")
                            st.session_state.df = df_cleaned.copy()

                        elif outlier_method == "dbscan":
                            clusterer = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
                            df_numeric_filled = df_copy[numeric_cols].fillna(df_copy[numeric_cols].mean())
                            clusterer.fit(df_numeric_filled)
                            df_cleaned = df_copy[clusterer.labels_ != -1]
                            removed_rows = len(df_copy) - len(df_cleaned)
                            st.success(f"✅ Removed {removed_rows} outliers using DBSCAN.")
                            st.session_state.df = df_cleaned.copy()

                        elif outlier_method == "winsorizing":
                            for col in cols_to_transform:
                                na_mask = df_copy[col].isna()
                                non_na_values = df_copy.loc[~na_mask, col].values
                                if len(non_na_values) > 0:
                                    winsorized_values = stats.mstats.winsorize(non_na_values, limits=(low_limit, high_limit))
                                    df_copy.loc[~na_mask, col] = winsorized_values
                            st.success(f"✅ Winsorization applied with limits ({low_limit*100}%, {high_limit*100}%)!")
                            st.session_state.df = df_copy.copy()

                        st.dataframe(st.session_state.df.head())
                        st.info("🔄 Data updated in session state.")

                    except Exception as e:
                        st.error(f"❌ Error during outlier processing: {e}")

            # --- 2. Encode Labels (Label Encoding) ---
            st.markdown("---")
            st.markdown("### 🔄 Categorical Encoding")

            obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if not obj_cols:
                st.info("ℹ️ No categorical columns found for encoding.")
            else:
                encoding_method = st.selectbox(
                    "Select Encoding Method",
                    [
                        "Label Encoding",
                        "One-Hot Encoding",
                        "Ordinal Encoding",
                        "Frequency Encoding",
                        "Target Encoding"
                    ],
                    key="encoding_method"
                )

                if encoding_method == "Label Encoding":
                    selected_cols = st.multiselect(
                        "Select Categorical Columns to Encode",
                        obj_cols,
                        default=obj_cols[:1],
                        key="label_encode_cols"
                    )

                    if st.button("Apply Label Encoding", key="label_encode_button"):
                        if not selected_cols:
                            st.warning("⚠️ Please select at least one column.")
                        else:
                            df_encoded = df.copy()
                            le = LabelEncoder()
                            for col in selected_cols:
                                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                            st.success(f"✅ Encoded {len(selected_cols)} categorical column(s).")
                            st.dataframe(df_encoded[selected_cols].head())
                            st.session_state.df = df_encoded.copy()
                            st.info("🔄 Data updated in session state.")

                elif encoding_method == "One-Hot Encoding":
                    selected_cols = st.multiselect(
                        "Select Categorical Columns for One-Hot Encoding",
                        obj_cols,
                        key="onehot_encode_cols"
                    )
                    drop_first = st.checkbox("Drop First Column (Avoid Multicollinearity)", value=True)

                    if st.button("Apply One-Hot Encoding", key="onehot_button"):
                        if not selected_cols:
                            st.warning("⚠️ Please select at least one column.")
                        else:
                            df_encoded = pd.get_dummies(df, columns=selected_cols, drop_first=drop_first)
                            st.success(f"✅ Applied One-Hot Encoding on {len(selected_cols)} columns.")
                            st.dataframe(df_encoded.head())
                            st.session_state.df = df_encoded.copy()
                            st.info("🔄 Data updated in session state.")

                elif encoding_method == "Ordinal Encoding":
                    selected_cols = st.multiselect(
                        "Select Ordinal Columns",
                        obj_cols,
                        key="ordinal_encode_cols"
                    )
                    ordinal_mappings = {}
                    if selected_cols:
                        for col in selected_cols:
                            unique_vals = sorted(df[col].dropna().unique())
                            mapping = {val: idx for idx, val in enumerate(unique_vals)}
                            ordinal_mappings[col] = mapping
                            st.write(f"🔢 Mapping for `{col}`:", mapping)

                    if st.button("Apply Ordinal Encoding", key="ordinal_button"):
                        if not selected_cols:
                            st.warning("⚠️ Please select at least one column.")
                        else:
                            df_encoded = df.copy()
                            for col in selected_cols:
                                df_encoded[col] = df_encoded[col].map(ordinal_mappings[col])
                            st.success(f"✅ Applied Ordinal Encoding on {len(selected_cols)} columns.")
                            st.dataframe(df_encoded[selected_cols].head())
                            st.session_state.df = df_encoded.copy()
                            st.info("🔄 Data updated in session state.")

                elif encoding_method == "Frequency Encoding":
                    selected_cols = st.multiselect(
                        "Select Columns for Frequency Encoding",
                        obj_cols,
                        key="freq_encode_cols"
                    )

                    if st.button("Apply Frequency Encoding", key="freq_button"):
                        if not selected_cols:
                            st.warning("⚠️ Please select at least one column.")
                        else:
                            df_encoded = df.copy()
                            for col in selected_cols:
                                freq_map = df_encoded[col].value_counts(normalize=True)
                                df_encoded[f"{col}_freq"] = df_encoded[col].map(freq_map)
                            st.success(f"✅ Applied Frequency Encoding on {len(selected_cols)} columns.")
                            st.dataframe(df_encoded[[f"{col}_freq" for col in selected_cols]].head())
                            st.session_state.df = df_encoded.copy()
                            st.info("🔄 Data updated in session state.")

                elif encoding_method == "Target Encoding":
                    target_col = st.selectbox("Select Target Column", df.columns, key="target_encode_target")
                    selected_cols = st.multiselect(
                        "Select Categorical Columns for Target Encoding",
                        obj_cols,
                        key="target_encode_cols"
                    )

                    if st.button("Apply Target Encoding", key="target_button"):
                        if not selected_cols or not target_col:
                            st.warning("⚠️ Please select a target and at least one column.")
                        else:
                            df_encoded = df.copy()
                            for col in selected_cols:
                                mapping = df_encoded.groupby(col)[target_col].mean()
                                df_encoded[f"{col}_target"] = df_encoded[col].map(mapping)
                            st.success(f"✅ Applied Target Encoding on {len(selected_cols)} columns.")
                            st.dataframe(df_encoded[[f"{col}_target" for col in selected_cols]].head())
                            st.session_state.df = df_encoded.copy()
                            st.info("🔄 Data updated in session state.")

            # --- 7. Apply SMOTE for Class Balancing ---
            from collections import Counter

            st.markdown("---")
            st.markdown("### 🔁 Apply SMOTE (Class Balancing)")

            target_col = st.selectbox("Select Target Column for SMOTE", df.columns, key="adv_smote_target")

            if st.button("Apply SMOTE", key="adv_smote_button"):
                try:
                    df_clean = df.copy()
                    y = df_clean[target_col]

                    if y.isnull().any():
                        st.warning("⚠️ Target column contains missing values. Please handle them before SMOTE.")
                    else:
                        class_counts = y.value_counts()
                        min_class_count = class_counts.min()

                        if min_class_count < 6:
                            st.warning(f"⚠️ SMOTE requires at least 6 samples per class (found {min_class_count}).")
                        else:
                            X = df_clean.drop(columns=[target_col])
                            y = df_clean[target_col]

                            # Keep only numeric columns
                            X = X.select_dtypes(include=np.number).copy()
                            X = X.fillna(X.mean())

                            if y.dtype == 'object' or y.nunique() < 20:
                                smote = SMOTE(random_state=42)
                                X_res, y_res = smote.fit_resample(X, y)
                                df_resampled = pd.concat([X_res, y_res], axis=1)
                                st.success(f"✅ SMOTE applied. Dataset size increased from {len(df)} to {len(df_resampled)}.")
                                st.session_state.df = df_resampled.copy()
                                st.dataframe(df_resampled.head())
                            else:
                                st.warning("⚠️ Target column seems continuous or has too many classes for SMOTE.")

                except Exception as e:
                    st.error(f"❌ Error applying SMOTE: {e}")

                
            # --- DOWNLOAD BUTTON ---
            st.markdown("---")
            csv = st.session_state.df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Perfect Data",
                data=csv,
                file_name="Preprocessed_data.csv",
                mime="text/csv"
            )

    with tab3:
        st.header("📊 Data Visualization")

        if "data" not in st.session_state or st.session_state.data.empty:
            st.warning("⚠️ Please upload data first to visualize.")
            st.stop()

        df = st.session_state.data.copy()
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        obj_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        viz_types = [
            "Histogram", "Box Plot", "Density Plot", "Bar Chart", "Pie Chart", "Violin Plot",
            "Scatter Plot", "Line Plot", "Heatmap", "Pair Plot", "3D Scatter"
        ]
        viz_type = st.selectbox("Select Visualization Type", viz_types)

        # Mapping visualization type to required number of columns
        col_requirements = {
            "Histogram": 1,
            "Box Plot": 2,
            "Density Plot": 1,
            "Bar Chart": 1,
            "Pie Chart": 1,
            "Violin Plot": 2,
            "Scatter Plot": 2,
            "Line Plot": 2,
            "Heatmap": 0,
            "Pair Plot": 0,
            "3D Scatter": 3,
        }

        single_col_viz = {"Histogram", "Density Plot", "Bar Chart", "Pie Chart"}

        # Checkbox for multi-column views for applicable viz types
        use_multi = False
        if viz_type not in single_col_viz:
            default_required = col_requirements.get(viz_type, 1)
            use_multi = st.checkbox(f"Use multi-column view ({default_required} columns)", value=True)

        selected_cols = []

        try:
            # Select columns based on viz_type and use_multi flag
            if viz_type == "Histogram":
                col = st.selectbox("Select numeric column for histogram", numeric_cols)
                selected_cols = [col]

            elif viz_type == "Box Plot":
                if use_multi:
                    cat_col = st.selectbox("Select categorical column (or None)", obj_cols + ["None"])
                    num_col = st.selectbox("Select numeric column", numeric_cols)
                    selected_cols = [cat_col, num_col] if cat_col != "None" else [num_col]
                else:
                    num_col = st.selectbox("Select numeric column", numeric_cols)
                    selected_cols = [num_col]

            elif viz_type == "Density Plot":
                col = st.selectbox("Select numeric column for density plot", numeric_cols)
                selected_cols = [col]

            elif viz_type == "Bar Chart":
                col = st.selectbox("Select categorical or numeric column", obj_cols + numeric_cols)
                selected_cols = [col]

            elif viz_type == "Pie Chart":
                col = st.selectbox("Select categorical column", obj_cols)
                selected_cols = [col]

            elif viz_type == "Violin Plot":
                if use_multi:
                    x_col = st.selectbox("Select categorical column", obj_cols)
                    y_col = st.selectbox("Select numeric column", numeric_cols)
                    selected_cols = [x_col, y_col]
                else:
                    y_col = st.selectbox("Select numeric column", numeric_cols)
                    selected_cols = [y_col]

            elif viz_type == "Scatter Plot":
                if use_multi:
                    x_col = st.selectbox("Select X numeric column", numeric_cols)
                    y_col = st.selectbox("Select Y numeric column", numeric_cols)
                    selected_cols = [x_col, y_col]
                else:
                    col = st.selectbox("Select single numeric column", numeric_cols)
                    selected_cols = [col]

            elif viz_type == "Line Plot":
                if use_multi:
                    x_col = st.selectbox("Select X numeric column", numeric_cols)
                    y_col = st.selectbox("Select Y numeric column", numeric_cols)
                    selected_cols = [x_col, y_col]
                else:
                    col = st.selectbox("Select single numeric column", numeric_cols)
                    selected_cols = [col]

            elif viz_type == "Heatmap":
                cols = st.multiselect("Select numeric columns for heatmap", numeric_cols, default=numeric_cols[:5])
                selected_cols = cols

            elif viz_type == "Pair Plot":
                cols = st.multiselect("Select numeric columns for pair plot", numeric_cols, default=numeric_cols[:3])
                selected_cols = cols

            elif viz_type == "3D Scatter":
                if use_multi:
                    x_col = st.selectbox("Select X numeric column", numeric_cols)
                    y_col = st.selectbox("Select Y numeric column", numeric_cols)
                    z_col = st.selectbox("Select Z numeric column", numeric_cols)
                    selected_cols = [x_col, y_col, z_col]
                else:
                    col = st.selectbox("Select single numeric column", numeric_cols)
                    selected_cols = [col]

            # --- Render the visualization ---
            if not selected_cols or any(c == "None" for c in selected_cols):
                st.warning("⚠️ Please select valid column(s) to visualize.")
            else:
                with st.spinner("Generating visualization..."):
                    if viz_type == "Histogram":
                        fig, ax = plt.subplots()
                        sns.histplot(df[selected_cols[0]], kde=True, ax=ax)
                        st.pyplot(fig)

                    elif viz_type == "Box Plot":
                        if len(selected_cols) == 2:
                            fig = px.box(df, x=selected_cols[0], y=selected_cols[1])
                        else:
                            fig = px.box(df, y=selected_cols[0])
                        st.plotly_chart(fig)

                    elif viz_type == "Density Plot":
                        fig, ax = plt.subplots()
                        sns.kdeplot(df[selected_cols[0]], fill=True, ax=ax)
                        ax.set_title(f"Density Plot of {selected_cols[0]}")
                        st.pyplot(fig)

                    elif viz_type == "Bar Chart":
                        counts = df[selected_cols[0]].value_counts().reset_index()
                        counts.columns = ['Category', 'Count']
                        fig = px.bar(counts, x='Category', y='Count', title=f"Bar Chart of {selected_cols[0]}")
                        st.plotly_chart(fig)

                    elif viz_type == "Pie Chart":
                        counts = df[selected_cols[0]].value_counts()
                        fig = px.pie(values=counts.values, names=counts.index)
                        st.plotly_chart(fig)

                    elif viz_type == "Violin Plot":
                        if len(selected_cols) == 2:
                            fig = px.violin(df, x=selected_cols[0], y=selected_cols[1])
                        else:
                            fig = px.violin(df, y=selected_cols[0])
                        st.plotly_chart(fig)

                    elif viz_type == "Scatter Plot":
                        if len(selected_cols) == 2:
                            fig = px.scatter(df, x=selected_cols[0], y=selected_cols[1])
                        else:
                            fig = px.scatter(y=df[selected_cols[0]])
                        st.plotly_chart(fig)

                    elif viz_type == "Line Plot":
                        if len(selected_cols) == 2:
                            fig = px.line(df, x=selected_cols[0], y=selected_cols[1])
                        else:
                            fig = px.line(y=df[selected_cols[0]])
                        st.plotly_chart(fig)

                    elif viz_type == "Heatmap":
                        if len(selected_cols) >= 2:
                            corr = df[selected_cols].corr()
                            fig, ax = plt.subplots()
                            sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
                            st.pyplot(fig)
                        else:
                            st.warning("⚠️ Select at least 2 numeric columns for heatmap.")

                    elif viz_type == "Pair Plot":
                        if len(selected_cols) >= 2:
                            fig = sns.pairplot(df[selected_cols])
                            st.pyplot(fig)
                        else:
                            st.warning("⚠️ Select at least 2 numeric columns for pair plot.")

                    elif viz_type == "3D Scatter":
                        if len(selected_cols) == 3:
                            fig = px.scatter_3d(df, x=selected_cols[0], y=selected_cols[1], z=selected_cols[2])
                            st.plotly_chart(fig)
                        else:
                            st.warning("⚠️ For 3D Scatter, please select exactly 3 numeric columns.")

        except Exception as e:
            st.error(f"⚠️ An error occurred while generating the plot: {e}")



#         # Step 6: Train model button
#         if st.button("🚀 Train Model"):
#             try:
#                 if task_type == "unsupervised":
#                     X = pd.get_dummies(df)
#                     model = get_models("unsupervised")["KMeans"]
#                     model.set_params(n_clusters=n_clusters, random_state=42)
#                     model.fit(X)

#                     st.success(f"✅ KMeans clustering completed with {n_clusters} clusters.")
#                     cluster_centers = pd.DataFrame(model.cluster_centers_, columns=X.columns)
#                     st.write("🔢 Cluster Centers:")
#                     st.dataframe(cluster_centers)

#                     save_model(model, X.columns.tolist())
#                     st.info("💾 Unsupervised model saved.")

#                 else:
#                     (X_train, X_test, y_train, y_test), feature_columns = prepare_data(df, target_column)

#                     if mode == "Auto-select best model":
#                         with st.spinner("Training and evaluating all models..."):
#                             best_score = -float('inf')
#                             best_model = None
#                             best_model_name = ""
#                             results = []

#                             for model_name, model in get_models(task_type).items():
#                                 trained_model = train_single_model(model, X_train, y_train)
#                                 score = evaluate_model(trained_model, X_test, y_test, metric_func)

#                                 formatted_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
#                                 results.append({'Model': model_name, 'Score': score, 'Formatted Score': formatted_score})

#                                 if score > best_score:
#                                     best_score = score
#                                     best_model = trained_model
#                                     best_model_name = model_name

#                             save_model(best_model, feature_columns)
#                             st.success(f"🏆 Best Model: **{best_model_name}**")
#                             st.dataframe(pd.DataFrame(results).sort_values(by='Score', ascending=False)[['Model', 'Formatted Score']], use_container_width=True)

#                     else:
#                         trained_model = train_single_model(selected_model, X_train, y_train)
#                         score = evaluate_model(trained_model, X_test, y_test, metric_func)

#                         percent_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
#                         st.success(f"✅ {model_name} achieved a **{metric_name}**: `{percent_score}`")

#                         # Add explanations
#                         if task_type == "classification":
#                             explanations = {
#                                 "accuracy": f"📘 Accuracy means the model correctly predicted {percent_score} of the test data.",
#                                 "precision": f"📘 Precision means when the model predicts positive, it is correct {percent_score}.",
#                                 "recall": f"📘 Recall means the model detected {percent_score} of all actual positives.",
#                                 "f1_score": f"📘 F1 Score is the harmonic mean of precision and recall: `{percent_score}`."
#                             }
#                             st.info(explanations.get(metric_name, ""))
#                         elif task_type == "regression":
#                             st.info(f"📘 This score indicates how well the model predicts numerical values.")

#                         save_model(trained_model, feature_columns)
#                         st.info("💾 Model saved successfully and ready for prediction.")

#             except Exception as e:
#                 st.error(f"❌ An error occurred during training: {e}")

#         # Step 7: Predict on new data
#         st.markdown("---")
#         st.subheader("📡 Predict using saved model")
#         new_data_file = st.file_uploader("Upload new data for prediction (without target column)", type=["csv"], key="predict")

#         if new_data_file:
#             new_df = pd.read_csv(new_data_file)
#             try:
#                 loaded_model, feature_columns = load_model()

#                 # Validate input columns before prediction
#                 missing_cols = [col for col in feature_columns if col not in new_df.columns]
#                 if missing_cols:
#                     st.error(f"❌ Input data missing columns required for prediction: {missing_cols}")
#                 else:
#                     predictions = predict_new_data(loaded_model, feature_columns, new_df)
#                     st.write("### 🔮 Predictions")
#                     st.dataframe(pd.DataFrame(predictions, columns=["Prediction"]))

#             except Exception as e:
#                 st.error(f"❌ Error during prediction: {e}")




# # Step 6: Train model button
# if st.button("🚀 Train Model"):
#     try:
#         if task_type == "unsupervised":
#             X = pd.get_dummies(df)
#             model = get_models("unsupervised")["KMeans"]
#             model.set_params(n_clusters=n_clusters, random_state=42)
            
#             with st.spinner("Training KMeans model..."):
#                 start_time = time.time()
#                 model.fit(X)
#                 training_time = time.time() - start_time

#             st.success(f"✅ KMeans clustering completed with {n_clusters} clusters in {training_time:.2f} seconds.")
#             cluster_centers = pd.DataFrame(model.cluster_centers_, columns=X.columns)
#             st.write("🔢 Cluster Centers:")
#             st.dataframe(cluster_centers)

#             save_model(model, X.columns.tolist())
#             st.info("💾 Unsupervised model saved.")

#         else:
#             (X_train, X_test, y_train, y_test), feature_columns = prepare_data(df, target_column)
            
#             # إضافة خيار التدريب السريع
#             col1, col2 = st.columns(2)
#             with col1:
#                 fast_training = st.checkbox("⚡ Fast Training (Quick models only)", value=True, key="fast_train")
#             with col2:
#                 if st.button("🔄 Reset", key="reset_training"):
#                     st.rerun()

#             if mode == "Auto-select best model":
#                 # اختيار النماذج حسب نوع التدريب
#                 if fast_training:
#                     all_models = get_fast_models(task_type)
#                     st.info("⚡ Using fast models for quick training...")
#                 else:
#                     all_models = get_models(task_type)
#                     st.warning("🐌 Using all models - this may take several minutes...")
                
#                 total_models = len(all_models)
#                 st.info(f"🔄 Training {total_models} models to find the best one...")
                
#                 # Create containers for progress
#                 progress_container = st.container()
#                 with progress_container:
#                     progress_bar = st.progress(0)
#                     status_text = st.empty()
#                     time_text = st.empty()
                
#                 best_score = -float('inf')
#                 best_model = None
#                 best_model_name = ""
#                 results = []
#                 total_start_time = time.time()

#                 for idx, (model_name, model) in enumerate(all_models.items()):
#                     # Update progress
#                     progress = (idx + 1) / total_models
#                     progress_bar.progress(progress)
#                     status_text.text(f"🔄 Training {model_name}... ({idx + 1}/{total_models})")
                    
#                     model_start_time = time.time()
                    
#                     try:
#                         # تدريب النموذج مع قياس الوقت
#                         trained_model = train_single_model(model, X_train, y_train)
#                         score = evaluate_model(trained_model, X_test, y_test, metric_func)
                        
#                         model_time = time.time() - model_start_time
#                         formatted_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
                        
#                         results.append({
#                             'Model': model_name, 
#                             'Score': score, 
#                             'Formatted Score': formatted_score,
#                             'Training Time (s)': f"{model_time:.2f}"
#                         })

#                         if score > best_score:
#                             best_score = score
#                             best_model = trained_model
#                             best_model_name = model_name
                        
#                         # Update time info
#                         elapsed_time = time.time() - total_start_time
#                         time_text.text(f"⏱️ {model_name} completed in {model_time:.2f}s | Total elapsed: {elapsed_time:.2f}s")
                        
#                     except Exception as model_error:
#                         model_time = time.time() - model_start_time
#                         st.warning(f"⚠️ {model_name} failed after {model_time:.2f}s: {str(model_error)}")
#                         results.append({
#                             'Model': model_name, 
#                             'Score': -float('inf'), 
#                             'Formatted Score': 'Failed',
#                             'Training Time (s)': f"{model_time:.2f}"
#                         })

#                 # Clear progress indicators
#                 progress_container.empty()
                
#                 total_time = time.time() - total_start_time
                
#                 if best_model is not None:
#                     save_model(best_model, feature_columns)
                    
#                     # Success message with timing
#                     best_score_formatted = f'{best_score * 100:.2f}%' if 0 <= best_score <= 1 else f'{best_score:.4f}'
#                     st.success(f"🏆 Best Model: **{best_model_name}** | Score: **{best_score_formatted}** | Total Time: **{total_time:.2f}s**")
                    
#                     # Show results table
#                     results_df = pd.DataFrame(results).sort_values(by='Score', ascending=False)
#                     st.write("📊 **All Models Results:**")
#                     st.dataframe(results_df[['Model', 'Formatted Score', 'Training Time (s)']], use_container_width=True)
#                 else:
#                     st.error("❌ All models failed to train. Please check your data.")

#             else:
#                 # Single model training with timing
#                 start_time = time.time()
#                 with st.spinner(f"Training {model_name}..."):
#                     trained_model = train_single_model(selected_model, X_train, y_train)
#                     score = evaluate_model(trained_model, X_test, y_test, metric_func)
                
#                 training_time = time.time() - start_time
#                 percent_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
                
#                 st.success(f"✅ {model_name} achieved **{metric_name}**: `{percent_score}` in **{training_time:.2f} seconds**")

#                 # Add explanations
#                 if task_type == "classification":
#                     explanations = {
#                         "accuracy": f"📘 Accuracy means the model correctly predicted {percent_score} of the test data.",
#                         "precision": f"📘 Precision means when the model predicts positive, it is correct {percent_score}.",
#                         "recall": f"📘 Recall means the model detected {percent_score} of all actual positives.",
#                         "f1_score": f"📘 F1 Score is the harmonic mean of precision and recall: `{percent_score}`."
#                     }
#                     st.info(explanations.get(metric_name, ""))
#                 elif task_type == "regression":
#                     st.info(f"📘 This score indicates how well the model predicts numerical values.")

#                 save_model(trained_model, feature_columns)
#                 st.info("💾 Model saved successfully and ready for prediction.")

#     except Exception as e:
#         st.error(f"❌ An error occurred during training: {e}")
#         st.error("Please check your data and try again.")
#         # إضافة معلومات debug
#         with st.expander("🔍 Debug Information"):
#             st.write(f"Error type: {type(e).__name__}")
#             st.write(f"Error details: {str(e)}")





    with tab4:
        st.header("🧠 Model Training")

        # Step 1: Check if data exists
        if "df" not in st.session_state or st.session_state.df.empty:
            st.warning("⚠️ Please upload and preprocess data first.")
            st.stop()

        df = st.session_state.df.copy()

        # Step 2: Choose model type
        st.subheader("🔧 Select Model Type")
        model_type_options = ["Auto-detect", "Classification", "Regression", "Unsupervised"]
        selected_model_type = st.selectbox("Choose the type of problem", model_type_options)

        # Step 3: Select target column if needed & detect task
        target_column = None
        task_type = None

        if selected_model_type == "Unsupervised":
            task_type = "unsupervised"
            st.info("📘 Unsupervised mode does not require a target column.")
            n_clusters = st.slider("🧮 Select number of clusters", 2, 10, 3)
        else:
            target_column = st.selectbox("🎯 Select the target column", df.columns)
            if selected_model_type == "Auto-detect":
                task_type = detect_task_type(df, target_column)
                st.info(f"📌 Auto-detected task type: **{task_type.upper()}**")
            else:
                task_type = selected_model_type.lower()

        if not task_type:
            st.warning("⚠️ Unable to determine task type. Please check the target column.")
            st.stop()

        # Step 4: Choose training mode
        mode = st.radio("⚙️ Choose training mode:", ["Auto-select best model", "I choose the model"])

        selected_model = None
        if mode == "I choose the model" and task_type != "unsupervised":
            models = get_models(task_type)
            model_name = st.selectbox("🤖 Select a model", list(models.keys()))
            selected_model = models[model_name]

        # Step 5: Choose evaluation metric (skip unsupervised)
        if task_type in ["classification", "regression"]:
            metrics = get_metrics(task_type)
            metric_name = st.selectbox("📏 Select a metric for evaluation", list(metrics.keys()))
            metric_func = metrics[metric_name]
        else:
            metric_name = None
            metric_func = None
            st.info("📘 Unsupervised learning doesn't use traditional evaluation metrics.")

        # Step 6: Train model button
        if st.button("🚀 Train Model"):
            try:
                if task_type == "unsupervised":
                    X = pd.get_dummies(df)
                    model = get_models("unsupervised")["KMeans"]
                    model.set_params(n_clusters=n_clusters, random_state=42)
                    model.fit(X)

                    st.success(f"✅ KMeans clustering completed with {n_clusters} clusters.")
                    cluster_centers = pd.DataFrame(model.cluster_centers_, columns=X.columns)
                    st.write("🔢 Cluster Centers:")
                    st.dataframe(cluster_centers)

                    save_model(model, X.columns.tolist())
                    st.info("💾 Unsupervised model saved.")

                else:
                    (X_train, X_test, y_train, y_test), feature_columns = prepare_data(df, target_column)

                    if mode == "Auto-select best model":
                        with st.spinner("Training and evaluating all models..."):
                            best_score = -float('inf')
                            best_model = None
                            best_model_name = ""
                            results = []

                            for model_name, model in get_models(task_type).items():
                                trained_model = train_single_model(model, X_train, y_train)
                                score = evaluate_model(trained_model, X_test, y_test, metric_func)

                                formatted_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
                                results.append({'Model': model_name, 'Score': score, 'Formatted Score': formatted_score})

                                if score > best_score:
                                    best_score = score
                                    best_model = trained_model
                                    best_model_name = model_name

                            save_model(best_model, feature_columns)
                            st.success(f"🏆 Best Model: **{best_model_name}**")
                            st.dataframe(pd.DataFrame(results).sort_values(by='Score', ascending=False)[['Model', 'Formatted Score']], use_container_width=True)

                    else:
                        trained_model = train_single_model(selected_model, X_train, y_train)
                        score = evaluate_model(trained_model, X_test, y_test, metric_func)

                        percent_score = f"{score * 100:.2f}%" if 0 <= score <= 1 else f"{score:.4f}"
                        st.success(f"✅ {model_name} achieved a **{metric_name}**: `{percent_score}`")

                        # Add explanations
                        if task_type == "classification":
                            explanations = {
                                "accuracy": f"📘 Accuracy means the model correctly predicted {percent_score} of the test data.",
                                "precision": f"📘 Precision means when the model predicts positive, it is correct {percent_score}.",
                                "recall": f"📘 Recall means the model detected {percent_score} of all actual positives.",
                                "f1_score": f"📘 F1 Score is the harmonic mean of precision and recall: `{percent_score}`."
                            }
                            st.info(explanations.get(metric_name, ""))
                        elif task_type == "regression":
                            st.info(f"📘 This score indicates how well the model predicts numerical values.")

                        save_model(trained_model, feature_columns)
                        st.info("💾 Model saved successfully and ready for prediction.")

            except Exception as e:
                st.error(f"❌ An error occurred during training: {e}")

        # Step 7: Predict on new data
        st.markdown("---")
        st.subheader("📡 Predict using saved model")
        new_data_file = st.file_uploader("Upload new data for prediction (without target column)", type=["csv"], key="predict")

        if new_data_file:
            new_df = pd.read_csv(new_data_file)
            try:
                loaded_model, feature_columns = load_model()

                # Validate input columns before prediction
                missing_cols = [col for col in feature_columns if col not in new_df.columns]
                if missing_cols:
                    st.error(f"❌ Input data missing columns required for prediction: {missing_cols}")
                else:
                    predictions = predict_new_data(loaded_model, feature_columns, new_df)
                    st.write("### 🔮 Predictions")
                    st.dataframe(pd.DataFrame(predictions, columns=["Prediction"]))

            except Exception as e:
                st.error(f"❌ Error during prediction: {e}")
