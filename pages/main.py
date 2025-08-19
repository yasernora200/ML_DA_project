import streamlit as st
import time

# إعداد الصفحة
st.set_page_config(
    page_title="AI Data Analytics", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# إخفاء عناصر Streamlit الافتراضية
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.stApp {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    font-family: 'Arial', sans-serif;
}

.main-container {
    text-align: center;
    padding: 5rem 2rem;
    color: white;
}

.title {
    font-size: 4rem;
    font-weight: bold;
    margin-bottom: 1rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    animation: fadeInDown 1s ease-out;
}

.subtitle {
    font-size: 1.5rem;
    margin-bottom: 3rem;
    opacity: 0.9;
    animation: fadeInUp 1s ease-out 0.3s both;
}

.feature-container {
    display: flex;
    justify-content: center;
    gap: 3rem;
    margin: 3rem 0;
    flex-wrap: wrap;
}

.feature-box {
    background: rgba(255,255,255,0.1);
    padding: 2rem;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2);
    min-width: 180px;
    cursor: pointer;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    animation: fadeInUp 1s ease-out 0.6s both;
}

.feature-box:hover {
    transform: translateY(-10px) scale(1.05);
    background: rgba(255,255,255,0.2);
    box-shadow: 0 15px 30px rgba(0,0,0,0.3);
}

.feature-box:before {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
    transition: left 0.5s;
}

.feature-box:hover:before {
    left: 100%;
}

.feature-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    transition: transform 0.3s ease;
}

.feature-box:hover .feature-icon {
    transform: rotateY(360deg);
}

.feature-text {
    font-size: 1.1rem;
    font-weight: 500;
}

.feature-description {
    font-size: 0.9rem;
    opacity: 0.8;
    margin-top: 0.5rem;
    display: none;
}

.feature-box:hover .feature-description {
    display: block;
    animation: fadeIn 0.3s ease-in;
}

@keyframes fadeInDown {
    from {
        opacity: 0;
        transform: translateY(-30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

.pulse {
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

.loading-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 1rem;
    margin-top: 2rem;
}

.loading-spinner {
    width: 40px;
    height: 40px;
    border: 4px solid rgba(255,255,255,0.3);
    border-top: 4px solid white;
    border-radius: 50%;
    animation: spin 1s linear infinite;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
</style>
"""

st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# معالجة حالة التحميل
if 'loading' not in st.session_state:
    st.session_state.loading = False

# العنوان الرئيسي
st.markdown('<div class="main-container">', unsafe_allow_html=True)
st.markdown('<h1 class="title">🤖 AI Data Analytics</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Transform your data into actionable insights with AI</p>', unsafe_allow_html=True)

# المميزات التفاعلية
st.markdown("""
<div class="feature-container">
    <div class="feature-box">
        <div class="feature-icon">📊</div>
        <div class="feature-text">Advanced Analytics</div>
        <div class="feature-description">Powerful statistical analysis and data mining capabilities</div>
    </div>
    <div class="feature-box">
        <div class="feature-icon">🤖</div>
        <div class="feature-text">AI-Powered Insights</div>
        <div class="feature-description">Machine learning algorithms for predictive analytics</div>
    </div>
    <div class="feature-box">
        <div class="feature-icon">📈</div>
        <div class="feature-text">Real-time Dashboards</div>
        <div class="feature-description">Interactive visualizations and live data monitoring</div>
    </div>
</div>
""", unsafe_allow_html=True)

# عرض حالة التحميل أو الزر
if st.session_state.loading:
    st.markdown("""
    <div class="loading-container">
        <div class="loading-spinner"></div>
        <p style="color: white; font-size: 1.1rem;">Loading Analytics Dashboard...</p>
    </div>
    """, unsafe_allow_html=True)
    
    # محاكاة التحميل
    time.sleep(2)
    st.session_state.loading = False
    
    # محاولة التنقل بطرق مختلفة
    try:
        # الطريقة الأولى
        st.switch_page("pages/nora.py")
    except:
        try:
            # الطريقة الثانية
            st.switch_page("nora.py")
        except:
            try:
                # الطريقة الثالثة
                st.switch_page("nora")
            except:
                # إذا فشلت كل الطرق
                st.error("⚠️ لم يتم العثور على ملف nora.py. تأكد من وجود الملف في مجلد pages/")
                st.info("📁 تأكد من أن ملف nora.py موجود في المسار: pages/nora.py")
                st.session_state.loading = False
                st.rerun()

else:
    # الزر
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.markdown("""
        <style>
        .stButton > button {
            background: linear-gradient(45deg, #4ECDC4, #44A08D) !important;
            color: white !important;
            padding: 1rem 3rem !important;
            font-size: 1.3rem !important;
            font-weight: bold !important;
            border: none !important;
            border-radius: 50px !important;
            width: 100% !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2) !important;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 25px rgba(0,0,0,0.3) !important;
            background: linear-gradient(45deg, #44A08D, #4ECDC4) !important;
        }
        
        .stButton > button:active {
            transform: translateY(0px) !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Enter Analytics Dashboard", key="main_button"):
            
            st.switch_page("nora")


# رسالة تعليمات
st.markdown("""
<div style="margin-top: 3rem; padding: 1rem; background: rgba(255,255,255,0.1); border-radius: 10px; backdrop-filter: blur(5px);">
    <p style="color: white; font-size: 0.9rem; margin: 0;">
        💡 <strong>تعليمات:</strong> تأكد من وجود ملف <code>nora.py</code> في مجلد <code>pages/</code>
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# JavaScript لإضافة تفاعلية إضافية للكروت
st.markdown("""
<script>
document.addEventListener('DOMContentLoaded', function() {
    const featureBoxes = document.querySelectorAll('.feature-box');
    
    featureBoxes.forEach(box => {
        box.addEventListener('click', function() {
            // إضافة تأثير النقر
            this.style.transform = 'scale(0.95)';
            setTimeout(() => {
                this.style.transform = 'translateY(-10px) scale(1.05)';
            }, 100);
        });
    });
});
</script>
""", unsafe_allow_html=True)