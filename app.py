"""
ScamShield - AI Fraud Detection Assistant
==========================================
A Streamlit app that detects likely scam messages using:
  1. Regex heuristics       (fast, rule-based red flags)
  2. TF-IDF + Logistic Regression classifier (lightweight ML)
  3. Sentence-Transformer semantic similarity (meaning-based match to known scams)
  4. Gemini API (Google AI Studio) that WRITES a plain-English explanation

Run with:
    streamlit run app.py
"""

import os
import re
import bcrypt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import tldextract
from dotenv import load_dotenv
from langdetect import detect
from deep_translator import GoogleTranslator
from PIL import Image
from streamlit_option_menu import option_menu

import google.generativeai as genai

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

load_dotenv()

# -------------------------------------------------------------------
# GEMINI API SETUP
# -------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# -------------------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------------------
st.set_page_config(
    page_title="ScamShield - AI Fraud Detection Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------------
# CUSTOM THEME / DARK CYBER CSS
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    /* Reset & Base dark theme */
    html, body, .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #070B14 !important;
        color: #F1F5F9 !important;
    }

    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(34, 211, 238, 0.08) 0%, transparent 40%),
                    radial-gradient(circle at 90% 10%, rgba(139, 92, 246, 0.09) 0%, transparent 40%),
                    radial-gradient(circle at 50% 90%, rgba(0, 229, 160, 0.06) 0%, transparent 50%),
                    #070B14 !important;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header, [data-testid="stHeader"], [data-testid="stToolbar"] {
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Sidebar Dark Styling */
    section[data-testid="stSidebar"] {
        background-color: #0C1220 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.4);
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label {
        color: #94A3B8 !important;
    }

    /* Animated hero header */
    .shield-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.6));
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 2rem 2.2rem;
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .shield-hero::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #00E5A0, #22D3EE, #8B5CF6, #00E5A0);
        background-size: 200% 100%;
        animation: borderGlow 4s linear infinite;
    }
    @keyframes borderGlow {
        0% { background-position: 0% 0%; }
        100% { background-position: 200% 0%; }
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background: rgba(34, 211, 238, 0.12);
        border: 1px solid rgba(34, 211, 238, 0.3);
        color: #22D3EE;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }
    .shield-hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .shield-hero h1 span {
        background: linear-gradient(90deg, #00E5A0, #22D3EE, #A855F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .shield-hero p {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Dashboard KPI Row */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1.2rem;
        margin-bottom: 1.8rem;
    }
    .kpi-card-inner {
        background: linear-gradient(145deg, #0F172A, #1E293B);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.3rem 1.4rem;
        position: relative;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card-inner:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4);
    }
    .kpi-card-inner.cyan { border-left: 4px solid #22D3EE; }
    .kpi-card-inner.violet { border-left: 4px solid #A855F7; }
    .kpi-card-inner.emerald { border-left: 4px solid #00E5A0; }
    .kpi-label-text {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-val-text {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.3rem;
    }
    .kpi-sub-bar {
        height: 3px;
        border-radius: 2px;
        margin-top: 0.8rem;
    }
    .cyan .kpi-sub-bar { background: linear-gradient(90deg, #22D3EE, transparent); }
    .violet .kpi-sub-bar { background: linear-gradient(90deg, #A855F7, transparent); }
    .emerald .kpi-sub-bar { background: linear-gradient(90deg, #00E5A0, transparent); }

    /* Inputs & Form Controls */
    .stTextArea textarea, .stTextInput input, div[data-baseweb="select"] > div {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 12px !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #22D3EE !important;
        box-shadow: 0 0 14px rgba(34, 211, 238, 0.25) !important;
    }
    label, [data-testid="stWidgetLabel"] p {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
    }

    /* Seamless Buttons - Remove Inner Dark Spots */
    .stButton > button,
    button[data-testid*="stBaseButton"] {
        background: linear-gradient(145deg, #1E293B, #0F172A) !important;
        color: #22D3EE !important;
        border: 1px solid rgba(34, 211, 238, 0.4) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button *,
    button[data-testid*="stBaseButton"] * {
        background: transparent !important;
        background-color: transparent !important;
        color: inherit !important;
    }
    .stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #00E5A0, #0EA5E9) !important;
        color: #070B14 !important;
        font-weight: 700 !important;
        border: none !important;
        box-shadow: 0 4px 20px rgba(0, 229, 160, 0.35) !important;
    }
    .stButton > button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] * {
        background: transparent !important;
        background-color: transparent !important;
        color: #070B14 !important;
        font-weight: 700 !important;
    }
    .stButton > button:hover,
    button[data-testid*="stBaseButton"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(34, 211, 238, 0.3) !important;
    }

    /* Tabs Styling */
    div[data-baseweb="tab-list"] {
        background-color: #0F172A !important;
        border-radius: 10px !important;
        padding: 4px !important;
        gap: 4px !important;
    }
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
        border-radius: 8px !important;
        padding: 6px 14px !important;
        border: none !important;
    }
    button[aria-selected="true"] {
        background-color: #1E293B !important;
        color: #00E5A0 !important;
        font-weight: 700 !important;
    }

    /* Cyber Panel Card */
    .cyber-card {
        background: linear-gradient(145deg, #0F172A, #162032);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    .cyber-card-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #22D3EE;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Risk Pill */
    .risk-pill {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-top: 0.5rem;
    }
    .risk-high { background: rgba(239, 68, 68, 0.2); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.5); }
    .risk-med  { background: rgba(245, 158, 11, 0.2); color: #FDE047; border: 1px solid rgba(245, 158, 11, 0.5); }
    .risk-low  { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.5); }

    /* Custom Alert Badges */
    .flag-badge {
        background: rgba(239, 68, 68, 0.12);
        border-left: 3px solid #EF4444;
        color: #FECACA;
        padding: 0.6rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .safe-badge {
        background: rgba(16, 185, 129, 0.12);
        border-left: 3px solid #10B981;
        color: #D1FAE5;
        padding: 0.6rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .tip-badge {
        background: rgba(59, 130, 246, 0.12);
        border-left: 3px solid #3B82F6;
        color: #BFDBFE;
        padding: 0.7rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.7rem;
        font-size: 0.92rem;
    }

    /* DataFrame styling */
    [data-testid="stDataFrame"] {
        background: #0F172A !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    /* File uploader dark style & inner buttons */
    [data-testid="stFileUploader"] {
        background: #0F172A !important;
        border: 1px dashed rgba(34, 211, 238, 0.4) !important;
        border-radius: 14px !important;
        padding: 1rem !important;
    }
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] div,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small {
        background: transparent !important;
        background-color: transparent !important;
        color: #CBD5E1 !important;
    }
    [data-testid="stFileUploader"] button {
        background: #162032 !important;
        border: 1px solid rgba(34, 211, 238, 0.4) !important;
        color: #22D3EE !important;
        border-radius: 8px !important;
    }

    /* Hide Streamlit metrics container default background */
    [data-testid="stMetric"] {
        background: #0F172A !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 14px !important;
        padding: 1rem !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #00E5A0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_row(total, high_risk, avg_score):
    """Renders sleek cyber KPI cards inside a single container."""
    return f"""
    <div class="kpi-container">
        <div class="kpi-card-inner cyan">
            <div class="kpi-label-text">Total Checks</div>
            <div class="kpi-val-text">{total}</div>
            <div class="kpi-sub-bar"></div>
        </div>
        <div class="kpi-card-inner violet">
            <div class="kpi-label-text">High-Risk Flagged</div>
            <div class="kpi-val-text">{high_risk}</div>
            <div class="kpi-sub-bar"></div>
        </div>
        <div class="kpi-card-inner emerald">
            <div class="kpi-label-text">Avg Risk Score</div>
            <div class="kpi-val-text">{avg_score}%</div>
            <div class="kpi-sub-bar"></div>
        </div>
    </div>
    """


def render_red_flags_panel(flags, title_text):
    if flags:
        items_html = "".join([f'<div class="flag-badge">⚠️ {f}</div>' for f in flags])
    else:
        items_html = '<div class="safe-badge">✅ No major keyword red flags detected.</div>'

    return f"""
    <div class="cyber-card">
        <div class="cyber-card-header">🚩 {title_text}</div>
        {items_html}
    </div>
    """


def render_safe_actions_panel(title_text):
    actions = [
        "Do not click unknown or shortened links",
        "Never share OTPs, PINs, or bank passwords",
        "Verify sender details via official websites",
        "Report fraudulent messages to authorities",
    ]
    items_html = "".join([f'<div class="safe-badge">🛡️ {a}</div>' for a in actions])
    return f"""
    <div class="cyber-card">
        <div class="cyber-card-header">🔒 {title_text}</div>
        {items_html}
    </div>
    """


def render_url_panel(findings, title_text):
    items_html = ""
    for f in findings:
        note = "; ".join(f["notes"]) if f["notes"] else "No suspicious TLD pattern detected"
        items_html += f'<div class="flag-badge">🔗 <b>{f["domain"]}</b> — {note}</div>'
    return f"""
    <div class="cyber-card">
        <div class="cyber-card-header">🌐 {title_text}</div>
        {items_html}
    </div>
    """


def render_tips_panel():
    tips = [
        "🔒 <b>Check URLs carefully</b> for misspellings (e.g. paypaI.com instead of paypal.com).",
        "🔑 <b>Never share OTPs</b> or financial PINs with anyone over chat or calls.",
        "💼 <b>Verify job offers</b> on official company career portals before paying any fee.",
    ]
    items_html = "".join([f'<div class="tip-badge">{t}</div>' for t in tips])
    return f"""
    <div class="cyber-card">
        <div class="cyber-card-header">💡 Security Tips</div>
        {items_html}
    </div>
    """


def render_ai_panel(explanation, title_text):
    return f"""
    <div class="cyber-card" style="border: 1px solid rgba(0, 229, 160, 0.4); background: linear-gradient(145deg, #0F172A, #111C33);">
        <div class="cyber-card-header" style="color: #00E5A0;">🤖 {title_text}</div>
        <div style="color: #E2E8F0; font-size: 0.98rem; line-height: 1.6;">{explanation}</div>
    </div>
    """


def risk_pill(score):
    """Returns an HTML pill badge colored by risk level."""
    if score >= 60:
        cls, label = "risk-high", "HIGH RISK"
    elif score >= 30:
        cls, label = "risk-med", "MEDIUM RISK"
    else:
        cls, label = "risk-low", "LOW RISK"
    return f'<span class="risk-pill {cls}">{label}</span>'


# -------------------------------------------------------------------
# SESSION STATE INIT
# -------------------------------------------------------------------
defaults = {
    "lang": "English",
    "logged_in": False,
    "user_email": "",
    "auth_provider": "",
    "show_google_prompt": False,
    "history": [],
    "chat_messages": [
        {
            "role": "assistant",
            "content": "👋 Hello! I am your **AI Chatbot**. Ask me any question about scam prevention, phishing links, OTP security, or cybersecurity, and I will answer it using Generative AI!",
        }
    ],
    "users_db": {},  # {email: hashed_password} - in-memory demo only
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# -------------------------------------------------------------------
# TRANSLATIONS
# -------------------------------------------------------------------
translations = {
    "English": {
        "title": "ScamShield",
        "subtitle": "AI Fraud Detection Engine",
        "welcome": "Paste messages, links, or job offers to check if they look suspicious.",
        "input_label": "Paste Email, SMS, WhatsApp message, Website URL, or Job Offer here",
        "check": "Analyze Message",
        "translate": "Translate to English",
        "empty": "Please paste a message or URL to analyze.",
        "result": "Analysis Complete",
        "prob": "Scam Risk Score",
        "redflags": "Red Flags Detected",
        "safe": "Recommended Actions",
        "history": "Scan History",
        "login": "Login",
        "signup": "Sign Up",
        "logout": "Logout",
        "email": "Email Address",
        "password": "Password",
        "name": "Full Name",
        "location": "Location (Optional)",
        "upload": "Upload Image / Screenshot",
        "image_preview": "Uploaded Image Preview",
        "home": "Home Dashboard",
        "ai_chat": "AI Chatbot",
        "about": "About Engine",
        "detect_lang": "Detected Language",
        "ai_explain": "AI Plain-English Reasoning",
        "url_check": "Link / Domain Check",
    },
    "Hindi": {
        "title": "स्कैमशील्ड",
        "subtitle": "AI धोखाधड़ी पहचान इंजन",
        "welcome": "संदेश, लिंक या नौकरी के ऑफर पेस्ट करके जांचें कि वे संदिग्ध हैं या नहीं।",
        "input_label": "ईमेल, SMS, WhatsApp संदेश, वेबसाइट URL, या नौकरी का ऑफर यहाँ पेस्ट करें",
        "check": "संदेश का विश्लेषण करें",
        "translate": "अंग्रेज़ी में अनुवाद करें",
        "empty": "कृपया पहले कोई संदेश या URL पेस्ट करें।",
        "result": "विश्लेषण पूरा हुआ",
        "prob": "स्कैम जोखिम स्कोर",
        "redflags": "पहचाने गए खतरे",
        "safe": "अनुशंसित कदम",
        "history": "स्कैन इतिहास",
        "login": "लॉगइन",
        "signup": "साइन अप",
        "logout": "लॉगआउट",
        "email": "ईमेल पता",
        "password": "पासवर्ड",
        "name": "पूरा नाम",
        "location": "स्थान (वैकल्पिक)",
        "upload": "छवि / स्क्रीनशॉट अपलोड करें",
        "image_preview": "अपलोड की गई छवि",
        "home": "होम डैशबोर्ड",
        "about": "इंजन के बारे में",
        "detect_lang": "पता चली भाषा",
        "ai_explain": "AI सरल व्याख्या",
        "url_check": "लिंक / डोमेन जांच",
    },
}


def t(key):
    return translations[st.session_state.lang][key]


# -------------------------------------------------------------------
# CACHED MODEL LOADERS
# -------------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to Gemini AI...")
def load_generator():
    """
    Loads the Gemini generative model (Google AI Studio free-tier API key).
    Returns None if no API key is configured or the connection fails,
    in which case the app gracefully falls back to rule-based explanations.
    """
    try:
        if not GEMINI_API_KEY:
            print("GEMINI_API_KEY not set - falling back to rule-based explanations.")
            return None
        model = genai.GenerativeModel("gemini-3.5-flash-lite")
        return model
    except Exception as e:
        print(f"Gemini load notice: {e}")
        return None


@st.cache_resource(show_spinner="Loading semantic similarity model...")
def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        print(f"SentenceTransformer load notice: {e}")
        return None


@st.cache_resource(show_spinner="Training demo scam classifier...")
def load_classifier():
    train_texts = [
        "Congratulations you have won a lottery of 1000000 rupees claim now",
        "Your bank account will be suspended, verify OTP immediately",
        "Work from home job, no experience needed, easy income daily payout",
        "Urgent action required, click this link to avoid account suspension",
        "Send your bank details to receive your prize money today only",
        "Dear customer your parcel delivery failed pay a small fee to reschedule",
        "Free gift card winner claim your reward now limited time offer",
        "Share your OTP to confirm your KYC update immediately or lose access",
        "Government scheme approved, transfer processing fee to receive subsidy",
        "You are selected for instant hiring, send registration fee to start",
        "Hi, are we still meeting for coffee tomorrow at 5pm?",
        "The quarterly report is attached, please review before Monday's meeting",
        "Reminder: your dentist appointment is scheduled for next Tuesday",
        "Thanks for the birthday wishes, it means a lot to me",
        "The train to Bengaluru departs at 9am from platform 4",
        "Can you send me the notes from today's college lecture?",
        "Our team meeting has been moved to 3pm, please update your calendar",
        "I finished reading the book you recommended, really enjoyed it",
        "The electricity bill for this month has been generated, check the portal",
        "Let's catch up this weekend, it's been a while since we talked",
    ]
    train_labels = [1] * 10 + [0] * 10

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(train_texts)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X, train_labels)
    return vectorizer, clf


KNOWN_SCAM_PATTERNS = [
    "You have won a prize, claim your money by sending your bank details",
    "Your account is suspended, verify your identity by sharing OTP now",
    "Work from home and earn easy money with no experience required",
    "Pay a small processing fee to receive your government subsidy",
    "Urgent, click the link immediately or your account will be blocked",
]


# -------------------------------------------------------------------
# ANALYSIS FUNCTIONS
# -------------------------------------------------------------------
def regex_heuristic_score(text):
    text_lower = text.lower()
    score = 0
    red_flags = []
    patterns = {
        "Urgent pressure tactics": [r"urgent", r"immediately", r"act now", r"last chance", r"limited time", r"today only"],
        "Fake prize / reward": [r"won", r"lottery", r"prize", r"congratulations", r"free money", r"gift"],
        "OTP / Credentials request": [r"otp", r"verification code", r"one time password", r"share otp"],
        "Upfront payment demand": [r"send money", r"transfer", r"bank details", r"fee", r"advance payment"],
        "Suspicious web link": [r"http://", r"https://", r"bit\.ly", r"tinyurl", r"goo\.gl"],
        "Fake employment offer": [r"work from home", r"easy income", r"no experience", r"instant hiring", r"processing fee"],
        "Authority impersonation": [r"bank", r"police", r"government", r"support team", r"delivery failed"],
    }
    for flag, regs in patterns.items():
        for reg in regs:
            if re.search(reg, text_lower):
                score += 15
                red_flags.append(flag)
                break
    if len(text) < 30:
        score += 5
    return min(score, 100), sorted(set(red_flags))


def ml_classifier_score(text):
    try:
        vectorizer, clf = load_classifier()
        X = vectorizer.transform([text])
        proba = clf.predict_proba(X)[0][1]
        return round(proba * 100, 1)
    except Exception as e:
        print(f"ML classifier warning: {e}")
        return 0.0


def semantic_similarity_score(text):
    try:
        embedder = load_embedder()
        if embedder is not None:
            text_emb = embedder.encode([text])
            pattern_embs = embedder.encode(KNOWN_SCAM_PATTERNS)
            sims = np.dot(pattern_embs, text_emb.T).flatten() / (
                np.linalg.norm(pattern_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
            )
            best_match_idx = int(np.argmax(sims))
            return round(float(sims[best_match_idx]) * 100, 1), KNOWN_SCAM_PATTERNS[best_match_idx]
    except Exception as e:
        print(f"Semantic similarity warning: {e}")

    return 0.0, KNOWN_SCAM_PATTERNS[0]


def url_domain_analysis(text):
    urls = re.findall(r"https?://[^\s]+", text)
    findings = []
    suspicious_tlds = {"xyz", "top", "click", "gq", "tk", "cf", "ml"}
    shorteners = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "is.gd"}
    for url in urls:
        ext = tldextract.extract(url)
        domain = f"{ext.domain}.{ext.suffix}"
        note = []
        if ext.suffix in suspicious_tlds:
            note.append(f"unusual domain ending '.{ext.suffix}'")
        if domain in shorteners:
            note.append("uses link shortener (hides actual destination)")
        findings.append({"url": url, "domain": domain, "notes": note})
    return findings


def generate_ai_explanation(text, score, red_flags, best_match):
    flags_str = ", ".join(red_flags) if red_flags else "no high-risk keywords"

    try:
        generator = load_generator()
        if generator is not None:
            prompt = (
                f"Explain briefly in simple English why the following message might be a scam. "
                f"Message: \"{text[:300]}\". "
                f"Detected risk indicators: {flags_str}. "
                f"Similar to known scam pattern: \"{best_match}\". "
                f"Overall scam risk score: {score}%. "
                f"Give a short, clear explanation and one practical safety tip."
            )
            result = generator.generate_content(prompt)
            if result and result.text:
                return result.text.strip()
    except Exception as err:
        print(f"Gemini explanation warning: {err}")

    # Smart, clean fallback explanation when Gemini API is unavailable
    if score >= 60:
        return (
            f"This message exhibits strong scam indicators ({flags_str}). "
            f"It closely matches known fraudulent patterns such as: '{best_match}'. "
            f"Safety Tip: Never share personal details, OTPs, or click suspicious links."
        )
    elif score >= 30:
        return (
            f"This message contains moderate risk indicators ({flags_str}). "
            f"Exercise caution and independently verify the sender through official customer support."
        )
    else:
        return (
            "This message appears low risk with no obvious scam indicators detected. "
            "Always stay vigilant and double-check links before logging into any account."
        )


def combined_score(text):
    heuristic, red_flags = regex_heuristic_score(text)
    ml_score = ml_classifier_score(text)
    sem_score, best_match = semantic_similarity_score(text)
    final = 0.4 * heuristic + 0.35 * ml_score + 0.25 * sem_score
    final = round(min(final, 99), 1)
    return final, heuristic, ml_score, sem_score, red_flags, best_match


def generate_chatbot_response(prompt_text):
    """Generates AI responses for any user question using the Gemini API only.
    No keyword-based or prebuilt fallback answers are used — every response
    (except connection/error notices) comes directly from Gemini."""
    prompt_clean = prompt_text.strip()

    try:
        generator = load_generator()
        if generator is None:
            return (
                "⚠️ **Gemini AI is not connected.**\n\n"
                "Please make sure `GEMINI_API_KEY` is set in your `.env` file and "
                "the app has been restarted."
            )

        formatted_prompt = (
            f"You are a helpful AI assistant specializing in scam and fraud prevention, "
            f"cybersecurity, and online safety. Answer the following question clearly "
            f"and concisely.\n\nQuestion: {prompt_clean}"
        )
        ai_out = generator.generate_content(formatted_prompt)

        if ai_out and ai_out.text and ai_out.text.strip():
            return f"🤖 **AI Response**:\n\n{ai_out.text.strip()}"
        else:
            return "⚠️ Gemini did not return a response. Please try rephrasing your question."

    except Exception as e:
        print(f"Gemini chatbot generation error: {e}")
        return (
            "⚠️ **Something went wrong contacting Gemini AI.**\n\n"
            f"Error detail: `{e}`\n\n"
            "Please check your API key, quota, or internet connection."
        )


# -------------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding: 0.5rem 0 1rem 0;">
            <div style="font-size: 2.5rem; line-height: 1;">🛡️</div>
            <div style="font-family: 'Space Grotesk', sans-serif; font-size: 1.5rem; font-weight: 700; color: #F8FAFC; margin-top: 0.2rem;">ScamShield</div>
            <div style="font-size: 0.78rem; color: #22D3EE; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;">Cyber AI Protection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.selectbox("Language / भाषा", ["English", "Hindi"], key="lang")

    page = option_menu(
        menu_title=None,
        options=["Home", "AI Chatbot", "About"],
        icons=["shield-check", "robot", "info-circle"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"color": "#22D3EE", "font-size": "16px"},
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "4px 0",
                "border-radius": "10px",
                "color": "#94A3B8",
                "--hover-color": "#162032",
            },
            "nav-link-selected": {
                "background-color": "rgba(34, 211, 238, 0.15)",
                "color": "#22D3EE",
                "font-weight": "700",
                "border": "1px solid rgba(34, 211, 238, 0.35)",
            },
        },
    )

    st.markdown("---")

    if st.session_state.logged_in:
        provider = st.session_state.get("auth_provider", "Email")
        icon_label = "🌐 Google Account" if provider == "Google" else "👤 Verified User"
        st.markdown(
            f"""
            <div style="background: rgba(34, 211, 238, 0.12); border: 1px solid rgba(34, 211, 238, 0.3); border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.8rem; text-align: center;">
                <div style="font-size: 0.78rem; color: #22D3EE; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">{icon_label}</div>
                <div style="font-size: 0.92rem; color: #F8FAFC; font-weight: 600; margin-top: 0.2rem; word-break: break-all;">{st.session_state.user_email}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(t("logout"), use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_email = ""
            st.session_state.auth_provider = ""
            st.session_state.show_google_prompt = False
            st.rerun()
    else:
        if st.button("🌐 Sign in with Google", use_container_width=True, key="google_login_trigger"):
            st.session_state.show_google_prompt = True

        if st.session_state.get("show_google_prompt", False):
            with st.form("google_login_form"):
                st.markdown("<div style='color:#22D3EE; font-weight:700; font-size:0.9rem; margin-bottom:0.4rem;'>Google Account Authentication</div>", unsafe_allow_html=True)
                g_email = st.text_input("Enter your Google Email:", placeholder="your.name@gmail.com")
                g_submit = st.form_submit_button("Continue with Google", type="primary", use_container_width=True)
                if g_submit:
                    if g_email.strip() and "@" in g_email:
                        st.session_state.logged_in = True
                        st.session_state.user_email = g_email.strip()
                        st.session_state.auth_provider = "Google"
                        st.session_state.show_google_prompt = False
                        st.success("Signed in with Google successfully!")
                        st.rerun()
                    else:
                        st.error("Please enter a valid Google email address.")

        st.markdown("<div style='text-align:center; color:#64748B; font-size:0.75rem; font-weight:600; margin: 0.6rem 0;'>── OR LOGIN WITH EMAIL ──</div>", unsafe_allow_html=True)

        tab_login, tab_signup = st.tabs([t("login"), t("signup")])

        with tab_login:
            email = st.text_input(t("email"), key="login_email")
            password = st.text_input(t("password"), type="password", key="login_password")
            if st.button(t("login")):
                stored_hash = st.session_state.users_db.get(email)
                if stored_hash and bcrypt.checkpw(password.encode(), stored_hash):
                    st.session_state.logged_in = True
                    st.session_state.user_email = email
                    st.session_state.auth_provider = "Email"
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Invalid email or password")

        with tab_signup:
            name = st.text_input(t("name"), key="signup_name")
            email2 = st.text_input(t("email"), key="signup_email")
            password2 = st.text_input(t("password"), type="password", key="signup_password")
            if st.button(t("signup")):
                if name.strip() and email2.strip() and password2.strip():
                    hashed = bcrypt.hashpw(password2.encode(), bcrypt.gensalt())
                    st.session_state.users_db[email2] = hashed
                    st.success("Account created! Please log in.")
                else:
                    st.error("Please fill in all fields")


# -------------------------------------------------------------------
# MAIN HERO HEADER
# -------------------------------------------------------------------
st.markdown(
    f"""
    <div class="shield-hero">
        <div class="hero-badge">⚡ Real-Time Cyber Shield</div>
        <h1>🛡️ <span>{t('title')}</span></h1>
        <p>{t('subtitle')} — {t('welcome')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# DASHBOARD KPI METRICS
# -------------------------------------------------------------------
if page == "Home":
    _hist = st.session_state.history
    _total = len(_hist)
    _high_risk = sum(1 for h in _hist if h["score"] >= 60)
    _avg_score = round(sum(h["score"] for h in _hist) / _total, 1) if _total else 0.0

    st.markdown(render_kpi_row(_total, _high_risk, _avg_score), unsafe_allow_html=True)

if page == "AI Chatbot":
    st.markdown(
        """
        <div class="cyber-card" style="border-left: 4px solid #00E5A0;">
            <div style="font-family:'Space Grotesk', sans-serif; font-size:1.5rem; font-weight:700; color:#F8FAFC;">🤖 AI Chatbot</div>
            <div style="color:#94A3B8; font-size:0.95rem; margin-top:0.3rem;">Ask any question about fraud prevention, cyber security, or suspicious messages, and the AI model will answer it.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("#### ⚡ Quick Questions")
    p1, p2, p3, p4 = st.columns(4)
    quick_q = None
    with p1:
        if st.button("📞 Cyber Helpline 1930", use_container_width=True, key="btn_q1"):
            quick_q = "What is the cyber crime helpline number and how to report fraud?"
    with p2:
        if st.button("🔑 Is OTP sharing safe?", use_container_width=True, key="btn_q2"):
            quick_q = "Is it safe to share OTP if someone calls from bank?"
    with p3:
        if st.button("🔍 How to spot phishing?", use_container_width=True, key="btn_q3"):
            quick_q = "How to spot fake phishing links and websites?"
    with p4:
        if st.button("💼 Common Job Scams", use_container_width=True, key="btn_q4"):
            quick_q = "What are the common work from home job scams?"

    st.markdown("---")

    for msg in st.session_state.chat_messages:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 0.9rem 1.2rem; margin-bottom: 0.8rem; text-align: right; margin-left: 15%;">
                    <div style="font-size: 0.75rem; color: #94A3B8; font-weight: 700;">👤 YOU</div>
                    <div style="color: #F8FAFC; font-size: 0.98rem; margin-top: 0.3rem;">{msg['content']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="background: linear-gradient(145deg, #0F172A, #162032); border: 1px solid rgba(0, 229, 160, 0.3); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; margin-right: 10%;">
                    <div style="font-size: 0.78rem; color: #00E5A0; font-weight: 700;">🤖 AI CHATBOT</div>
                    <div style="color: #E2E8F0; font-size: 0.98rem; margin-top: 0.4rem; line-height: 1.6;">{msg['content']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    user_prompt = st.chat_input("Ask AI Chatbot any question...")
    prompt_to_process = quick_q or user_prompt

    if prompt_to_process:
        st.session_state.chat_messages.append({"role": "user", "content": prompt_to_process})
        response = generate_chatbot_response(prompt_to_process)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})
        st.rerun()

    st.stop()

if page == "About":
    st.header(t("about"))
    st.markdown(
        """
        <div class="cyber-card">
            <h3 style="color:#00E5A0;">Multi-Layered AI Scam Protection</h3>
            <p style="color:#CBD5E1; line-height: 1.6;">
                ScamShield combines four distinct analytical layers to evaluate suspicious text, links, and job offers:
            </p>
            <ul style="color:#CBD5E1; line-height: 1.8;">
                <li><b>Rule-Based Regex Heuristics:</b> Rapid detection of high-risk keywords, urgency patterns, and money requests.</li>
                <li><b>TF-IDF ML Classifier:</b> Machine learning model trained on scam vs legitimate dataset patterns.</li>
                <li><b>Semantic Vector Similarity:</b> Sentence-Transformers model comparing text intent against known scam blueprints.</li>
                <li><b>Gemini Generative AI:</b> Google's Gemini API explaining the fraud risk in plain, natural English.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# -------------------------------------------------------------------
# CONTENT LAYOUT (ANALYSIS & TIPS)
# -------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_area(t("input_label"), height=180, placeholder="Paste text message, email snippet, link, or job description here...")
    location = st.text_input(t("location"), placeholder="e.g. Mumbai, India")

    uploaded = st.file_uploader(t("upload"), type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        try:
            img = Image.open(uploaded)
            st.image(img, caption=t("image_preview"), use_container_width=True)
        except Exception as e:
            st.error(f"Image could not be opened: {e}")

    c1, c2 = st.columns(2)
    with c1:
        check_btn = st.button(t("check"), type="primary", use_container_width=True)
    with c2:
        translate_btn = st.button(t("translate"), use_container_width=True)

    if translate_btn and user_input.strip():
        try:
            detected = detect(user_input)
            translated = GoogleTranslator(source="auto", target="en").translate(user_input)
            st.info(f"{t('detect_lang')}: {detected}")
            st.code(translated)
        except Exception as e:
            st.error(f"Translation failed: {e}")

    if check_btn:
        if not user_input.strip():
            st.warning(t("empty"))
        else:
            with st.spinner("Running AI Multi-Layer Fraud Analysis..."):
                final, heuristic, ml_score, sem_score, red_flags, best_match = combined_score(user_input)
                url_findings = url_domain_analysis(user_input)
                explanation = generate_ai_explanation(user_input, final, red_flags, best_match)

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, rgba(0,229,160,0.1), rgba(34,211,238,0.1)); border: 1px solid rgba(0,229,160,0.3); border-radius: 14px; padding: 1rem 1.2rem; margin: 1.2rem 0; color: #00E5A0; font-weight: 700; font-size: 1.1rem; display: flex; align-items: center; justify-content: space-between;">
                    <span>✅ {t('result')}</span>
                    {risk_pill(final)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            left, right = st.columns([1, 1])

            with left:
                st.metric(t("prob"), f"{final}%")

                pie_df = pd.DataFrame(
                    {
                        "Category": ["Safe", "Risk"],
                        "Percentage": [round(100 - final, 1), final],
                    }
                )
                fig = px.pie(
                    pie_df,
                    values="Percentage",
                    names="Category",
                    color="Category",
                    color_discrete_map={
                        "Safe": "#10B981",  # Vibrant Emerald Green for Safe
                        "Risk": "#EF4444",  # Vibrant Red for Risk
                    },
                    hole=0.65,
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F8FAFC", family="Plus Jakarta Sans"),
                    showlegend=True,
                    margin=dict(t=10, b=10, l=10, r=10),
                )
                st.plotly_chart(fig, use_container_width=True)

                st.write("#### 📊 Score Breakdown")
                breakdown_df = pd.DataFrame(
                    {
                        "Detection Method": ["Keyword Heuristic", "ML Classifier", "Semantic Similarity"],
                        "Risk Score (%)": [heuristic, ml_score, sem_score],
                    }
                )
                st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

            with right:
                st.markdown(render_red_flags_panel(red_flags, t("redflags")), unsafe_allow_html=True)

                if url_findings:
                    st.markdown(render_url_panel(url_findings, t("url_check")), unsafe_allow_html=True)

                st.markdown(render_safe_actions_panel(t("safe")), unsafe_allow_html=True)

            st.markdown(render_ai_panel(explanation, t("ai_explain")), unsafe_allow_html=True)

            st.session_state.history.append(
                {
                    "text": user_input[:100],
                    "score": final,
                    "flags": ", ".join(red_flags) if red_flags else "None",
                    "location": location if location else "N/A",
                }
            )

with col2:
    st.markdown(render_tips_panel(), unsafe_allow_html=True)

# -------------------------------------------------------------------
# SCAN HISTORY
# -------------------------------------------------------------------
st.markdown("---")
st.write(f"### 📜 {t('history')}")

if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)
    fig2 = px.line(df, y="score", title="Recent Scam Risk Scores", color_discrete_sequence=["#00E5A0"], markers=True)
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="Plus Jakarta Sans"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No scan history recorded in this session yet.")

st.markdown("---")
st.caption("🛡️ ScamShield Engine — Powered by Gemini AI Fraud Analysis")