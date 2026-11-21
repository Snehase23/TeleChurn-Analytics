
import streamlit as st


def apply_global_styles():
    st.html("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #050B1C;
        --bg-deep: #030817;
        --sidebar: #08112A;
        --surface: rgba(13, 24, 51, 0.88);
        --surface-light: rgba(22, 34, 69, 0.88);
        --border: rgba(105, 119, 220, 0.25);

        --violet: #9147FF;
        --purple: #7435ED;
        --indigo: #5145E5;
        --cyan: #27C8F5;
        --magenta: #F044A6;

        --text: #F3F5FF;
        --muted: #A8B5D0;
        --subtle: #7384A6;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 78% -5%,
                rgba(89, 48, 220, 0.23), transparent 35%),
            radial-gradient(ellipse at 10% 55%,
                rgba(20, 105, 205, 0.12), transparent 35%),
            radial-gradient(ellipse at 95% 85%,
                rgba(111, 36, 205, 0.12), transparent 32%),
            var(--bg);
        color: var(--text);
    }

    .block-container {
        max-width: 1800px;
        padding: 2rem 2.2rem 2.5rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--text) !important;
        letter-spacing: -0.7px;
    }

    p, label, span {
        color: inherit;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 20% 100%,
                rgba(85, 40, 205, 0.22), transparent 42%),
            linear-gradient(180deg, #09132E, #060D20);
        border-right: 1px solid rgba(111, 117, 225, 0.24);
    }

    [data-testid="stSidebar"] .block-container {
        padding: 2rem 1rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text) !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #BAC7E2;
        font-weight: 500;
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        transition: all 0.2s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        color: white;
        background: rgba(119, 73, 255, 0.16);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.35rem;
    }

    /* KPI METRICS */

    [data-testid="stMetric"] {
        background:
            linear-gradient(145deg,
                rgba(24, 39, 82, 0.96),
                rgba(10, 20, 45, 0.96));
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 1.15rem 1.25rem;
        min-height: 125px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
        transition: all 0.25s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: rgba(134, 101, 255, 0.65);
        box-shadow: 0 12px 35px rgba(100, 65, 240, 0.15);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 0.82rem;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--text) !important;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 2rem;
    }

    /* CHART CONTAINERS */

    [data-testid="stPlotlyChart"] {
        background: transparent;
    }

    [data-testid="stPlotlyChart"] > div {
        border-radius: 15px;
    }

    /* INPUTS */

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: #101D3A;
        border: 1px solid var(--border);
        border-radius: 10px;
    }

    /* BUTTONS */

    .stButton > button {
        background: linear-gradient(110deg, #6535D8, #9147FF);
        color: white;
        border: 1px solid rgba(177, 147, 255, 0.35);
        border-radius: 10px;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border-color: #BFA8FF;
        box-shadow: 0 0 20px rgba(126, 75, 255, 0.35);
        transform: translateY(-2px);
    }

    /* GENERAL */

    hr {
        border-color: rgba(105, 119, 220, 0.22);
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    ::-webkit-scrollbar {
        width: 7px;
    }

    ::-webkit-scrollbar-track {
        background: var(--bg);
    }

    ::-webkit-scrollbar-thumb {
        background: #5145A5;
        border-radius: 10px;
    }

    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }
    </style>
    """)
