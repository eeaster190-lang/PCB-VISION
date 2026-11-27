import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PCB Vision | AI Inspection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "pcb_result" not in st.session_state:
    st.session_state["pcb_result"] = None

if "pcb_history" not in st.session_state:
    st.session_state["pcb_history"] = []

if "page_navigation" not in st.session_state:
    st.session_state["page_navigation"] = "🏠 Dashboard"

if "next_page" in st.session_state:
    st.session_state["page_navigation"] = (
        st.session_state.pop("next_page")
    )

# ============================================================
# 3. PREMIUM DARK UI
# ============================================================

st.markdown("""
<style>

/* ---------------------------------------------------------
   GLOBAL THEME
--------------------------------------------------------- */

.stApp {
    background-color: #0b1120;
    color: #e5edf8;
}

[data-testid="stHeader"] {
    background-color: rgba(11, 17, 32, 0.95);
}

[data-testid="stAppViewContainer"] {
    background-color: #0b1120;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

html, body, [class*="css"] {
    font-family: "Segoe UI", sans-serif;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp p,
.stApp label,
.stApp li {
    color: #e5edf8;
}

.stApp [data-testid="stCaptionContainer"] p {
    color: #94a3b8 !important;
}

[data-testid="stMarkdownContainer"] {
    color: #dbe5f4;
}


/* ---------------------------------------------------------
   SIDEBAR
--------------------------------------------------------- */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111a2e 0%,
        #0d1527 100%
    );

    border-right: 1px solid #26344d;
}

[data-testid="stSidebar"] > div:first-child {
    background-color: transparent;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #e5edf8 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #cbd5e1;
}

[data-testid="stSidebar"] hr {
    border-color: #26344d;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background-color: transparent;
    border-radius: 9px;
    padding: 7px 9px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: #1c2940;
}


/* ---------------------------------------------------------
   BRAND
--------------------------------------------------------- */

.brand-box {
    padding: 12px 0 18px 0;
}

.brand-name {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #f1f5f9;
}

.brand-accent {
    color: #22d3ee;
}

.brand-subtitle {
    color: #8293ad;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 5px;
}


/* ---------------------------------------------------------
   HERO BANNER
--------------------------------------------------------- */

.hero {
    position: relative;
    overflow: hidden;

    background:
        radial-gradient(
            circle at 90% 10%,
            rgba(34, 211, 238, 0.15),
            transparent 35%
        ),
        linear-gradient(
            120deg,
            #17253d 0%,
            #111a2e 55%,
            #102c3c 100%
        );

    border: 1px solid #2a405a;
    border-radius: 22px;

    padding: 34px 36px;
    margin-bottom: 26px;

    box-shadow: 0 14px 40px rgba(0, 0, 0, 0.16);
}

.hero-eyebrow {
    color: #22d3ee !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
    margin-bottom: 12px;
}

.hero-title {
    color: #f8fafc !important;
    font-size: 36px;
    line-height: 1.2;
    font-weight: 800;
    margin: 0 0 12px 0;
}

.hero-description {
    color: #aabbd0 !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 760px;
    margin-bottom: 0;
}

.hero-badge {
    display: inline-block;
    background: rgba(34, 211, 238, 0.10);
    color: #67e8f9 !important;
    border: 1px solid rgba(34, 211, 238, 0.3);
    border-radius: 20px;
    padding: 7px 13px;
    font-size: 11px;
    font-weight: 700;
    margin-top: 20px;
}


/* ---------------------------------------------------------
   SECTION HEADINGS
--------------------------------------------------------- */

.section-heading {
    color: #f1f5f9 !important;
    font-size: 21px;
    font-weight: 750;
    margin: 10px 0 5px 0;
}

.section-description {
    color: #94a3b8 !important;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 18px;
}

.mini-label {
    color: #7f93af !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}


/* ---------------------------------------------------------
   DASHBOARD STAT CARDS
--------------------------------------------------------- */

.stat-card {
    background: linear-gradient(
        145deg,
        #172238,
        #111a2c
    );

    border: 1px solid #293951;
    border-radius: 17px;

    padding: 22px;
    min-height: 142px;

    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.10);
}

.stat-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}

.stat-icon {
    font-size: 23px;
}

.stat-label {
    color: #94a3b8 !important;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.1px;
    text-transform: uppercase;
}

.stat-value {
    color: #f1f5f9 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 16px;
}

.stat-note {
    color: #8293ad !important;
    font-size: 11px;
    margin-top: 5px;
}

.accent-text {
    color: #22d3ee !important;
}


/* ---------------------------------------------------------
   GENERAL PANELS
--------------------------------------------------------- */

.panel {
    background: #111b2e;
    border: 1px solid #273750;
    border-radius: 17px;

    padding: 23px;
    margin-bottom: 16px;
}

.panel-title {
    color: #f1f5f9 !important;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 8px;
}

.panel-text {
    color: #9eafc6 !important;
    font-size: 13px;
    line-height: 1.8;
}

.panel-icon {
    font-size: 27px;
    margin-bottom: 12px;
}

.panel-tag {
    display: inline-block;
    background: #1c3047;
    color: #67e8f9 !important;
    border: 1px solid #29465e;
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 10px;
    font-weight: 750;
    margin-top: 12px;
}


/* ---------------------------------------------------------
   STATUS LABELS
--------------------------------------------------------- */

.status-good {
    background: rgba(34, 197, 94, 0.10);
    border: 1px solid rgba(74, 222, 128, 0.35);
    border-radius: 13px;

    padding: 17px;
    margin: 12px 0;
}

.status-good-title {
    color: #4ade80 !important;
    font-size: 19px;
    font-weight: 800;
}

.status-good-text {
    color: #a7f3d0 !important;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 5px;
}

.status-bad {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(248, 113, 113, 0.35);
    border-radius: 13px;

    padding: 17px;
    margin: 12px 0;
}

.status-bad-title {
    color: #f87171 !important;
    font-size: 19px;
    font-weight: 800;
}

.status-bad-text {
    color: #fecaca !important;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 5px;
}

.status-neutral {
    background: #16253b;
    border: 1px solid #2b405d;
    border-radius: 11px;

    padding: 14px;
    margin: 12px 0;

    color: #b9c9dc !important;
    font-size: 13px;
    line-height: 1.7;
}


/* ---------------------------------------------------------
   IMAGE PREVIEW
--------------------------------------------------------- */

[data-testid="stImage"] {
    background: #0c1424;
    border: 1px solid #293951;
    border-radius: 13px;
    padding: 8px;
    overflow: hidden;
}

.image-info {
    background: #162238;
    border: 1px solid #293951;
    border-radius: 10px;

    padding: 12px 14px;
    margin-top: 10px;
}

.image-info-label {
    color: #7f93af !important;
    font-size: 10px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.image-info-value {
    color: #e2e8f0 !important;
    font-size: 12px;
    font-weight: 650;
    margin-top: 5px;
    overflow-wrap: anywhere;
}


/* ---------------------------------------------------------
   FILE UPLOADER
--------------------------------------------------------- */

[data-testid="stFileUploader"] {
    background: #111c30;
    border: 1px dashed #3b5675;
    border-radius: 15px;
    padding: 12px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label {
    color: #e2e8f0 !important;
}

[data-testid="stFileUploader"] small {
    color: #94a3b8 !important;
}

[data-testid="stFileUploader"] button {
    color: #e2e8f0 !important;
    border-color: #3b5675 !important;
    background: #1b2a41 !important;
}


/* ---------------------------------------------------------
   BUTTONS
--------------------------------------------------------- */

.stButton > button {
    width: 100%;

    background: linear-gradient(
        100deg,
        #0891b2,
        #06b6d4
    );

    color: #061421 !important;
    border: 1px solid #22d3ee;
    border-radius: 11px;

    min-height: 46px;
    padding: 11px 18px;

    font-weight: 800;
    font-size: 13px;

    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #06b6d4,
        #67e8f9
    );

    color: #061421 !important;
    border-color: #67e8f9;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.15);
}

.stButton > button:disabled {
    background: #26354b;
    color: #8192a9 !important;
    border-color: #33445d;
}


/* ---------------------------------------------------------
   METRICS
--------------------------------------------------------- */

[data-testid="stMetric"] {
    background: #142036;
    border: 1px solid #293951;
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #f1f5f9 !important;
}


/* ---------------------------------------------------------
   DATAFRAME
--------------------------------------------------------- */

[data-testid="stDataFrame"] {
    border: 1px solid #293951;
    border-radius: 11px;
    overflow: hidden;
}


/* ---------------------------------------------------------
   INPUTS
--------------------------------------------------------- */

.stApp input,
.stApp textarea {
    background-color: #111c30 !important;
    color: #e5edf8 !important;
    border-color: #33445d !important;
}

.stApp [data-baseweb="select"] > div {
    background-color: #111c30;
    border-color: #33445d;
}

.stApp [data-baseweb="select"] span {
    color: #e5edf8;
}


/* ---------------------------------------------------------
   ALERTS AND DIVIDERS
--------------------------------------------------------- */

[data-testid="stAlert"] {
    border-radius: 11px;
}

hr {
    border-color: #26364e;
    margin-top: 23px;
    margin-bottom: 23px;
}


/* ---------------------------------------------------------
   FOOTER
--------------------------------------------------------- */

.footer {
    text-align: center;
    color: #647791 !important;
    font-size: 11px;
    line-height: 1.8;
    padding: 22px 0 8px 0;
}

.footer strong {
    color: #94a3b8 !important;
}


/* ---------------------------------------------------------
   RESPONSIVE
--------------------------------------------------------- */

@media (max-width: 768px) {
    .hero {
        padding: 24px 20px;
    }

    .hero-title {
        font-size: 27px;
    }

    .stat-value {
        font-size: 23px;
    }

    .block-container {
        padding-top: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD CNN MODEL
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "pcb_cnn_restored.keras"
)


@st.cache_resource
def load_cnn_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Make sure pcb_cnn_restored.keras is in the same "
            "folder as app.py."
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


try:
    model = load_cnn_model()
    model_connected = True
    model_error = None

except Exception as error:
    model = None
    model_connected = False
    model_error = str(error)


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def render_status(is_good):

    if is_good:
        st.markdown("""
        <div class="status-good">
            <div class="status-good-title">
                ✓ GOOD PCB
            </div>
            <div class="status-good-text">
                The model predicts that this PCB belongs
                to the Good class.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="status-bad">
            <div class="status-bad-title">
                ⚠ DEFECTIVE PCB
            </div>
            <div class="status-bad-text">
                The model predicts that this PCB belongs
                to the Defective class. Further inspection
                may be required.
            </div>
        </div>
        """, unsafe_allow_html=True)


def classify_image(image, filename):

    if not model_connected or model is None:
        raise RuntimeError(
            "The CNN model is unavailable. "
            "Check pcb_cnn_restored.keras."
        )

    # Keep the same preprocessing as the original app.
    # The model contains Rescaling(1./255).
    resized_image = image.resize((224, 224))

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    prediction = model.predict(
        image_array,
        verbose=0
    )

    score = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    # Original training class order:
    # 0 = Defective
    # 1 = Good
    if score >= 0.5:
        predicted_class = "Good PCB"
        is_good = True
    else:
        predicted_class = "Defective PCB"
        is_good = False

    result = {
        "filename": filename,
        "score": score,
        "class": predicted_class,
        "is_good": is_good,
        "timestamp": datetime.now().strftime(
            "%d %b %Y, %H:%M:%S"
        )
    }

    return result


def render_section_heading(title, description):

    st.markdown(
        f"""
        <div class="section-heading">{title}</div>
        <div class="section-description">{description}</div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-box">
        <div class="brand-name">
            PCB <span class="brand-accent">VISION</span>
        </div>
        <div class="brand-subtitle">
            AI QUALITY INSPECTION SYSTEM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
    "Navigate",
    [
        "🏠 Dashboard",
        "🖼️ Image Inspection",
        "📊 Classification Results"
    ],
    key="page_navigation",
    label_visibility="collapsed"
)
    st.divider()

    st.markdown("### System Status")

    if model_connected:
        st.success("● CNN Model Connected")
        st.caption(
            "Model loaded and ready for inspection."
        )
    else:
        st.error("● CNN Model Unavailable")
        st.caption(
            "Check the model file and error message."
        )

    st.divider()

    st.markdown("### Model Information")

    st.caption("Architecture")
    st.markdown("**Convolutional Neural Network**")

    st.caption("Input Image")
    st.markdown("**224 × 224 RGB**")

    st.caption("Output Classes")
    st.markdown("**Good / Defective**")

    st.divider()

    st.caption("PCB Vision · Computer Vision Mini Project")


# ============================================================
# 7. GLOBAL HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">
        AI-POWERED QUALITY INSPECTION
    </div>

    <div class="hero-title">
        PCB Defect Classification
    </div>

    <div class="hero-description">
        Analyse printed circuit board images using a
        Convolutional Neural Network. Upload an image,
        run the classifier, and review the predicted result
        through a modern inspection dashboard.
    </div>

    <div class="hero-badge">
        ● CNN INSPECTION SYSTEM
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    render_section_heading(
        "System Overview",
        "A quick overview of your PCB inspection workspace."
    )

    history = st.session_state["pcb_history"]

    total_inspections = len(history)

    good_count = sum(
        1 for item in history
        if item["is_good"]
    )

    defective_count = sum(
        1 for item in history
        if not item["is_good"]
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-top">
                <div class="stat-label">Total Inspections</div>
                <div class="stat-icon">🔎</div>
            </div>
            <div class="stat-value">{total_inspections}</div>
            <div class="stat-note">
                Inspections in this session
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-top">
                <div class="stat-label">Good PCB</div>
                <div class="stat-icon">✓</div>
            </div>
            <div class="stat-value">{good_count}</div>
            <div class="stat-note">
                Predicted Good class
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-top">
                <div class="stat-label">Defective PCB</div>
                <div class="stat-icon">⚠</div>
            </div>
            <div class="stat-value">{defective_count}</div>
            <div class="stat-note">
                Predicted Defective class
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        model_status = (
            "ONLINE" if model_connected
            else "OFFLINE"
        )

        status_color = (
            "#4ade80" if model_connected
            else "#f87171"
        )

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-top">
                <div class="stat-label">Model Status</div>
                <div class="stat-icon">🤖</div>
            </div>
            <div class="stat-value"
                 style="color:{status_color} !important;">
                {model_status}
            </div>
            <div class="stat-note">
                CNN model availability
            </div>
        </div>
        """, unsafe_allow_html=True)

    if model_error:
        st.error(
            f"Model loading error: {model_error}"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    render_section_heading(
        "Inspection Workspace",
        "Choose a workspace to continue."
    )

    card1, card2 = st.columns(2)

    with card1:
        st.markdown("""
        <div class="panel">
            <div class="panel-icon">🖼️</div>
            <div class="panel-title">
                Image Inspection
            </div>
            <div class="panel-text">
                Upload a PCB image and let the CNN model
                predict whether the image belongs to the
                Good or Defective class.
            </div>
            <div class="panel-tag">
                IMAGE CLASSIFICATION
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Image Inspection →",
            key="open_inspection"
        ):
            st.session_state["next_page"] = "🖼️ Image Inspection"
            st.rerun()

    with card2:
        st.markdown("""
        <div class="panel">
            <div class="panel-icon">📊</div>
            <div class="panel-title">
                Classification Results
            </div>
            <div class="panel-text">
                Review the latest prediction, inspect
                the raw model score, and view the inspection
                history from this session.
            </div>
            <div class="panel-tag">
                RESULTS & HISTORY
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "View Classification Results →",
            key="open_results"
        ):
            st.session_state["next_page"] = "📊 Classification Results"
            st.rerun()

# ============================================================
# 9. IMAGE INSPECTION
# ============================================================

elif page == "🖼️ Image Inspection":

    render_section_heading(
        "Image Inspection",
        "Upload a PCB image to perform AI-based classification."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">
            Inspection Instructions
        </div>
        <div class="panel-text">
            1. Upload a PCB image in JPG, JPEG or PNG format.<br>
            2. Review the image preview and image information.<br>
            3. Click Classify PCB to run the CNN model.<br>
            4. Review the predicted class and raw output score.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload PCB Image",
        type=["jpg", "jpeg", "png"],
        key="pcb_image"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.markdown("<br>", unsafe_allow_html=True)

            left_col, right_col = st.columns(
                [1.05, 0.95],
                gap="large"
            )

            with left_col:

                render_section_heading(
                    "Image Preview",
                    "Review the selected PCB image before classification."
                )

                st.image(
                    image,
                    use_container_width=True
                )

                st.markdown(f"""
                <div class="image-info">
                    <div class="image-info-label">
                        File Name
                    </div>
                    <div class="image-info-value">
                        {uploaded_file.name}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="image-info">
                    <div class="image-info-label">
                        Original Image Dimensions
                    </div>
                    <div class="image-info-value">
                        {image.width} × {image.height} pixels
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("""
                <div class="image-info">
                    <div class="image-info-label">
                        Model Input Size
                    </div>
                    <div class="image-info-value">
                        224 × 224 RGB
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with right_col:

                render_section_heading(
                    "Classification",
                    "Run the CNN model on your selected image."
                )

                st.markdown("""
                <div class="panel">
                    <div class="panel-icon">🤖</div>
                    <div class="panel-title">
                        CNN Image Analysis
                    </div>
                    <div class="panel-text">
                        The uploaded image will be resized
                        to 224 × 224 pixels before being
                        processed by the trained CNN model.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if model_connected:
                    st.markdown("""
                    <div class="status-good">
                        <div class="status-good-title">
                            ● Model Ready
                        </div>
                        <div class="status-good-text">
                            The CNN model is loaded and
                            available for classification.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.error(
                        "CNN model is unavailable. "
                        "Check pcb_cnn_restored.keras."
                    )

                classify_clicked = st.button(
                    "⚡  CLASSIFY PCB",
                    key="classify_pcb",
                    use_container_width=True,
                    disabled=not model_connected
                )

                if classify_clicked:

                    try:
                        with st.spinner(
                            "Analysing PCB image with CNN..."
                        ):

                            result = classify_image(
                                image,
                                uploaded_file.name
                        )

                        st.session_state["pcb_result"] = result

                        st.session_state["pcb_history"].append(result)

                        st.success(
                            "Classification completed successfully!"
                        )

                    except Exception as error:
                        st.error(
                            f"Classification failed: {error}"
                        )

                # Show the latest result directly on this page.
                latest_result = st.session_state.get(
                    "pcb_result"
                )

                if latest_result is not None:

                    st.markdown("<br>", unsafe_allow_html=True)

                    render_section_heading(
                        "Latest Prediction",
                        "The latest result recorded in this session."
                    )

                    st.markdown(
                        f"""
                        <div class="panel">
                            <div class="mini-label">
                                PREDICTED CLASS
                            </div>
                            <div class="panel-title"
                                 style="font-size:23px; margin-top:8px;">
                                {latest_result["class"]}
                            </div>
                            <div class="panel-text">
                                File: {latest_result["filename"]}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    render_status(
                        latest_result["is_good"]
                    )

                    st.metric(
                        "Raw Model Output Score",
                        f'{latest_result["score"]:.4f}'
                    )

                    st.caption(
                        "This is the raw sigmoid output for the "
                        "selected image, not the model's overall accuracy."
                    )

        except Exception as error:
            st.error(
                f"Could not open the uploaded image: {error}"
            )

    else:

        st.markdown("""
        <div class="panel" style="text-align:center; padding:38px;">
            <div style="font-size:42px;">🖼️</div>
            <div class="panel-title">
                No Image Selected
            </div>
            <div class="panel-text">
                Upload a PCB image using the uploader above
                to begin the inspection process.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 10. CLASSIFICATION RESULTS
# ============================================================

elif page == "📊 Classification Results":

    render_section_heading(
        "Classification Results",
        "Review the latest prediction and inspection history."
    )

    result = st.session_state.get("pcb_result")
    history = st.session_state.get("pcb_history", [])

    if result is None:

        st.markdown("""
        <div class="panel" style="text-align:center; padding:35px;">
            <div style="font-size:40px;">📊</div>
            <div class="panel-title">
                No Classification Results Yet
            </div>
            <div class="panel-text">
                Visit Image Inspection, upload a PCB image,
                and click Classify PCB to generate a result.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        result_col, score_col = st.columns(
            [1.2, 0.8],
            gap="large"
        )

        with result_col:

            st.markdown("""
            <div class="panel">
                <div class="mini-label">
                    LATEST INSPECTION
                </div>
                <div class="panel-title"
                     style="font-size:21px; margin-top:10px;">
                    PCB Classification Summary
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="image-info">
                <div class="image-info-label">
                    Image File
                </div>
                <div class="image-info-value">
                    {result["filename"]}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="image-info">
                <div class="image-info-label">
                    Inspection Time
                </div>
                <div class="image-info-value">
                    {result.get("timestamp", "Not recorded")}
                </div>
            </div>
            """, unsafe_allow_html=True)

            render_status(
                result["is_good"]
            )

        with score_col:

            st.markdown("""
            <div class="panel">
                <div class="panel-title">
                    Model Output
                </div>
                <div class="panel-text">
                    Raw sigmoid output produced for
                    the latest uploaded image.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                "Raw Prediction Score",
                f'{result["score"]:.4f}'
            )

            st.progress(
                min(
                    max(float(result["score"]), 0.0),
                    1.0
                )
            )

            st.caption(
                "The progress bar visualises the raw output "
                "on a 0–1 scale. It is not a measure of "
                "overall model accuracy."
            )

            st.markdown("""
            <div class="status-neutral">
                <strong>Decision Threshold: 0.5</strong><br>
                Scores ≥ 0.5 are classified as Good PCB.<br>
                Scores &lt; 0.5 are classified as Defective PCB.
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    render_section_heading(
        "Inspection History",
        "All successful classifications recorded during this app session."
    )

    if history:

        history_data = []

        for index, item in enumerate(
            reversed(history),
            start=1
        ):
            history_data.append({
                "No.": index,
                "File Name": item["filename"],
                "Predicted Class": item["class"],
                "Raw Score": round(
                    float(item["score"]),
                    4
                ),
                "Inspection Time": item.get(
                    "timestamp",
                    "-"
                )
            })

        history_df = pd.DataFrame(
            history_data
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "History is stored in the current Streamlit session. "
            "It is not saved permanently to a database or file."
        )

        if st.button(
            "Clear Inspection History",
            key="clear_history"
        ):
            st.session_state["pcb_history"] = []
            st.session_state["pcb_result"] = None
            st.rerun()

    else:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">
                No Inspection History
            </div>
            <div class="panel-text">
                Your completed classifications will appear here.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    render_section_heading(
        "Classification Reference",
        "Understand how the model output is mapped to each class."
    )

    good_col, defective_col = st.columns(2)

    with good_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-icon">✓</div>
            <div class="panel-title"
                 style="color:#4ade80 !important;">
                Good PCB
            </div>
            <div class="panel-text">
                The model output is greater than or equal
                to the 0.5 decision threshold.
            </div>
            <div class="panel-tag">
                SCORE ≥ 0.5
            </div>
        </div>
        """, unsafe_allow_html=True)

    with defective_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-icon">⚠</div>
            <div class="panel-title"
                 style="color:#f87171 !important;">
                Defective PCB
            </div>
            <div class="panel-text">
                The model output is below the 0.5
                decision threshold.
            </div>
            <div class="panel-tag">
                SCORE &lt; 0.5
            </div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    <strong>PCB VISION</strong><br>
    CNN-Based PCB Defect Classification System<br>
    Computer Vision Mini Project
</div>
""", unsafe_allow_html=True)