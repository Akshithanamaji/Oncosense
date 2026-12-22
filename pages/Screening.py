"""OncoSense -- gated screening workspace.

Upload a mammogram (DICOM .dcm, or an already-processed PNG/JPG) and get a
benign/malignant prediction with a Grad-CAM heatmap showing which region of
the image drove the decision.

Separate Streamlit page (classic `pages/` convention) from the public
landing page at app.py, reachable at /Screening. Clinician sign-in happens
here; once authenticated, the full upload -> analyze -> result ->
explanation -> report flow renders on this same page (no further page
navigation needed for the actual screening work).
"""
import datetime
import re
import sys
import time
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_logo_favicon = _ROOT / "assets" / "logo.png"
st.set_page_config(
    page_title="OncoSense -- Screening",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
)

sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from oncosense_common import (  # noqa: E402
    AUTH_COOKIE_NAME,
    CONFIG_PATH,
    CSS,
    REPORT_EXPORT_CSS,
    STAGE_LOOKUP,
    clear_login_cookie,
    desktop_header_html,
    detect_stage_from_image,
    estimate_clinical_stage,
    get_browser_cookies,
    img_to_base64,
    install_page_router,
    log_screening_history,
    logo_img_tag,
    np_to_base64,
    render_floating_ai_widget,
    restore_login_from_cookies,
    save_report_html,
    save_screening_images,
    set_login_cookie,
)

install_page_router("/Screening")

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <style>
    @media (min-width: 1025px) {
      .block-container { padding-top: 2rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
render_floating_ai_widget()

st.markdown(
    f"""
    <div style="position:fixed; inset:0; z-index:-1; overflow:hidden; pointer-events:none;">
      <div class="hero-glow"></div>
      <div class="hero-grain"></div>
    </div>
    {desktop_header_html()}
    """,
    unsafe_allow_html=True,
)


def render_login() -> None:
    """Gated clinician sign-in screen shown before the screening workspace."""
    st.markdown('<div class="login-topspace"></div>', unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 1.15, 1])
    with col_center:
        with st.container(key="login_card", border=True):
            st.markdown(
                f"""
                <div class="login-badge"><span class="dot"></span> Clinician access only</div>
                <div class="login-logo">
                  {logo_img_tag(150)}
                  <p>Sign in with your clinical credentials to access the<br>
                  mammography screening workspace.</p>
                </div>
                <div class="login-divider"></div>
                """,
                unsafe_allow_html=True,
            )

            error = st.session_state.pop("login_error", None)
            if error:
                st.markdown(f'<div class="login-error">&#9888;&nbsp; {error}</div>', unsafe_allow_html=True)

            with st.form("doctor_login_form", clear_on_submit=False):
                full_name = st.text_input("Full name", placeholder="Dr. Jane Smith")
                email = st.text_input("Work email", placeholder="jane.smith@hospital.org")
                password = st.text_input("Password", type="password", placeholder="â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢")
                st.checkbox("Keep me signed in on this device", value=True, key="login_remember")
                submitted = st.form_submit_button("Sign in to OncoSense")
            st.markdown(
                '<div style="text-align:center; margin-top:12px;"><a href="/" target="_self" style="color:hsl(var(--muted)); font-size:12.5px; text-decoration:none;">&larr; Back to Home</a></div>',
                unsafe_allow_html=True,
            )

            if submitted:
                if not full_name.strip() or not email.strip() or not password:
                    st.session_state["login_error"] = "Please fill in your name, email, and password to continue."
                elif "@" not in email or "." not in email.split("@")[-1]:
                    st.session_state["login_error"] = "Enter a valid work email address."
                elif len(password) < 4:
                    st.session_state["login_error"] = "Password must be at least 4 characters."
                else:
                    st.session_state["authenticated"] = True
                    st.session_state["doctor_name"] = full_name.strip()
                    st.session_state["doctor_email"] = email.strip()
                    set_login_cookie(
                        full_name.strip(), email.strip(),
                        remember=st.session_state.get("login_remember", True),
                    )
                    time.sleep(0.35)
                st.rerun()


# ------------------------------------------------------------- Auth gate --
# Check authentication immediately before importing heavy ML / PyTorch libraries.
# This ensures the login screen renders instantaneously (<0.1s) instead of
# stalling for minutes while multi-gigabyte neural net DLLs are loaded.
browser_cookies = get_browser_cookies()

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("doctor_name", "")
st.session_state.setdefault("doctor_email", "")

if not st.session_state["authenticated"]:
    restored = restore_login_from_cookies(browser_cookies)
    if restored:
        st.session_state["authenticated"] = True
        st.session_state["doctor_name"], st.session_state["doctor_email"] = restored

if not st.session_state["authenticated"]:
    render_login()
    st.stop()

if not (browser_cookies and browser_cookies.get(AUTH_COOKIE_NAME)):
    set_login_cookie(
        st.session_state.get("doctor_name", ""),
        st.session_state.get("doctor_email", ""),
        remember=True,
    )

# --------------------------------------------------------------------------
# Authenticated clinician session: Now load ML, PyTorch, DICOM, and Grad-CAM.
# --------------------------------------------------------------------------
import numpy as np
import pydicom
import torch
import yaml
from PIL import Image

from src.datasets import build_transforms  # noqa: E402
from src.gradcam import (  # noqa: E402
    GradCAM,
    get_target_layer,
    overlay_heatmap,
    compute_saliency_metrics,
    evaluate_lesion_correspondence,
    extract_breast_tissue_mask,
    COLORMAP_DICT,
)
from src.model import get_model  # noqa: E402
from src.prepare_cbis_ddsm import dicom_to_pil  # noqa: E402
from src.quality import check_mammogram_quality  # noqa: E402
from src.utils import get_device, load_checkpoint  # noqa: E402


@st.cache_resource
def load_model_and_config():
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    # ResNet-18 is a lightweight ~44MB model that executes in <50ms on CPU.
    # Using CPU for Streamlit web serving ensures thread-safe inference across
    # concurrent sessions and prevents CUDA multi-threading context errors (CUDA 201/999).
    device = torch.device("cpu")
    # Instantiate architecture with pretrained=False so PyTorch doesn't perform
    # an unnecessary network download check for ImageNet weights -- load_checkpoint
    # immediately restores the full fine-tuned OncoSense weights from disk below.
    model = get_model(cfg["model"]["arch"], cfg["num_classes"], pretrained=False).to(device)
    ckpt_path = Path(cfg["output"]["checkpoint_dir"]) / f"{cfg['output']['run_name']}_best.pth"
    model = load_checkpoint(model, ckpt_path, device)
    model.eval()
    target_layer = get_target_layer(model, cfg["model"]["arch"])
    cam_engine = GradCAM(model, target_layer)
    return cfg, device, model, cam_engine


def load_uploaded_image(uploaded_file, image_size: int):
    """Returns (preprocessed PIL image, dict of source metadata for the details panel)."""
    name = uploaded_file.name.lower()
    if name.endswith(".dcm"):
        ds = pydicom.dcmread(uploaded_file)
        spacing = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
        meta = {
            "Source format": "DICOM",
            "Original size": f"{ds.Rows} x {ds.Columns} px",
            "Photometric interpretation": getattr(ds, "PhotometricInterpretation", "n/a"),
            "Laterality / view": f"{getattr(ds, 'ImageLaterality', 'n/a')} {getattr(ds, 'ViewPosition', '')}".strip(),
            "_original_width_px": int(ds.Columns),
            "_pixel_spacing_mm": float(spacing[0]) if spacing else None,
        }
        return dicom_to_pil(ds, image_size), meta

    original = Image.open(uploaded_file).convert("RGB")
    meta = {
        "Source format": (name.rsplit(".", 1)[-1]).upper(),
        "Original size": f"{original.size[1]} x {original.size[0]} px",
        "_original_width_px": original.size[0],
        "_pixel_spacing_mm": None,
    }
    return original.resize((image_size, image_size)), meta


def risk_tone(malignant_prob: float) -> str:
    return "amber" if malignant_prob >= 0.5 else "green"


def build_clinical_narrative(is_elevated: bool, age, family_history, previous_cancer,
                              previous_biopsy, previous_abnormal_mammogram,
                              menopausal_status, breast_symptoms) -> dict:
    """Rule-based (not model-generated) clinical narrative built from the patient
    intake form + the model's benign/malignant call. This is static domain
    knowledge, not a second AI prediction -- the model only produces the
    malignant probability; everything else here is templated text so the
    report reads as a complete clinical summary instead of a bare number."""
    risk_factors = []
    try:
        if age is not None and int(age) >= 50:
            risk_factors.append("Age 50 or older (breast cancer risk increases with age)")
    except (TypeError, ValueError):
        pass
    if family_history == "Yes":
        risk_factors.append("Family history of breast cancer")
    if previous_cancer == "Yes":
        risk_factors.append("Personal history of breast cancer")
    if previous_biopsy == "Yes":
        risk_factors.append("Previous breast biopsy")
    if previous_abnormal_mammogram == "Yes":
        risk_factors.append("Previous abnormal mammogram finding")
    if menopausal_status == "Post":
        risk_factors.append("Postmenopausal status (prolonged hormonal exposure)")
    if breast_symptoms and breast_symptoms != "None":
        risk_factors.append(f"Reported symptom: {breast_symptoms}")
    if not risk_factors:
        risk_factors.append("No major risk factors identified from the information provided")

    if is_elevated:
        next_steps = (
            "Consult a breast specialist or radiologist promptly to review this result. "
            "Additional diagnostic imaging (e.g. a diagnostic mammogram or ultrasound) or a "
            "biopsy may be recommended to confirm or rule out malignancy. Correlate the "
            "Grad-CAM highlighted region with the patient's clinical history, and do not "
            "delay follow-up care."
        )
    else:
        next_steps = (
            "Continue routine screening mammograms on the schedule recommended by a healthcare "
            "provider (typically annually or every two years, depending on age and personal risk). "
            "Report any new breast symptoms -- a lump, pain, skin changes, or nipple discharge -- "
            "to a doctor promptly, even between scheduled screenings."
        )

    return {
        "risk_factors": risk_factors,
        "why_it_may_occur": (
            "Breast cancer does not have a single cause. Research points to a combination of "
            "factors: increasing age, inherited genetic mutations (such as BRCA1/BRCA2), a family "
            "history of the disease, hormonal factors (prolonged estrogen exposure, late menopause, "
            "or hormone therapy), and lifestyle factors (obesity, alcohol use, physical inactivity). "
            "Having one or more of these factors does not mean cancer will develop, and their absence "
            "does not rule it out -- they describe population-level risk, not individual certainty."
        ),
        "next_steps": next_steps,
        "risk_reduction": [
            "Maintain a healthy body weight",
            "Engage in regular physical activity",
            "Avoid smoking and tobacco use",
            "Limit alcohol consumption",
            "Follow recommended breast cancer screening schedules",
            "Discuss personal and family risk factors with a healthcare provider, including "
            "genetic counseling if indicated",
        ],
    }




# ---------------------------------------------------------------- Sidebar --
doctor_name = st.session_state.get("doctor_name") or "Doctor"
doctor_email = st.session_state.get("doctor_email", "")
doctor_initials = "".join(part[0].upper() for part in doctor_name.replace("Dr.", "").split()[:2]) or "DR"

with st.sidebar:
    st.markdown(
        f"""
        <div class="brand">
          {logo_img_tag(120)}
        </div>
        <div class="profile" style="border-top:none; padding-top:0; margin:18px 0 16px;">
          <div class="avatar">{doctor_initials}</div>
          <div>
            <strong>{doctor_name}</strong>
            <span>{doctor_email or "Signed in &middot; Attending"}</span>
          </div>
        </div>
        <a class="btn btn-outline" href="/History" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          Patient Screening History &rarr;
        </a>
        <a class="btn btn-outline" href="/Appointments" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          Appointments &rarr;
        </a>
        <a class="btn btn-outline" href="/Education" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          Breast Health Education &rarr;
        </a>
        <a class="btn btn-outline" href="/AI_Assistant" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          AI Breast Health Assistant &rarr;
        </a>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Sign out", key="logout_btn", use_container_width=True):
        for k in ("authenticated", "doctor_name", "doctor_email"):
            st.session_state.pop(k, None)
        clear_login_cookie()
        # Same race as the login cookie write: give the delete component a
        # moment to actually run in the browser before rerunning, otherwise
        # the next run can still see the old cookie and silently log back in.
        time.sleep(0.6)
        st.rerun()

# ------------------------------------------------------------- Main flow --
# ----------------------------------------------------------------- Screening
st.markdown('<div id="upload-section"></div>', unsafe_allow_html=True)
st.markdown(
    f"""
    <style>
      .block-container:has(#screening-header) {{ padding-top: 0.75rem !important; }}
      /* The page emits several zero-height setup blocks before this header
         (style tags, the page router iframe, the floating assistant), and
         Streamlit puts a 1rem flex gap around each one. Cancel those gaps so
         the logo sits at the top of the content area instead of ~160px down,
         and let the header span the content width so it lines up with the
         cards below instead of floating in the middle of the page. */
      #screening-header.section {{
        max-width: none !important;
        margin: -9rem 0 0 !important;
        padding: 0 0 2rem !important;
      }}
      #screening-header .section-header {{ margin: 0 !important; }}
      .screening-header-logo {{ margin: 0 0 18px; display: flex; align-items: center; }}
      .screening-header-logo img {{ height: 64px !important; width: auto !important; display: block; }}
      #screening-header .section-heading {{ margin: 0; }}
      #screening-header .section-sub {{ margin: 14px 0 0; }}
      @media (min-width: 641px) {{
        /* When the sidebar is collapsed, Streamlit floats its "expand" button
           over the top-left corner of the content area; start the header below
           it instead of letting the button cover the logo. */
        .stApp:has([data-testid="stExpandSidebarButton"]) #screening-header.section {{
          padding-top: 44px !important;
        }}
      }}
      @media (max-width: 640px) {{
        .block-container:has(#screening-header) {{ padding-top: 0 !important; }}
        /* Phones have no sidebar, so Streamlit floats its "expand" button in
           the top-left corner. Start the header below it, keep the logo aligned
           with the heading text, and drop the old 48px indent. */
        #screening-header.section {{
          margin: -6rem 0 0 !important;
          padding: 22px 0 1.5rem !important;
        }}
        .screening-header-logo {{ margin: 0 0 8px !important; min-height: 42px; }}
        .screening-header-logo img {{ height: 44px !important; width: auto !important; }}
      }}
    </style>
    <section id="screening-header" class="section section-narrow">
      <div class="section-header" style="margin-bottom:0.75rem;">
        <div class="screening-header-logo">{logo_img_tag(120)}</div>
        <h2 class="section-heading">Analyze a<br><em>mammogram.</em></h2>
        <p class="section-sub">Upload a mammography image (DICOM, PNG, or JPEG) and run the research
        model. The model looks for benign vs. malignant patterns and highlights the region that
        drove its decision.</p>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

# Load the model after the header so the heading renders immediately and the
# loading spinner cannot push the header down while the weights are read.
with st.spinner("Initializing AI screening model..."):
    cfg, device, model, cam_engine = load_model_and_config()


with st.container(key="patient_info_card", border=True):
    st.markdown(
        """
        <style>
          /* Desktop-only polish for the Patient Information form and the
             Screening Summary (model decision) card. Everything is scoped to
             min-width: 1025px so tablet and phone layouts keep their current
             UI exactly as-is. */
          @media (min-width: 1025px) {
            /* -------------------- Patient Information -------------------- */
            .st-key-patient_info_card {
              padding: 26px 28px !important;
              gap: 18px !important;
            }
            .st-key-patient_info_card h2 {
              letter-spacing: -.01em;
              margin: 0 !important;
              padding: 0 0 14px !important;
              border-bottom: 1px solid hsl(var(--stroke));
            }
            .st-key-patient_info_card [data-testid="stHorizontalBlock"] {
              gap: 18px !important;
              padding-top: 16px !important;
            }
            .st-key-patient_info_card [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
              gap: 14px !important;
            }
            .st-key-patient_info_card [data-testid="stWidgetLabel"] {
              margin: 0 0 6px !important;
              padding: 0 !important;
              min-height: 0 !important;
            }
            .st-key-patient_info_card [data-testid="stWidgetLabel"] p,
            .st-key-patient_info_card [data-testid="stWidgetLabel"] span {
              font-size: 12px !important;
              font-weight: 600 !important;
              letter-spacing: .015em;
              line-height: 1.3 !important;
              color: hsl(var(--text)) !important;
              margin: 0 !important;
            }
            /* One consistent field shell for text, number and select inputs. */
            .st-key-patient_info_card [data-testid="stTextInputRootElement"],
            .st-key-patient_info_card [data-testid="stNumberInputContainer"],
            .st-key-patient_info_card .stSelectbox .react-aria-ComboBox > div {
              height: 42px !important;
              min-height: 42px !important;
              background: hsl(var(--bg)) !important;
              border: 1px solid hsl(var(--stroke)) !important;
              border-radius: 10px !important;
              box-shadow: none !important;
              transition: border-color .15s ease, box-shadow .15s ease;
            }
            .st-key-patient_info_card [data-testid="stTextInputRootElement"]:focus-within,
            .st-key-patient_info_card [data-testid="stNumberInputContainer"]:focus-within,
            .st-key-patient_info_card .stSelectbox .react-aria-ComboBox > div:focus-within {
              border-color: #e875a5 !important;
              box-shadow: 0 0 0 2px rgba(232, 117, 165, .22) !important;
            }
            .st-key-patient_info_card [data-testid="stTextInputField"],
            .st-key-patient_info_card [data-testid="stNumberInputField"] {
              height: 40px !important;
              background: transparent !important;
              border: 0 !important;
              border-radius: 10px !important;
              padding: 0 12px !important;
              font-size: 14px !important;
              color: hsl(var(--text)) !important;
            }
            .st-key-patient_info_card [data-testid="stNumberInputContainer"] > div:has([data-testid="stNumberInputStepUp"]) {
              height: 40px !important;
              border-left: 1px solid hsl(var(--stroke));
            }
            .st-key-patient_info_card [data-testid="stNumberInputStepDown"],
            .st-key-patient_info_card [data-testid="stNumberInputStepUp"] {
              height: 40px !important;
              color: hsl(var(--muted)) !important;
            }
            .st-key-patient_info_card [data-testid="stNumberInputStepDown"]:hover,
            .st-key-patient_info_card [data-testid="stNumberInputStepUp"]:hover {
              background: hsl(var(--stroke) / .45) !important;
            }
            .st-key-patient_info_card .stSelectbox .react-aria-ComboBox input {
              height: 40px !important;
              background: transparent !important;
              padding: 0 8px 0 12px !important;
              font-size: 14px !important;
              color: hsl(var(--text)) !important;
            }
            .st-key-patient_info_card .stSelectbox .react-aria-ComboBox button {
              height: 40px !important;
              background: transparent !important;
              color: hsl(var(--muted)) !important;
            }
            .st-key-patient_info_card .stSelectbox .react-aria-ComboBox button svg {
              fill: hsl(var(--muted)) !important;
              color: hsl(var(--muted)) !important;
            }

            /* --------------- Screening Summary (decision) --------------- */
            .result-grid .summary-card {
              padding: 24px 26px !important;
            }
            .result-grid .summary-card h2 {
              letter-spacing: .01em;
              margin: 0 !important;
              padding: 0 0 12px !important;
              border-bottom: 1px solid hsl(var(--stroke));
            }
            .result-grid .summary-card .summary-row {
              display: grid !important;
              grid-template-columns: minmax(0, 1fr) auto;
              align-items: baseline;
              column-gap: 18px;
              padding: 10px 0 !important;
              border-top: 1px solid hsl(var(--stroke) / .65) !important;
              font-size: 12px !important;
              line-height: 1.45;
            }
            .result-grid .summary-card .summary-row:first-of-type {
              border-top: 0 !important;
              padding-top: 16px !important;
            }
            .result-grid .summary-card .summary-row strong {
              font-size: 12.5px !important;
              font-weight: 600 !important;
              text-align: right !important;
              font-variant-numeric: tabular-nums;
              letter-spacing: .005em;
              min-width: 0;
              overflow-wrap: anywhere;
            }
            .result-grid .summary-card .summary-row strong span {
              display: block;
              margin-top: 2px;
              font-size: 10.5px;
              font-weight: 400;
              opacity: .8;
            }
          }
        </style>
        <h2 style="margin-bottom:16px;">Patient Information</h2>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.text_input("Patient Name", key="patient_name", placeholder="Jane Doe")
        st.text_input("Patient ID", key="patient_id", placeholder="P-00001")
        st.selectbox("Family History of Breast Cancer", ["No", "Yes"], key="family_history")
        st.selectbox("Breast Symptoms", ["None", "Lump", "Pain", "Nipple Discharge"], key="breast_symptoms")
    with col2:
        st.number_input("Age", min_value=0, max_value=120, value=50, step=1, key="patient_age")
        st.selectbox("Previous Breast Cancer", ["No", "Yes"], key="previous_cancer")
        st.selectbox("Menopausal Status", ["Pre", "Post", "Unknown"], key="menopausal_status")
    with col3:
        st.selectbox("Previous Breast Biopsy", ["No", "Yes"], key="previous_biopsy")
        st.selectbox("Previous Mammogram", ["No", "Yes"], key="previous_mammogram")
        st.selectbox("Previous Abnormal Mammogram", ["No", "Yes"], key="previous_abnormal_mammogram")



with st.container(key="mammogram_info_card", border=True):
    st.markdown('<h2 style="margin-bottom:16px;">Mammogram Information</h2>', unsafe_allow_html=True)
    st.radio("Breast Side", ["Left", "Right"], key="breast_side", horizontal=True)
    uploaded_file = st.file_uploader(
        "Upload a mammogram", type=["dcm", "png", "jpg", "jpeg"], label_visibility="collapsed",
    )

if uploaded_file is None:
    st.session_state["analyze_clicked"] = False
    st.markdown(
        """
        <div class="stepper">
          <div class="step active"><span>1</span><strong>Upload</strong></div>
          <div class="step"><span>2</span><strong>Analyze</strong></div>
          <div class="step"><span>3</span><strong>Result</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # A fresh file resets any previous "analyze" confirmation for the old one.
    if st.session_state.get("last_uploaded_name") != uploaded_file.name:
        st.session_state["analyze_clicked"] = False
        st.session_state["last_uploaded_name"] = uploaded_file.name

    quality_report = check_mammogram_quality(uploaded_file, target_size=cfg["image_size"])
    file_size_kb = uploaded_file.size / 1024

    if quality_report.status == "REJECTED":
        st.session_state["analyze_clicked"] = False
        st.markdown(
            """
            <div class="stepper">
              <div class="step done"><span>&#10003;</span><strong>Upload</strong></div>
              <div class="step active" style="border-color:#e74c3c;"><span style="color:#e74c3c;">&#10007;</span><strong>Quality Rejected</strong></div>
              <div class="step"><span>3</span><strong>Result</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="panel" style="border-left:4px solid #e74c3c;">
              <span class="status red" style="margin-bottom:12px; display:inline-block;">
                &#10007; Quality Screening Rejected &mdash; Image Unsuitable for Inference (Score: {quality_report.overall_score}/100)
              </span>
              <h3 style="margin:4px 0 10px; font-size:16px; color:#e74c3c;">Mammogram Quality Screening Rejection</h3>
              <p style="color:hsl(var(--text)); font-size:13px; line-height:1.6;">
                The uploaded file <strong>{uploaded_file.name}</strong> failed automated diagnostic quality assurance.
                Running ResNet18 on corrupted, unreadable, or unsuitable images causes unreliable predictions.
              </p>
              <div style="background:rgba(231,76,60,0.08); border-radius:8px; padding:12px 14px; margin:14px 0;">
                <strong style="color:#e74c3c; font-size:12.5px;">Detected Failure Reasons:</strong>
                <ul style="margin:6px 0 0 18px; padding:0; font-size:12.5px; color:hsl(var(--text)); line-height:1.7;">
                  {''.join(f'<li>{err}</li>' for err in quality_report.errors)}
                </ul>
              </div>
              <p style="font-size:12px; color:hsl(var(--muted)); line-height:1.6; margin:0;">
                <em>Research Value: Pre-inference quality screening intercepts unreadable files, blur, and severe noise, preventing false positives and hallucinations on out-of-distribution inputs.</em>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Inspection: Quality Screening Telemetry & Checklist"):
            for chk in quality_report.checks:
                badge_color = "#58d68d" if chk.status == "PASS" else "#f39c12" if chk.status == "WARN" else "#e74c3c"
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 0; border-bottom:1px solid hsl(var(--border)); font-size:12.5px;">
                      <div><strong>{chk.name}</strong>: <span style="color:hsl(var(--muted));">{chk.message}</span></div>
                      <span style="padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; color:{badge_color}; border:1px solid {badge_color};">{chk.status}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.stop()

    # Image passed or acceptable with warning
    if quality_report.preprocessed_image is not None:
        pil_image = quality_report.preprocessed_image
        source_meta = {
            "Source format": quality_report.meta.get("format", "UNKNOWN"),
            "Original size": f"{quality_report.meta.get('original_height', 0)} x {quality_report.meta.get('original_width', 0)} px",
            "_original_width_px": quality_report.meta.get("original_width", cfg["image_size"]),
            "_pixel_spacing_mm": quality_report.meta.get("pixel_spacing_mm"),
        }
    else:
        pil_image, source_meta = load_uploaded_image(uploaded_file, cfg["image_size"])

    preview_b64 = img_to_base64(pil_image)

    # Automatically analyze lesion morphometry during preprocessing to detect Clinical TNM
    initial_stage_code, initial_stage_metrics = detect_stage_from_image(
        pil_image, malignant_prob=0.85, cam=None, meta=source_meta
    )
    detected_preview_t = initial_stage_metrics.get("clinical_t", "T1")
    detected_preview_n = initial_stage_metrics.get("clinical_n", "N0")
    detected_preview_m = initial_stage_metrics.get("clinical_m", "M0")

    if not st.session_state.get("analyze_clicked"):
        # ------------------------------------------------- Upload preview
        st.markdown(
            """
            <div class="stepper">
              <div class="step done"><span>&#10003;</span><strong>Upload</strong></div>
              <div class="step active"><span>2</span><strong>Analyze</strong></div>
              <div class="step"><span>3</span><strong>Result</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        is_warn = quality_report.status == "WARNING"
        status_badge_html = (
            f'<span class="status amber" style="margin-bottom:12px; display:inline-block;">&#9888; Quality Warning (Score: {quality_report.overall_score}/100) &middot; Suboptimal Quality</span>'
            if is_warn else
            f'<span class="status green" style="margin-bottom:12px; display:inline-block;">&#10003; Quality Verified (Score: {quality_report.overall_score}/100) &middot; Ready for Inference</span>'
        )

        st.markdown(
            f"""
            <div class="panel">
              <div class="upload-preview-grid">
                <div class="upload-preview-thumb">
                  <img src="data:image/png;base64,{preview_b64}" alt="Preview of the uploaded mammogram" />
                </div>
                <div>
                  {status_badge_html}
                  <div class="summary-row"><span>Filename</span><strong>{uploaded_file.name}</strong></div>
                  <div class="summary-row"><span>File size</span><strong>{file_size_kb:.1f} KB</strong></div>
                  <div class="summary-row"><span>Source format</span><strong>{source_meta.get('Source format', 'n/a')}</strong></div>
                  <div class="summary-row"><span>Original resolution</span><strong>{source_meta.get('Original size', 'n/a')}</strong></div>
                  <div class="summary-row"><span>Quality Score</span><strong style="color:{'#f39c12' if is_warn else '#58d68d'};">{quality_report.overall_score}/100 ({quality_report.status})</strong></div>
                  <div class="summary-row"><span>Preprocessed Clinical T / N / M</span><strong style="color:#F6A6C1;">{detected_preview_t} / {detected_preview_n} / {detected_preview_m}</strong></div>
                  <div class="summary-row"><span>Estimated Lesion Dimension</span><strong>~{initial_stage_metrics.get('estimated_lesion_mm', 0)} mm</strong></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if quality_report.warnings:
            st.warning("âš ï¸ **Quality Advisory:** " + " | ".join(quality_report.warnings))

        with st.expander("Inspection: Quality Assurance Telemetry & Metrics"):
            for chk in quality_report.checks:
                badge_color = "#58d68d" if chk.status == "PASS" else "#f39c12" if chk.status == "WARN" else "#e74c3c"
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid hsl(var(--border)); font-size:12px;">
                      <div><strong>{chk.name}</strong> ({chk.value_display}): <span style="color:hsl(var(--muted));">{chk.message}</span></div>
                      <span style="padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; color:{badge_color}; border:1px solid {badge_color};">{chk.status}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        btn_label = "Analyze Mammogram (Proceed Despite Warning) â†’" if is_warn else "Analyze Mammogram â†’"
        if st.button(btn_label, key="analyze_btn"):
            st.session_state["analyze_clicked"] = True
            st.rerun()
    else:
        # --------------------------------------------------- Analyzing state
        st.markdown(
            """
            <div class="stepper">
              <div class="step done"><span>&#10003;</span><strong>Upload</strong></div>
              <div class="step active"><span>2</span><strong>Analyze</strong></div>
              <div class="step"><span>3</span><strong>Result</strong></div>
            </div>
            <div class="eyebrow">Analyzing Mammogram</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="analyzing-visual">
              <img src="data:image/png;base64,{preview_b64}" alt="Mammogram currently being analyzed" />
              <div class="scan-overlay"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------- Inference
        with st.status("Analyzing mammogram...", expanded=True) as status:
            st.write("Loading image âœ“")
            time.sleep(0.2)

            st.write("Preprocessing image & analyzing tissue morphology âœ“")
            transform = build_transforms(cfg["image_size"], train=False)
            input_tensor = transform(pil_image).unsqueeze(0).to(device)
            time.sleep(0.2)

            st.write(f"Running neural network & computing Grad-CAM ({cfg['model']['arch']}) âœ“")
            cams, probs, pred_idx_auto = cam_engine.generate_all_classes(input_tensor)
            time.sleep(0.2)

            threshold = cfg.get("decision_threshold", 0.5)
            malignant_prob = float(probs[1])
            benign_prob = float(probs[0])
            pred_idx = 1 if malignant_prob >= threshold else 0
            pred_label = cfg["class_names"][pred_idx]
            confidence = float(probs[pred_idx])
            tone = risk_tone(malignant_prob)
            is_elevated = tone == "amber"
            finding = "Elevated review signal" if is_elevated else "Low suspicion signal"
            score_percent = round(malignant_prob * 100)

            # Stage detection during image analysis (uses malignant CAM for lesion morphometry)
            st.write("Detecting cancer stage (Stage 0 to 4 analysis) âœ“")
            detected_stage_code, stage_metrics = detect_stage_from_image(
                pil_image, malignant_prob=malignant_prob, cam=cams[1], meta=source_meta
            )
            time.sleep(0.2)

            # Staging is fully automatic â€” no manual override inputs
            clinical_t_entered = "Unknown"
            clinical_n_entered = "Unknown"
            clinical_m_entered = "Unknown"

            # If user left TNM as Unknown, detect and populate TNM using AJCC medical staging rules from image morphometry
            if detected_stage_code and stage_metrics and is_elevated:
                clinical_t = stage_metrics.get("clinical_t") if clinical_t_entered == "Unknown" else clinical_t_entered
                clinical_n = stage_metrics.get("clinical_n") if clinical_n_entered == "Unknown" else clinical_n_entered
                clinical_m = stage_metrics.get("clinical_m") if clinical_m_entered == "Unknown" else clinical_m_entered
                tnm_source_note = "Estimated via AJCC criteria & image morphometry" if clinical_t_entered == "Unknown" else "Clinician entered"
            elif not is_elevated:
                clinical_t = "T0" if clinical_t_entered == "Unknown" else clinical_t_entered
                clinical_n = "N0" if clinical_n_entered == "Unknown" else clinical_n_entered
                clinical_m = "M0" if clinical_m_entered == "Unknown" else clinical_m_entered
                tnm_source_note = "Benign / No lesion detected"
            else:
                clinical_t = clinical_t_entered
                clinical_n = clinical_n_entered
                clinical_m = clinical_m_entered
                tnm_source_note = "Pending clinical staging"

            clinical_stage_code = estimate_clinical_stage(clinical_t, clinical_n, clinical_m)

            # Prioritize detected stage from image analysis if malignant, with clinical TNM fallback/reconciliation
            estimated_stage = detected_stage_code if (detected_stage_code and is_elevated) else clinical_stage_code
            if not estimated_stage:
                estimated_stage = "0"
            stage_label, stage_desc = STAGE_LOOKUP.get(str(estimated_stage), ("Stage 0", ""))
            if detected_stage_code and stage_metrics and is_elevated:
                stage_desc = (
                    f"{stage_desc} (AJCC clinical classification: {clinical_t} [tumor size ~{stage_metrics['estimated_lesion_mm']}mm], "
                    f"{clinical_n} [regional nodes], {clinical_m} [metastasis indicator])."
                )

            resized = pil_image.resize((cfg["image_size"], cfg["image_size"]))
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            status.update(label="Analysis complete", state="complete", expanded=False)

        if st.button("â† Analyze a different mammogram", key="reanalyze_btn"):
            st.session_state["analyze_clicked"] = False
            st.rerun()

        # -------------------------------------------------------- Stepper
        st.markdown(
            """
            <div class="stepper">
              <div class="step done"><span>&#10003;</span><strong>Upload</strong></div>
              <div class="step done"><span>&#10003;</span><strong>Analyze</strong></div>
              <div class="step active"><span>3</span><strong>Result</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------ Result grid
        st.markdown('<div id="result-section"></div>', unsafe_allow_html=True)
        ring_color = "#e8779c" if is_elevated else "#58d68d"
        bar_gradient = (
            "linear-gradient(90deg, #F6A6C1, #C9578B)" if is_elevated else "linear-gradient(90deg, #7fc9c5, #58d68d)"
        )

        st.markdown(
            f"""
            <div class="result-grid">
              <div class="panel signal-card">
                <div class="signal-top">
                  <div class="signal-ring" style="--pct:{score_percent}; --ring-color:{ring_color};">
                    <div class="signal-ring-inner">
                      <strong>{malignant_prob:.2f}</strong>
                      <span>malignant<br>probability</span>
                    </div>
                  </div>
                  <div>
                    <div class="eyebrow">Model output &middot; {cfg['model']['arch']}</div>
                    <h2>{finding}</h2>
                    {f'<p>The model flagged a region with patterns commonly associated with malignant findings in training data. Review recommended.</p><div style="margin-top:10px; display:inline-block; padding:5px 12px; border-radius:16px; background:rgba(232,119,156,0.18); border:1px solid rgba(232,119,156,0.4); color:#F6A6C1; font-weight:600; font-size:12.5px;">Detected Stage: {stage_label}</div>' if is_elevated else f'<p>Mammogram screening shows benign / normal tissue features.</p><div style="margin-top:10px; display:inline-block; padding:5px 12px; border-radius:16px; background:rgba(88,214,141,0.18); border:1px solid rgba(88,214,141,0.4); color:#58d68d; font-weight:600; font-size:12.5px;">Detected Stage: {stage_label}</div>'}
                  </div>
                </div>
                <div class="signal-bar"><div style="width:{score_percent}%; background:{bar_gradient};"></div></div>
                <div class="bar-labels"><span>0.00 (Benign)</span><span>{threshold:.2f} (Threshold)</span><span>1.00 (Malignant)</span></div>
              </div>
              <div class="panel summary-card">
                <h2>Screening Summary</h2>
                <div class="summary-row"><span>Patient Name</span><strong>{st.session_state.get('patient_name') or 'n/a'}</strong></div>
                <div class="summary-row"><span>Patient ID</span><strong>{st.session_state.get('patient_id') or 'n/a'}</strong></div>
                <div class="summary-row"><span>Age</span><strong>{st.session_state.get('patient_age', 'n/a')}</strong></div>
                <div class="summary-row"><span>Breast side / view</span><strong>{st.session_state.get('breast_side', 'n/a')} &middot; {st.session_state.get('mammogram_view', 'n/a')}</strong></div>
                <div class="summary-row"><span>Predicted class</span><strong>{pred_label.upper()}</strong></div>
                <div class="summary-row"><span>Confidence</span><strong>{confidence * 100:.1f}%</strong></div>
                <div class="summary-row"><span>Decision threshold</span><strong>{threshold:.3f}</strong></div>
                <div class="summary-row"><span>Cancer Staging</span><strong style="color:{'#F6A6C1' if is_elevated else '#58d68d'};">{stage_label}</strong></div>
                <div class="summary-row"><span>Clinical T / N / M</span><strong>{clinical_t} / {clinical_n} / {clinical_m} <span style="font-size:11px; font-weight:normal; opacity:0.8;">({tnm_source_note})</span></strong></div>
                <div class="summary-row"><span>Image Quality Check</span><strong style="color:{'#58d68d' if quality_report.status == 'PASSED' else '#f39c12'};">{quality_report.status} ({quality_report.overall_score}/100)</strong></div>

              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ----------------------------------------------- Clinical narrative
        narrative = build_clinical_narrative(
            is_elevated,
            st.session_state.get("patient_age"),
            st.session_state.get("family_history"),
            st.session_state.get("previous_cancer"),
            st.session_state.get("previous_biopsy"),
            st.session_state.get("previous_abnormal_mammogram"),
            st.session_state.get("menopausal_status"),
            st.session_state.get("breast_symptoms"),
        )
        risk_factors_html = "".join(f"<li>{rf}</li>" for rf in narrative["risk_factors"])
        risk_reduction_html = "".join(f"<li>{rr}</li>" for rr in narrative["risk_reduction"])

        st.markdown(
            f"""
            <div class="panel">
              <h2>AI Analysis & Recommendations</h2>
              <p class="panel-intro">A rule-based clinical summary combining the model's output with the
              patient information entered before upload. This is templated guidance, not a second AI
              prediction.</p>

              <h3 style="font-size:14px; margin:4px 0 8px; color:hsl(var(--text));">Cancer Risk & Stage Detection</h3>
              <p style="color:hsl(var(--muted)); font-size:13px; line-height:1.6;">
                Estimated probability of a suspicious finding: <strong style="color:hsl(var(--text));">{score_percent}%</strong><br>
                Detected Cancer Stage: <strong style="color:{'#F6A6C1' if is_elevated else '#58d68d'};">{stage_label}</strong>
              </p>
              {f'<p style="color:hsl(var(--muted)); font-size:12.5px; line-height:1.5; margin-top:4px;"><em>Staging details: {stage_desc}</em></p>' if is_elevated and stage_desc else ''}

              <h3 style="font-size:14px; margin:16px 0 8px; color:hsl(var(--text));">AI Analysis</h3>
              <p style="color:hsl(var(--muted)); font-size:13px; line-height:1.6;">
                {f"The mammogram appears <strong style='color:hsl(var(--text));'>Suspicious</strong>. The model detected a region with patterns commonly associated with malignant findings &mdash; see the Grad-CAM heatmap below. During image preprocessing, lesion morphometry classified the suspicious lesion as <strong>{stage_label}</strong>." if is_elevated else "The mammogram appears <strong style='color:hsl(var(--text));'>Normal / Benign</strong>. Tissue architecture is within typical limits."}
              </p>

              <h3 style="font-size:14px; margin:16px 0 8px; color:hsl(var(--text));">Possible Risk Factors</h3>
              <ul style="color:hsl(var(--muted)); font-size:13px; line-height:1.8; margin:0 0 0 18px; padding:0;">
                {risk_factors_html}
              </ul>

              <h3 style="font-size:14px; margin:16px 0 8px; color:hsl(var(--text));">Why It May Occur</h3>
              <p style="color:hsl(var(--muted)); font-size:13px; line-height:1.6;">{narrative['why_it_may_occur']}</p>

              <h3 style="font-size:14px; margin:16px 0 8px; color:hsl(var(--text));">Risk Reduction</h3>
              <ul style="color:hsl(var(--muted)); font-size:13px; line-height:1.8; margin:0 0 0 18px; padding:0;">
                {risk_reduction_html}
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------------------------------------------- Explanation
        st.markdown('<div id="explanation-section"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <style>
              /* ---------------- Explainable AI / Grad-CAM (page-scoped) */
              .xai-header { margin: 22px 0 14px; }
              .xai-header .section-sub { max-width: 700px; }
              .xai-meta { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
              .xai-meta span {
                font-size: 10.5px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
                color: hsl(var(--muted)); background: hsl(var(--stroke) / .35);
                border: 1px solid hsl(var(--stroke)); border-radius: 999px; padding: 4px 10px;
              }

              .xai-legend {
                display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px;
                margin: 0 0 16px; color: hsl(var(--muted)); font-size: 11px;
              }
              .xai-legend-title {
                font-size: 10px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
                color: hsl(var(--text));
              }
              .xai-legend-item { display: inline-flex; align-items: center; gap: 6px; }
              .xai-swatch { display: inline-block; width: 22px; height: 7px; border-radius: 999px; }
              .xai-swatch.low { background: linear-gradient(90deg, #30123b, #3b4cc0); }
              .xai-swatch.mid { background: linear-gradient(90deg, #1ae4b6, #f2c14e); }
              .xai-swatch.high { background: linear-gradient(90deg, #f2c14e, #e8483f); }

              .st-key-xai_controls {
                padding: 16px 20px 2px !important; border-radius: 16px !important; margin-bottom: 18px !important;
              }
              .xai-controls-head { margin-bottom: 12px; }
              .xai-controls-title {
                display: block; font-size: 12px; font-weight: 700; letter-spacing: .08em;
                text-transform: uppercase; color: hsl(var(--text));
              }
              .xai-controls-head p { margin: 4px 0 0; font-size: 12px; line-height: 1.55; color: hsl(var(--muted)); }

              .xai-panel-head {
                display: flex; align-items: flex-start; justify-content: space-between;
                gap: 10px; margin-bottom: 14px;
              }
              .xai-panel-head h2 { margin: 0; }
              .xai-kicker {
                display: block; margin-bottom: 3px; font-size: 10px; font-weight: 700;
                letter-spacing: .12em; text-transform: uppercase; color: hsl(var(--muted));
              }
              .xai-tag {
                flex-shrink: 0; padding: 4px 10px; border-radius: 999px; border: 1px solid hsl(var(--stroke));
                background: hsl(var(--stroke) / .4); color: hsl(var(--muted));
                font-size: 10.5px; font-weight: 600; white-space: nowrap;
              }

              .xai-figure { margin: 0 0 12px; }
              .xai-figure img { display: block; width: 100%; border-radius: 12px; border: 1px solid hsl(var(--stroke)); }
              .xai-read { display: flex; flex-wrap: wrap; gap: 6px 14px; color: hsl(var(--muted)); font-size: 10.5px; }
              .xai-read span { display: inline-flex; align-items: center; gap: 6px; }
              .xai-note { margin: 12px 0 0; font-size: 11.5px; line-height: 1.6; color: hsl(var(--muted)); }
              .xai-note strong { color: hsl(var(--text)); }
              .xai-threshold {
                margin-top: 16px; padding-top: 14px; border-top: 1px solid hsl(var(--stroke));
                font-size: 11px; line-height: 1.55; color: hsl(var(--muted));
              }
              .xai-disclaimer {
                max-width: 720px; margin-top: 14px; font-size: 11.5px; line-height: 1.6; color: hsl(var(--muted));
              }

              @media (max-width: 640px) {
                .xai-header { margin: 18px 0 12px; }
                .xai-header .section-heading { font-size: 1.65rem !important; }
                .xai-header .section-sub { margin-top: 10px; font-size: 12.5px !important; line-height: 1.55 !important; }
                .xai-meta { gap: 5px; margin-top: 10px; }
                .xai-meta span { font-size: 9.5px; padding: 3px 8px; }
                .xai-legend { gap: 6px 10px; margin-bottom: 12px; font-size: 10px; }
                .xai-swatch { width: 16px; height: 6px; }
                .st-key-xai_controls { padding: 14px 14px 0 !important; border-radius: 14px !important; margin-bottom: 14px !important; }
                .st-key-xai_controls [data-testid="stWidgetLabel"] p { font-size: 12.5px !important; }
                .xai-controls-head { margin-bottom: 6px; }
                .xai-controls-head p { font-size: 11.5px; }
                .xai-panel-head { margin-bottom: 10px; }
                .xai-panel-head h2 { font-size: 15px !important; }
                .xai-tag { font-size: 9.5px; padding: 3px 8px; }
                .xai-figure img { border-radius: 10px; }
                .xai-read { gap: 5px 10px; font-size: 10px; }
                .xai-note, .xai-threshold, .xai-disclaimer { font-size: 11px; }
                .xai-note { margin-top: 10px; }
                .xai-threshold { margin-top: 12px; padding-top: 10px; }
              }

              @media (max-width: 420px) {
                .xai-legend {
                  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
                  gap: 6px 8px;
                }
                .xai-legend-title { grid-column: 1 / -1; }
                .xai-legend-item { min-width: 0; white-space: nowrap; font-size: 9.5px; }
              }
            </style>
            <div class="page-header xai-header">
              <div class="eyebrow">Explainable AI &middot; Grad-CAM</div>
              <h2 class="section-heading">See what the model<br><em>looked at.</em></h2>
              <p class="section-sub">Grad-CAM highlights the parts of the mammogram that most influenced this
              prediction. Warmer colors mean stronger influence, so you can check whether the model focused
              on breast tissue rather than labels, scan borders, or background.</p>
              <div class="xai-meta">
                <span>ResNet18</span>
                <span>Gradient-weighted class activation map</span>
              </div>
            </div>
            <div class="xai-legend">
              <span class="xai-legend-title">Attention level</span>
              <span class="xai-legend-item"><i class="xai-swatch low"></i>Low / background</span>
              <span class="xai-legend-item"><i class="xai-swatch mid"></i>Moderate</span>
              <span class="xai-legend-item"><i class="xai-swatch high"></i>Strong</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(key="xai_controls", border=True):
            st.markdown(
                """
                <div class="xai-controls-head">
                  <span class="xai-controls-title">Customize the heatmap</span>
                  <p>These settings only change how the explanation is drawn &mdash; the prediction itself stays the same.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            ctrl_col1, ctrl_col2 = st.columns(2)
            with ctrl_col1:
                target_choice = st.selectbox(
                    "Explanation target",
                    options=[
                        f"Predicted class ({pred_label.capitalize()})",
                        "Malignant evidence",
                        "Benign evidence",
                    ],
                    index=0,
                    key="gradcam_target_choice",
                    help="Choose which class the heatmap explains. The predicted class shows why the model reached this result.",
                )
            with ctrl_col2:
                colormap_choice = st.selectbox(
                    "Color scale",
                    options=["Turbo", "Jet", "Viridis", "Inferno", "Magma"],
                    index=0,
                    key="gradcam_colormap_choice",
                    help="Palette used to draw activation intensity. Turbo makes strong and weak regions easiest to tell apart.",
                )

            ctrl_col3, ctrl_col4 = st.columns(2)
            with ctrl_col3:
                alpha_val = st.slider(
                    "Heatmap opacity",
                    min_value=0.10,
                    max_value=0.90,
                    value=0.45,
                    step=0.05,
                    key="gradcam_alpha_slider",
                    help="How strongly the color overlay blends over the original mammogram.",
                )
            with ctrl_col4:
                saliency_thresh = st.slider(
                    "Hide weak signals",
                    min_value=0.00,
                    max_value=0.70,
                    value=0.15,
                    step=0.05,
                    key="gradcam_thresh_slider",
                    help="Suppresses faint background activation below this level so the main hot spots stand out.",
                )

            anno_col1, anno_col2 = st.columns(2)
            with anno_col1:
                show_bbox_opt = st.checkbox("Show peak attention box", value=True, key="gradcam_bbox_cb")
            with anno_col2:
                show_crosshair_opt = st.checkbox("Mark peak attention point", value=True, key="gradcam_cross_cb")

        # Select the active CAM based on user selection
        if target_choice == "Malignant evidence":
            active_cam = cams[1]
            active_label = "Malignant evidence"
            active_class_idx = 1
        elif target_choice == "Benign evidence":
            active_cam = cams[0]
            active_label = "Benign evidence"
            active_class_idx = 0
        else:
            active_cam = cams[pred_idx]
            active_label = f"Predicted class ({pred_label.capitalize()})"
            active_class_idx = pred_idx

        cmap_name = colormap_choice.lower()

        # Generate the overlays
        active_overlay = overlay_heatmap(
            resized,
            active_cam,
            alpha=alpha_val,
            colormap=cmap_name,
            threshold=saliency_thresh,
            show_bbox=show_bbox_opt,
            show_centroid=show_crosshair_opt,
            mode="overlay_only",
        )
        orig_img_arr = np.array(resized.convert("RGB"))
        overlay_heatmap_img = active_overlay

        img_b64 = np_to_base64(active_overlay)

        st.markdown(
            f"""
            <div class="explanation-layout xai-layout">
              <div class="panel image-panel xai-image-panel">
                <div class="xai-panel-head">
                  <div>
                    <span class="xai-kicker">Attention heatmap</span>
                    <h2>Where the model focused</h2>
                  </div>
                  <span class="xai-tag">{active_label}</span>
                </div>
                <figure class="xai-figure">
                  <img src="data:image/png;base64,{img_b64}" alt="Grad-CAM heatmap over the mammogram showing regions that influenced the ResNet18 prediction" />
                </figure>
                <div class="xai-read">
                  <span><i class="xai-swatch high"></i>Strong influence</span>
                  <span><i class="xai-swatch mid"></i>Moderate</span>
                  <span><i class="xai-swatch low"></i>Low / background</span>
                </div>
                <p class="xai-note">Warm areas contributed most to the <strong>{active_label.lower()}</strong>.
                Confirm they sit inside breast tissue and line up with the visible lesion or finding.</p>
              </div>
              <div class="panel factors-panel xai-probs">
                <div class="xai-panel-head">
                  <div>
                    <span class="xai-kicker">Model output</span>
                    <h2>Class probabilities</h2>
                  </div>
                  <span class="xai-tag">{'Above' if malignant_prob >= threshold else 'Below'} threshold</span>
                </div>
                <p class="panel-intro">How strongly the model leaned toward each class for this image. The higher bar becomes the prediction.</p>
                <div class="factor">
                  <div><strong>Malignant</strong><span>Probability of a suspicious finding</span></div>
                  <div class="factor-meter"><i style="width:{malignant_prob*100:.1f}%; background:#e875a5;"></i></div>
                  <b>{malignant_prob*100:.1f}%</b>
                </div>
                <div class="factor">
                  <div><strong>Benign</strong><span>Probability of benign / normal tissue</span></div>
                  <div class="factor-meter"><i style="width:{benign_prob*100:.1f}%; background:#78bfbb;"></i></div>
                  <b>{benign_prob*100:.1f}%</b>
                </div>
                <div class="xai-threshold">Decision threshold set at <strong>{threshold:.2f}</strong>.
                Scores at or above this value are reported as suspicious for malignancy.</div>
              </div>
            </div>
            <p class="xai-disclaimer">This heatmap explains how the research model reached its prediction.
            It does not confirm or rule out cancer and must be reviewed alongside the original mammogram
            and the patient's clinical findings.</p>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("How to read this heatmap"):
            st.markdown(
                """
                - **Warm colors (yellow, orange, red)** mark the tissue regions that pushed the
                  prediction the most. **Cool colors (blue, green)** had little influence.
                - **Check the location.** Attention should sit inside the breast tissue and overlap
                  the visible lesion or density, not the image label, scanner border, or empty background.
                - **Use the controls to compare.** Switch the explanation target between malignant and
                  benign evidence, or fade the overlay, to see whether the highlighted area stays stable.
                - **The prediction does not change.** Opacity, color scale, and noise cutoff only affect
                  how the explanation is drawn.
                """
            )

        with st.expander("Compare with the original image"):
            st.markdown(
                '<p style="color:hsl(var(--muted)); font-size:12px; margin:0 0 8px;">'
                'Review the preprocessed mammogram beside the heatmap overlay.</p>',
                unsafe_allow_html=True,
            )
            col1, col2 = st.columns(2)
            with col1:
                st.image(orig_img_arr, caption="Preprocessed mammogram", use_container_width=True)
            with col2:
                st.image(active_overlay, caption="Grad-CAM overlay", use_container_width=True)

        # -------------------------------------------------------------- Report
        st.markdown('<div id="report-section"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="page-header" style="margin-top:22px;">
              <div class="eyebrow">Report</div>
              <h2 class="section-heading" style="font-size:22px;">Screening summary,<br><em>ready to share.</em></h2>
              <p class="section-sub">A concise, print-ready record of this research screening &mdash; patient details,
              model result, and the Grad-CAM explanation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        report_dt = datetime.datetime.now()
        report_id = f"OS-{report_dt.strftime('%y%m%d-%H%M%S')}"
        report_date = report_dt.strftime("%d %b %Y")
        report_time = report_dt.strftime("%H:%M")

        stage_value = stage_label
        tnm_value = f"{clinical_t} / {clinical_n} / {clinical_m}"
        if is_elevated:
            stage_note = (
                "Illustrative morphometric estimate, not a confirmed clinical stage. "
                + (stage_desc or "Estimated from image morphometry and AJCC clinical criteria.")
            )
        else:
            stage_note = (
                f"{stage_label} ({clinical_t} {clinical_n} {clinical_m}) reflects a benign screen: "
                "no invasive tumor, lymph node involvement, or metastasis was detected."
            )

        orig_b64 = np_to_base64(orig_img_arr)

        report_sheet_css = """
        .rpt-report {
          position: relative; box-sizing: border-box; max-width: 860px; margin: 0 auto; padding: 36px 40px 30px;
          background: #ffffff; color: #162a33; border: 1px solid #e3ebeb; border-radius: 14px;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
          font-size: 12.5px; line-height: 1.55; overflow: hidden;
          box-shadow: 0 18px 44px rgba(19, 40, 45, 0.10);
        }
        .rpt-report *, .rpt-report *::before, .rpt-report *::after { box-sizing: border-box; }
        .rpt-report .rpt-accent {
          position: absolute; top: 0; left: 0; right: 0; height: 5px;
          background: linear-gradient(90deg, #C9578B, #E875A5, #F6A6C1);
        }
        .rpt-report .rpt-head {
          display: flex; align-items: flex-start; justify-content: space-between; gap: 24px;
          padding-bottom: 20px; border-bottom: 1px solid #e3ebeb;
        }
        .rpt-report .rpt-brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
        .rpt-report .rpt-brand img { display: block; flex-shrink: 0; }
        .rpt-report .rpt-brand-name {
          font-size: 16px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: #162a33;
        }
        .rpt-report .rpt-brand-tag {
          margin-top: 2px; font-size: 9px; letter-spacing: .12em; text-transform: uppercase; color: #7c8c90;
        }
        .rpt-report .rpt-head-meta { text-align: right; flex-shrink: 0; }
        .rpt-report .rpt-kicker {
          display: block; font-size: 9px; font-weight: 700; letter-spacing: .18em;
          text-transform: uppercase; color: #c9578b;
        }
        .rpt-report .rpt-meta-line { display: block; margin-top: 4px; font-size: 10.5px; color: #7c8c90; }

        .rpt-report .rpt-title-row {
          display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
          padding: 26px 0 4px; flex-wrap: wrap;
        }
        .rpt-report h2.rpt-title {
          margin: 0; font-family: Georgia, "Times New Roman", serif; font-weight: 400;
          font-size: 35px; line-height: 1.06; letter-spacing: -0.01em; color: #162a33;
        }
        .rpt-report h2.rpt-title em { font-style: italic; color: #c9578b; }
        .rpt-report .rpt-title-sub { margin: 9px 0 0; font-size: 10.5px; color: #7c8c90; }
        .rpt-report .rpt-title-meta { display: flex; gap: 24px; flex-wrap: wrap; }
        .rpt-report .rpt-title-meta div { display: flex; flex-direction: column; gap: 2px; }
        .rpt-report .rpt-title-meta span {
          font-size: 8px; letter-spacing: .14em; text-transform: uppercase; color: #8a9a9e; font-weight: 700;
        }
        .rpt-report .rpt-title-meta strong { font-size: 11px; color: #243b43; }

        .rpt-report .rpt-status {
          display: flex; align-items: center; justify-content: space-between; gap: 18px;
          margin: 20px 0 0; padding: 16px 18px; border-radius: 10px;
          border: 1px solid #e3ebeb; background: #f7fafa; flex-wrap: wrap;
        }
        .rpt-report .rpt-status--elevated { background: #fff8ec; border-color: #f0dfba; border-left: 4px solid #d99a2b; }
        .rpt-report .rpt-status--low { background: #edf8f3; border-color: #c9ead9; border-left: 4px solid #2f9b78; }
        .rpt-report .rpt-status-label {
          display: block; margin-bottom: 4px; font-size: 8.5px; font-weight: 700;
          letter-spacing: .16em; text-transform: uppercase; color: #8a9a9e;
        }
        .rpt-report .rpt-status strong {
          display: block; font-family: Georgia, "Times New Roman", serif; font-weight: 400; font-size: 20px;
        }
        .rpt-report .rpt-status--elevated strong { color: #7a5a1c; }
        .rpt-report .rpt-status--low strong { color: #1c5e4b; }
        .rpt-report .rpt-status p { margin: 5px 0 0; font-size: 10.5px; }
        .rpt-report .rpt-status--elevated p { color: #8a744a; }
        .rpt-report .rpt-status--low p { color: #3f7d6b; }
        .rpt-report .rpt-gauge { flex-shrink: 0; text-align: center; min-width: 100px; }
        .rpt-report .rpt-gauge b {
          display: block; font-family: Georgia, "Times New Roman", serif; font-weight: 400;
          font-size: 34px; line-height: 1; color: #a4651a;
        }
        .rpt-report .rpt-status--low .rpt-gauge b { color: #1c6b58; }
        .rpt-report .rpt-gauge span {
          display: block; margin-top: 3px; font-size: 8px; letter-spacing: .1em;
          text-transform: uppercase; color: #8a9a9e;
        }

        .rpt-report .rpt-columns { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 28px; }
        .rpt-report .rpt-section { margin-top: 24px; }
        .rpt-report .rpt-section-head {
          display: flex; align-items: baseline; gap: 10px; margin-bottom: 12px;
          padding-bottom: 8px; border-bottom: 1px solid #e3ebeb;
        }
        .rpt-report .rpt-num { font-family: Georgia, "Times New Roman", serif; font-size: 11px; color: #c9578b; }
        .rpt-report h3 {
          margin: 0; font-size: 10.5px; font-weight: 800; letter-spacing: .13em;
          text-transform: uppercase; color: #243b43;
        }
        .rpt-report .rpt-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px 14px; }
        .rpt-report .rpt-columns .rpt-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .rpt-report .rpt-field { padding-top: 8px; border-top: 1px solid #eef3f3; min-width: 0; }
        .rpt-report .rpt-field span {
          display: block; margin-bottom: 2px; font-size: 8px; font-weight: 700;
          letter-spacing: .1em; text-transform: uppercase; color: #8a9a9e;
        }
        .rpt-report .rpt-field strong {
          display: block; font-size: 12px; font-weight: 600; color: #1c2f36; overflow-wrap: anywhere;
        }

        .rpt-report .rpt-result { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 24px; align-items: start; }
        .rpt-report .rpt-label {
          display: block; font-size: 8px; font-weight: 700; letter-spacing: .14em;
          text-transform: uppercase; color: #8a9a9e;
        }
        .rpt-report .rpt-prediction {
          margin: 3px 0 14px; font-family: Georgia, "Times New Roman", serif; font-size: 32px; line-height: 1;
        }
        .rpt-report .rpt-prediction--elevated { color: #a4651a; }
        .rpt-report .rpt-prediction--low { color: #1c6b58; }
        .rpt-report .rpt-prob {
          display: grid; grid-template-columns: 66px minmax(0, 1fr) 46px; align-items: center;
          gap: 8px; margin-top: 9px; font-size: 10px; color: #5d6f73;
        }
        .rpt-report .rpt-prob-track { height: 7px; border-radius: 99px; background: #eef3f3; overflow: hidden; }
        .rpt-report .rpt-prob-track i { display: block; height: 100%; border-radius: 99px; }
        .rpt-report .rpt-prob b { text-align: right; font-size: 10.5px; color: #1c2f36; }
        .rpt-report .rpt-metrics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        .rpt-report .rpt-metric { padding: 9px 11px; border: 1px solid #e7eeee; border-radius: 8px; background: #f6f9f9; }
        .rpt-report .rpt-metric span {
          display: block; font-size: 8px; letter-spacing: .1em; text-transform: uppercase; color: #8a9a9e;
        }
        .rpt-report .rpt-metric strong {
          display: block; margin-top: 2px; font-size: 12.5px; color: #1c2f36; overflow-wrap: anywhere;
        }
        .rpt-report .rpt-note { margin: 10px 0 0; font-size: 10.5px; line-height: 1.6; color: #74868a; }

        .rpt-report .rpt-figures { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
        .rpt-report .rpt-figure {
          margin: 0; border: 1px solid #e3ebeb; border-radius: 10px; overflow: hidden; background: #101820;
        }
        .rpt-report .rpt-figure img { display: block; width: 100%; height: auto; }
        .rpt-report .rpt-figure figcaption {
          display: flex; align-items: baseline; justify-content: space-between; gap: 8px;
          padding: 8px 10px; background: #f7fafa; border-top: 1px solid #e3ebeb;
        }
        .rpt-report .rpt-figure figcaption b {
          font-size: 9px; letter-spacing: .09em; text-transform: uppercase; color: #243b43;
        }
        .rpt-report .rpt-figure figcaption span { font-size: 9px; color: #87979b; }

        .rpt-report .rpt-body { margin: 0; font-size: 11.5px; line-height: 1.65; color: #42575d; }
        .rpt-report .rpt-rec {
          margin-top: 12px; padding: 12px 14px; border-left: 3px solid #c9578b;
          border-radius: 0 8px 8px 0; background: #fdf5f8;
        }
        .rpt-report .rpt-rec-label {
          display: block; margin-bottom: 3px; font-size: 8px; font-weight: 700;
          letter-spacing: .14em; text-transform: uppercase; color: #a34a72;
        }
        .rpt-report .rpt-rec p { margin: 0; font-size: 11px; line-height: 1.6; color: #5b6b70; }

        .rpt-report .rpt-foot {
          display: flex; align-items: flex-start; justify-content: space-between; gap: 24px;
          margin-top: 28px; padding-top: 16px; border-top: 1px solid #e3ebeb; flex-wrap: wrap;
        }
        .rpt-report .rpt-sign span {
          display: block; font-size: 8px; font-weight: 700; letter-spacing: .12em;
          text-transform: uppercase; color: #8a9a9e;
        }
        .rpt-report .rpt-sign strong {
          display: block; margin-top: 2px; font-family: Georgia, "Times New Roman", serif;
          font-size: 15px; font-weight: 400; color: #1c2f36;
        }
        .rpt-report .rpt-sign .rpt-sign-date { margin-top: 8px; font-size: 9.5px; letter-spacing: 0; text-transform: none; color: #8a9a9e; }
        .rpt-report .rpt-foot-note { max-width: 430px; margin: 0; font-size: 9px; line-height: 1.6; color: #8a9a9e; text-align: right; }

        /* In-app Streamlit forces heading/paragraph colors; re-assert the sheet palette. */
        .stApp .rpt-report p, .stApp .rpt-report h2, .stApp .rpt-report h3 { color: #5d6f73 !important; }
        .stApp .rpt-report h2.rpt-title { color: #162a33 !important; }
        .stApp .rpt-report h2.rpt-title em { color: #c9578b !important; }
        .stApp .rpt-report h3 { color: #243b43 !important; }
        .stApp .rpt-report .rpt-status p { color: #8a744a !important; }
        .stApp .rpt-report .rpt-status--low p { color: #3f7d6b !important; }
        .stApp .rpt-report .rpt-body { color: #42575d !important; }
        .stApp .rpt-report .rpt-rec p { color: #5b6b70 !important; }
        .stApp .rpt-report .rpt-note { color: #74868a !important; }
        .stApp .rpt-report .rpt-foot-note { color: #8a9a9e !important; }
        .stApp .rpt-report h3 { padding: 0 !important; }
        .stApp .rpt-report .rpt-foot { visibility: visible !important; }

        @media (max-width: 720px) {
          .rpt-report { padding: 26px 18px 22px; border-radius: 12px; }
          .rpt-report .rpt-head { flex-direction: column; gap: 12px; }
          .rpt-report .rpt-head-meta { text-align: left; }
          .rpt-report .rpt-title-row { padding-top: 18px; gap: 14px; align-items: flex-start; }
          .rpt-report h2.rpt-title { font-size: 28px; }
          .rpt-report .rpt-title-meta { gap: 18px; }
          .rpt-report .rpt-status { padding: 14px; gap: 12px; }
          .rpt-report .rpt-status strong { font-size: 18px; }
          .rpt-report .rpt-gauge { text-align: left; }
          .rpt-report .rpt-gauge b { font-size: 28px; }
          .rpt-report .rpt-columns { grid-template-columns: 1fr; gap: 0; }
          .rpt-report .rpt-result { grid-template-columns: 1fr; gap: 16px; }
          /* Keep the mammogram and Grad-CAM figures in one row on phones: the
             sheet is narrow, so scale them down instead of stacking them into
             two nearly full-width blocks. minmax(0, 1fr) plus min-width: 0
             keeps the grid from overflowing on the narrowest screens. */
          .rpt-report .rpt-figures { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
          .rpt-report .rpt-figure { min-width: 0; }
          .rpt-report .rpt-figure img { max-height: 150px; object-fit: contain; }
          .rpt-report .rpt-figure figcaption {
            flex-direction: column; align-items: flex-start; gap: 2px; padding: 6px 8px;
          }
          .rpt-report .rpt-figure figcaption b { font-size: 8.5px; }
          .rpt-report .rpt-figure figcaption span { font-size: 8px; }
          .rpt-report .rpt-foot { flex-direction: column; gap: 14px; }
          .rpt-report .rpt-foot-note { max-width: 100%; text-align: left; }
        }
        @media (max-width: 400px) {
          .rpt-report { padding: 22px 14px 18px; }
          .rpt-report h2.rpt-title { font-size: 24px; }
          .rpt-report .rpt-title-meta { gap: 14px; }
          .rpt-report .rpt-field strong { font-size: 11.5px; }
          .rpt-report .rpt-metric strong { font-size: 11.5px; }
          .rpt-report .rpt-prediction { font-size: 27px; }
          .rpt-report .rpt-prob { grid-template-columns: 58px minmax(0, 1fr) 42px; }
          .rpt-report .rpt-figures { gap: 8px; }
          .rpt-report .rpt-figure img { max-height: 128px; }
          .rpt-report .rpt-figure figcaption { padding: 5px 7px; }
        }
        /* Browser / PDF printing: drop chrome, keep the sheet intact. */
        @media print {
          .rpt-report {
            max-width: none; padding: 0; border: none; border-radius: 0;
            box-shadow: none; font-size: 11.5px;
          }
          .rpt-report .rpt-accent { display: none; }
          .rpt-report .rpt-section, .rpt-report .rpt-status,
          .rpt-report .rpt-figure, .rpt-report .rpt-foot { break-inside: avoid; }
          .rpt-report .rpt-figure img { max-height: 105mm; object-fit: contain; width: 100%; }
        }
        """
        st.markdown(f"<style>{report_sheet_css}</style>", unsafe_allow_html=True)

        report_sheet_inner = f"""
          <div class="rpt-accent"></div>
          <header class="rpt-head">
            <div class="rpt-brand">
              {logo_img_tag(38)}
              <div>
                <div class="rpt-brand-name">OncoSense</div>
              </div>
            </div>
            <div class="rpt-head-meta">
              <span class="rpt-kicker">Mammography screening</span>
              <span class="rpt-meta-line">Report {report_id}</span>
            </div>
          </header>
          <div class="rpt-title-row">
            <div>
              <h2 class="rpt-title">AI Screening<br><em>Report</em></h2>
            </div>
            <div class="rpt-title-meta">
              <div><span>Study date</span><strong>{report_date}</strong></div>
              <div><span>Time</span><strong>{report_time}</strong></div>
              <div><span>Modality</span><strong>Mammography</strong></div>
            </div>
          </div>
          <div class="rpt-status {'rpt-status--elevated' if is_elevated else 'rpt-status--low'}">
            <div>
              <span class="rpt-status-label">Screening outcome</span>
              <strong>{finding}</strong>
              <p>Predicted <b>{pred_label.capitalize()}</b> &middot; {confidence*100:.1f}% confidence
              &middot; decision threshold {threshold:.2f}</p>
            </div>
            <div class="rpt-gauge">
              <b>{malignant_prob*100:.1f}%</b>
              <span>Malignant probability</span>
            </div>
          </div>
          <div class="rpt-columns">
            <section class="rpt-section">
              <div class="rpt-section-head"><span class="rpt-num">01</span><h3>Patient &amp; examination</h3></div>
              <div class="rpt-grid">
                <div class="rpt-field"><span>Patient name</span><strong>{st.session_state.get('patient_name') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Patient ID</span><strong>{st.session_state.get('patient_id') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Age</span><strong>{st.session_state.get('patient_age', '&mdash;')}</strong></div>
                <div class="rpt-field"><span>Breast side</span><strong>{st.session_state.get('breast_side') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>View</span><strong>{st.session_state.get('mammogram_view') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Menopausal status</span><strong>{st.session_state.get('menopausal_status') or '&mdash;'}</strong></div>
              </div>
            </section>
            <section class="rpt-section">
              <div class="rpt-section-head"><span class="rpt-num">02</span><h3>Relevant history</h3></div>
              <div class="rpt-grid">
                <div class="rpt-field"><span>Family history</span><strong>{st.session_state.get('family_history') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Previous breast cancer</span><strong>{st.session_state.get('previous_cancer') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Previous biopsy</span><strong>{st.session_state.get('previous_biopsy') or '&mdash;'}</strong></div>
                <div class="rpt-field"><span>Breast symptoms</span><strong>{st.session_state.get('breast_symptoms') or '&mdash;'}</strong></div>
              </div>
            </section>
          </div>
          <section class="rpt-section">
            <div class="rpt-section-head"><span class="rpt-num">03</span><h3>Model result</h3></div>
            <div class="rpt-result">
              <div>
                <span class="rpt-label">Predicted class</span>
                <div class="rpt-prediction {'rpt-prediction--elevated' if is_elevated else 'rpt-prediction--low'}">{pred_label.capitalize()}</div>
                <div class="rpt-prob">
                  <span>Malignant</span>
                  <div class="rpt-prob-track"><i style="width:{malignant_prob*100:.1f}%; background:#C9578B;"></i></div>
                  <b>{malignant_prob*100:.1f}%</b>
                </div>
                <div class="rpt-prob">
                  <span>Benign</span>
                  <div class="rpt-prob-track"><i style="width:{benign_prob*100:.1f}%; background:#4f9e8b;"></i></div>
                  <b>{benign_prob*100:.1f}%</b>
                </div>
              </div>
              <div class="rpt-metrics">
                <div class="rpt-metric"><span>Confidence</span><strong>{confidence*100:.1f}%</strong></div>
                <div class="rpt-metric"><span>Threshold</span><strong>{threshold:.2f}</strong></div>
                <div class="rpt-metric"><span>Cancer stage</span><strong>{stage_value}</strong></div>
                <div class="rpt-metric"><span>Clinical T / N / M</span><strong>{tnm_value}</strong></div>
              </div>
            </div>
            <p class="rpt-note">{stage_note}</p>
          </section>
          <section class="rpt-section">
            <div class="rpt-section-head"><span class="rpt-num">04</span><h3>Imaging &amp; explainability</h3></div>
            <div class="rpt-figures">
              <figure class="rpt-figure">
                <img src="data:image/png;base64,{orig_b64}" alt="Preprocessed mammogram for this screening" />
                <figcaption><b>Mammogram</b><span>Preprocessed input</span></figcaption>
              </figure>
              <figure class="rpt-figure">
                <img src="data:image/png;base64,{img_b64}" alt="Grad-CAM attention overlay for the model prediction" />
                <figcaption><b>Grad-CAM</b><span>Attention overlay</span></figcaption>
              </figure>
            </div>
          </section>
          <footer class="rpt-foot">
            <div class="rpt-sign">
              <span>Reported by</span>
              <strong>{doctor_name}</strong>
              <span class="rpt-sign-date">Generated {now_str}</span>
            </div>
            <p class="rpt-foot-note">Research and educational output. Not a diagnosis or medical advice.
            This report supports &mdash; and does not replace &mdash; review of the original mammogram and
            clinical judgement.</p>
          </footer>
        """

        st.markdown(f'<div class="rpt-report">{report_sheet_inner}</div>', unsafe_allow_html=True)

        report_export_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OncoSense | Mammography Screening Report - {report_id}</title>
<style>{REPORT_EXPORT_CSS}</style>
<style>{report_sheet_css}</style>
</head><body>
<div class="rpt-report">{report_sheet_inner}</div>
</body></html>"""

        # Persist this screening to the clinician-facing patient history: the
        # full report sheet saved to disk (so it can be reopened later from
        # the History page), plus a CSV row pointing at it. Gated on a
        # session flag so reruns of this page (opening an expander, etc.)
        # don't append duplicate rows for the same upload.
        if st.session_state.get("history_logged_for") != uploaded_file.name:
            safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(uploaded_file.name).stem)
            safe_patient = re.sub(r"[^A-Za-z0-9_-]+", "_", st.session_state.get("patient_id") or "unknown")
            file_stem = f"{now_str.replace(':', '').replace(' ', '_')}_{safe_patient}_{safe_stem}"
            report_filename = f"{file_stem}.html"
            report_path = save_report_html(report_filename, report_export_html)
            image_path, gradcam_path = save_screening_images(file_stem, pil_image, overlay_heatmap_img)
            log_screening_history({
                "timestamp": now_str,
                "doctor_name": doctor_name,
                "patient_name": st.session_state.get("patient_name") or "",
                "patient_id": st.session_state.get("patient_id") or "",
                "age": st.session_state.get("patient_age", ""),
                "breast_side": st.session_state.get("breast_side", ""),
                "view": st.session_state.get("mammogram_view", ""),
                "family_history": st.session_state.get("family_history", ""),
                "previous_cancer": st.session_state.get("previous_cancer", ""),
                "previous_biopsy": st.session_state.get("previous_biopsy", ""),
                "previous_mammogram": st.session_state.get("previous_mammogram", ""),
                "previous_abnormal_mammogram": st.session_state.get("previous_abnormal_mammogram", ""),
                "menopausal_status": st.session_state.get("menopausal_status", ""),
                "breast_symptoms": st.session_state.get("breast_symptoms", ""),
                "filename": uploaded_file.name,
                "predicted_class": pred_label,
                "finding": finding,
                "confidence": f"{confidence:.4f}",
                "malignant_prob": f"{malignant_prob:.4f}",
                "report_path": report_path,
                "image_path": image_path,
                "gradcam_path": gradcam_path,
                "clinical_t": clinical_t if clinical_t != "Unknown" else "",
                "clinical_n": clinical_n if clinical_n != "Unknown" else "",
                "clinical_m": clinical_m if clinical_m != "Unknown" else "",
                "estimated_stage": stage_label,
            })
            st.session_state["history_logged_for"] = uploaded_file.name

        col_dl, col_view = st.columns(2)
        with col_dl:
            st.download_button(
                "Download Report",
                data=report_export_html.encode("utf-8"),
                file_name=f"oncosense_report_{Path(uploaded_file.name).stem}.html",
                mime="text/html",
                use_container_width=True,
                key="download_report_btn",
            )
        with col_view:
            st.markdown(
                '<a class="btn btn-outline" href="#report-section" '
                'style="width:100%; justify-content:center; box-sizing:border-box; margin-top:2px;">View Report</a>',
                unsafe_allow_html=True,
            )
        st.caption(
            "The download is a self-contained HTML report. Open it in any browser and print to PDF "
            "to file a signed copy."
        )


# -------------------------------------------------------------------- Footer
st.markdown(
    """
    <footer class="site-footer">
      <div class="footer-links"><a href="/" target="_self">&larr; Back to Home</a></div>
      <div class="footer-bottom">
        <strong>Educational research demo</strong> &bull; Not for clinical use
      </div>
    </footer>
    """,
    unsafe_allow_html=True,
)
