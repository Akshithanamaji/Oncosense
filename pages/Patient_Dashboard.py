"""OncoSense -- Patient Portal.

Gated by its own patient session/cookie (see pages/Patient_Login.py) --
entirely separate from the clinician sign-in on pages/Screening.py, so a
doctor session never grants access here and a patient session never grants
access there.

Registration doesn't collect a clinic Patient ID (see pages/Patient_Login.py
-- it's not needed just to sign in and book an appointment), so appointments
are scoped to `patient_user_id` (this account's own id) instead. Screening
reports and medical history, though, are tagged by doctors using the clinic
Patient ID, not this account system -- those only appear once the patient
links that ID below, which is also when appointments start additionally
picking up any the clinic booked on their chart. Either way, every query is
scoped to this one patient; nothing here ever shows another patient's data.
"""
import datetime
import html as _html
import re
import sys
import time
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_logo_favicon = _ROOT / "assets" / "logo.png"
st.set_page_config(
    page_title="OncoSense -- Patient Portal",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
)

sys.path.insert(0, str(_ROOT))

from oncosense_common import (  # noqa: E402
    CSS,
    PATIENT_AUTH_COOKIE_NAME,
    REPORTS_DIR,
    SPECIALIST_OPTIONS,
    SYMPTOMS_ITEMS,
    add_appointment,
    ask_breast_health_assistant,
    build_ics_event,
    change_patient_password,
    clear_patient_login_cookie,
    delete_appointment,
    desktop_header_html,
    format_stage_name,
    get_browser_cookies,
    install_page_router,
    is_ai_assistant_configured,
    link_patient_id,
    logo_img_tag,
    read_appointments,
    read_screening_history,
    render_floating_ai_widget,
    restore_patient_login_from_cookies,
    set_patient_login_cookie,
    update_appointment,
    update_patient_profile,
)

install_page_router("/Patient_Dashboard")

# ---------------------------------------------------------------------------
# Patient Portal redesign -- page-scoped icons and presentation.
# CSS is scoped to the main block that contains .st-key-pt_welcome, so the
# sign-in gate, sidebar and every other page stay untouched.
# ---------------------------------------------------------------------------
_PT_STROKE = 'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
PT_ICONS = {
    "idcard": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><rect x="3" y="5.5" width="18" height="13" rx="2.6"/><circle cx="8.6" cy="11" r="1.8"/><path d="M5.9 15.9c.5-1.3 1.5-2 2.7-2s2.2.7 2.7 2"/><path d="M14.2 10.3h4M14.2 13.8h3"/></svg>',
    "shield": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><path d="M12 3l7 3v5.4c0 4.5-2.9 7.9-7 9.6-4.1-1.7-7-5.1-7-9.6V6l7-3z"/><path d="M9 12.1l2.1 2.1 4-4.2"/></svg>',
    "check": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5.5 12.5 4.2 4.2L18.8 7"/></svg>',
    "calendar_plus": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18M12 13.6v5M9.5 16.1h5"/></svg>',
    "calendar": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/></svg>',
    "clock": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><circle cx="12" cy="12" r="8.6"/><path d="M12 7.4V12l3.1 1.9"/></svg>',
    "pin": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><path d="M12 21s7-5.6 7-11a7 7 0 1 0-14 0c0 5.4 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/></svg>',
    "note": f'<svg viewBox="0 0 24 24" {_PT_STROKE} aria-hidden="true"><path d="M4 5.5h16v11.2H9.6L4 20V5.5z"/><path d="M8.4 9.6h7.2M8.4 12.8h4.4"/></svg>',
}

PT_CSS = r"""
<style>
/* ======================================================================
   Patient Portal dashboard (pages/Patient_Dashboard.py)
   Scoped to the signed-in dashboard shell (.st-key-pt_welcome) so the
   sign-in gate, sidebar and every other page stay untouched.
   ====================================================================== */

/* ---------------------------------------------- Page shell & rhythm */
.stApp .block-container:has(.st-key-pt_welcome) {
  padding-bottom: 2rem !important;
  --pt-ico-id: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d6a3b8' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='5.5' width='18' height='13' rx='2.6'/%3E%3Ccircle cx='8.6' cy='11' r='1.8'/%3E%3Cpath d='M5.9 15.9c.5-1.3 1.5-2 2.7-2s2.2.7 2.7 2'/%3E%3Cpath d='M14.2 10.3h4M14.2 13.8h3'/%3E%3C/svg%3E");
  --pt-ico-user: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a9bc' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='8.4' r='3.5'/%3E%3Cpath d='M5.2 19.4c.9-3.2 3.6-5 6.8-5s5.9 1.8 6.8 5'/%3E%3C/svg%3E");
  --pt-ico-phone: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a9bc' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6.6 3.9h3l1.5 3.9-2 1.4a11.6 11.6 0 0 0 5.7 5.7l1.4-2 3.9 1.5v3a2 2 0 0 1-2.2 2A16.6 16.6 0 0 1 4.6 6.1a2 2 0 0 1 2-2.2z'/%3E%3C/svg%3E");
  --pt-ico-mail: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a9bc' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='5.5' width='18' height='13' rx='2.6'/%3E%3Cpath d='m4.4 7.6 7.6 5.5 7.6-5.5'/%3E%3C/svg%3E");
  --pt-ico-cal: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a9bc' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='5' width='18' height='16' rx='3'/%3E%3Cpath d='M8 3v4M16 3v4M3 10h18'/%3E%3C/svg%3E");
  --pt-ico-clock: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a9bc' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='8.6'/%3E%3Cpath d='M12 7.4V12l3.1 1.9'/%3E%3C/svg%3E");
  --pt-mask-calplus: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23fff' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='5' width='18' height='16' rx='3'/%3E%3Cpath d='M8 3v4M16 3v4M3 10h18M12 13.6v5M9.5 16.1h5'/%3E%3C/svg%3E");
  --pt-mask-download: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23fff' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 4v10.5M8 10.8l4 4 4-4M5 19.5h14'/%3E%3C/svg%3E");
  --pt-mask-trash: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23fff' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4.5 7h15M9.5 7V4.8h5V7M6.8 7l.9 12.2h8.6L17.2 7M10.2 11v4.8M13.8 11v4.8'/%3E%3C/svg%3E");
}
@media (min-width: 1025px) {
  .stApp .block-container:has(.st-key-pt_welcome) {
    padding-top: calc(var(--os-header-h, 88px) + 16px) !important;
  }
}

/* Keep the portal content at a comfortable reading width on large
   monitors instead of stretching edge to edge. */
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] {
  width: 100% !important;
  max-width: 1120px !important;
  margin-left: auto !important;
  margin-right: auto !important;
  gap: 16px !important;
}

@media (max-width: 1024px) {
  .stApp .block-container:has(.st-key-pt_welcome) {
    padding-top: calc(4.5rem + env(safe-area-inset-top, 0px)) !important;
    padding-bottom: calc(104px + env(safe-area-inset-bottom, 0px)) !important;
  }
}

/* Collapse Streamlit's zero-height setup rows at every breakpoint so the
   portal starts right below the top bar instead of leaving dead space. */
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > .stElementContainer[height="0px"],
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > .stElementContainer:has(> .stMarkdown > div > div[data-testid="stMarkdownContainer"] > style:only-child),
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > .stElementContainer:has(> .stMarkdown .os-mobile-nav-wrap),
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > .stElementContainer:has(> .stMarkdown > div > div[data-testid="stMarkdownContainer"] > header.os-desktop-header:last-child),
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > .stElementContainer:has(> .stMarkdown > div > div[data-testid="stMarkdownContainer"] > div[id]:only-child:empty),
.stApp [data-testid="stMainBlockContainer"]:has(.st-key-pt_welcome) > div[data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-floating_ai_fab) {
  margin-top: -1rem !important;
  margin-bottom: 0 !important;
}

/* ----------------------------------------------------------- Welcome hero */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome {
  position: relative; overflow: hidden; width: 100%;
  padding: 24px 28px !important; border-radius: 24px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  border-top-color: rgba(246, 166, 193, .22) !important;
  background:
    radial-gradient(72% 170% at 100% 0%, rgba(232, 117, 165, .19), transparent 56%),
    radial-gradient(52% 140% at 0% 100%, rgba(246, 166, 193, .07), transparent 62%),
    linear-gradient(135deg, hsl(var(--surface) / .98), hsl(330 18% 8% / .93)) !important;
  box-shadow: 0 22px 54px rgba(0, 0, 0, .34), inset 0 1px 0 rgba(255, 255, 255, .045) !important;
  gap: 0 !important; align-items: stretch !important;
  animation: fade-up .5s ease both;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome::before {
  content: ''; position: absolute; top: 0; left: 28px; right: 28px; height: 1px; pointer-events: none;
  background: linear-gradient(90deg, rgba(246, 166, 193, 0), rgba(246, 166, 193, .78), rgba(201, 87, 139, 0));
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

.stApp .block-container:has(.st-key-pt_welcome) .pt-hero {
  position: relative; isolation: isolate;
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px 28px; flex-wrap: wrap; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero::before {
  content: ''; position: absolute; z-index: 0; top: -34px; right: -18px; width: 330px; height: 190px;
  pointer-events: none; opacity: .42;
  background-image: radial-gradient(rgba(246, 166, 193, .34) 1px, transparent 1.2px);
  background-size: 15px 15px;
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 58%, #000 100%);
  mask-image: linear-gradient(90deg, transparent 0%, #000 58%, #000 100%);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-id {
  position: relative; z-index: 1;
  display: flex; align-items: center; gap: 17px; min-width: 0; flex: 1 1 420px;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-avatar {
  width: 54px; height: 54px; border-radius: 16px; flex-shrink: 0;
  display: grid; place-items: center;
  background: linear-gradient(135deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  color: #1a0a12; font-size: 17px; font-weight: 800; letter-spacing: .04em; line-height: 1;
  box-shadow: 0 0 0 5px rgba(246, 166, 193, .09), 0 12px 26px rgba(201, 87, 139, .30),
    inset 0 1px 0 rgba(255, 255, 255, .38);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-copy { min-width: 0; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-eyebrow {
  display: flex; align-items: center; gap: 8px; line-height: 1.2;
  font-size: 10px; font-weight: 700; letter-spacing: .19em; text-transform: uppercase;
  color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-rule {
  display: inline-block; width: 18px; height: 1px; flex-shrink: 0;
  background: linear-gradient(90deg, rgba(246, 166, 193, .25), #f6a6c1);
}
.stApp .block-container:has(.st-key-pt_welcome) h1.pt-hero-title {
  margin: 5px 0 0 !important; padding: 0 !important;
  font-family: var(--font-display); font-weight: 400;
  font-size: clamp(2rem, 2.55vw, 2.35rem) !important; line-height: 1.05 !important; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) h1.pt-hero-title em {
  font-style: italic; padding-right: .05em;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: #e875a5 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) p.pt-hero-sub {
  margin: 7px 0 0 !important; max-width: 560px;
  font-size: 13px !important; line-height: 1.6 !important; color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-status {
  position: relative; z-index: 1;
  display: flex; flex-direction: column; align-items: flex-end; gap: 8px; flex: 0 0 auto;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-status-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 7px 12px; border-radius: 999px;
  border: 1px solid rgba(246, 166, 193, .22); background: rgba(10, 6, 9, .36);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  font-size: 11px; font-weight: 600; line-height: 1.3; letter-spacing: .015em;
  color: hsl(var(--text)) !important; white-space: nowrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-status-pill.is-linked {
  border-color: rgba(88, 214, 141, .26); background: rgba(88, 214, 141, .07);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-status-dot {
  width: 6px; height: 6px; border-radius: 999px; flex-shrink: 0;
  background: #f6a6c1; box-shadow: 0 0 0 3px rgba(246, 166, 193, .15);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-status-pill.is-linked .pt-status-dot {
  background: #58d68d; box-shadow: 0 0 0 3px rgba(88, 214, 141, .15);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-status-pill.is-unlinked .pt-status-dot {
  animation: pulse-soft 2.2s ease infinite;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-meta {
  font-size: 11px; line-height: 1.45; text-align: right; color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-hero-meta strong {
  color: hsl(var(--text)); font-weight: 600; letter-spacing: .02em;
}

/* --------------------------------------------------- Mobile portal menu */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav { margin-bottom: 0 !important; }
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav > div { gap: 0 !important; }
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stHorizontalBlock"] {
  flex-direction: row !important; flex-wrap: nowrap !important; align-items: flex-start !important; gap: 8px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stColumn"] {
  flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; padding: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
  gap: 8px !important; min-width: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav [class*="st-key-mnavitem-"] { gap: 0 !important; }
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] { width: 100% !important; }
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button {
  width: 100% !important; height: 40px !important; min-height: 40px !important; padding: 0 10px !important;
  display: flex !important; align-items: center !important; justify-content: flex-start !important; gap: 8px !important;
  border-radius: 12px !important; border: 1px solid hsl(var(--stroke)) !important;
  background: rgba(255, 255, 255, .032) !important; color: hsl(var(--text)) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .025) !important;
  transition: background .18s ease, border-color .18s ease, transform .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button:hover {
  background: rgba(246, 166, 193, .08) !important; border-color: rgba(246, 166, 193, .34) !important;
  filter: none !important; transform: translateY(-1px);
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button p {
  margin: 0 !important; color: hsl(var(--text)) !important;
  font-size: 12px !important; font-weight: 600 !important; line-height: 1.2 !important;
  white-space: nowrap !important; overflow: hidden; text-overflow: ellipsis;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button span[data-testid="stIconMaterial"] {
  color: #f3a9c8 !important; font-size: 17px !important; flex-shrink: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav [class*="st-key-mnavitem-active-"] div[data-testid="stButton"] button {
  background: linear-gradient(135deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%) !important;
  border-color: transparent !important;
  box-shadow: 0 8px 18px rgba(201, 87, 139, .24), inset 0 1px 0 rgba(255, 255, 255, .28) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav [class*="st-key-mnavitem-active-"] div[data-testid="stButton"] button p {
  color: #1a0a12 !important; font-weight: 700 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav [class*="st-key-mnavitem-active-"] div[data-testid="stButton"] button span[data-testid="stIconMaterial"] {
  color: #1a0a12 !important;
}

/* -------------------------------------------------------- Link ID card */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] {
  position: relative; overflow: hidden; width: 100%;
  padding: 26px 28px !important; border-radius: 24px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  border-top-color: rgba(246, 166, 193, .22) !important;
  background:
    radial-gradient(78% 130% at 0% 0%, rgba(246, 166, 193, .105), transparent 54%),
    radial-gradient(64% 130% at 100% 100%, rgba(232, 117, 165, .09), transparent 56%),
    linear-gradient(155deg, hsl(var(--surface) / .98), hsl(330 18% 7% / .92)) !important;
  box-shadow: 0 26px 60px rgba(0, 0, 0, .36), inset 0 1px 0 rgba(255, 255, 255, .04) !important;
  gap: 0 !important; align-items: stretch !important;
  animation: fade-up .55s ease .06s both;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"]::before {
  content: ''; position: absolute; top: 0; left: 28px; right: 28px; height: 1px; pointer-events: none; z-index: 2;
  background: linear-gradient(90deg, rgba(246, 166, 193, 0), rgba(246, 166, 193, .75), rgba(201, 87, 139, 0));
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"]::after {
  content: ''; position: absolute; top: -150px; right: -110px; width: 320px; height: 320px;
  border-radius: 50%; pointer-events: none; z-index: 0;
  background: radial-gradient(circle, rgba(232, 117, 165, .17), transparent 68%);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] > div {
  position: relative; z-index: 1;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

/* Split layout inside the linking card: context on the left, form on the right. */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) {
  flex-direction: row !important; flex-wrap: nowrap !important; align-items: stretch !important;
  gap: 0 !important; width: 100% !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"] {
  width: auto !important; min-width: 0 !important; padding-top: 0 !important; padding-bottom: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"]:first-child {
  flex: 0.94 1 0 !important; padding-left: 0 !important; padding-right: 30px !important;
  border-right: 1px solid hsl(var(--stroke) / .9);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"]:last-child {
  flex: 1.06 1 0 !important; padding-left: 30px !important; padding-right: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
  gap: 12px !important; height: 100% !important; justify-content: center !important;
}

.stApp .block-container:has(.st-key-pt_welcome) .pt-link-head {
  display: flex; align-items: center; gap: 13px; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-icon {
  width: 44px; height: 44px; border-radius: 13px; flex-shrink: 0;
  display: grid; place-items: center; color: #f6a6c1;
  background: linear-gradient(135deg, rgba(246, 166, 193, .22), rgba(201, 87, 139, .15));
  border: 1px solid rgba(246, 166, 193, .28);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .07), 0 8px 20px rgba(0, 0, 0, .2);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-icon svg { display: block; width: 22px; height: 22px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-eyebrow {
  font-size: 10.5px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase;
  line-height: 1.4; color: #f3a9c8 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) h2.pt-link-title {
  margin: 0 !important; padding: 0 !important;
  font-family: var(--font-display); font-weight: 400;
  font-size: clamp(1.85rem, 2.35vw, 2.15rem) !important; line-height: 1.06 !important; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) h2.pt-link-title em {
  font-style: italic; padding-right: .05em;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: #e875a5 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) p.pt-link-desc {
  margin: 0 !important; max-width: 470px;
  font-size: 13px !important; line-height: 1.65 !important; color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) ul.pt-link-points {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: 8px;
}
.stApp .block-container:has(.st-key-pt_welcome) ul.pt-link-points li {
  display: flex; align-items: center; gap: 9px; margin: 0; padding: 0;
  font-size: 12px; line-height: 1.45; color: hsl(var(--muted));
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-check {
  width: 17px; height: 17px; border-radius: 50%; flex-shrink: 0;
  display: inline-grid; place-items: center; color: #f6a6c1;
  background: rgba(246, 166, 193, .12); border: 1px solid rgba(246, 166, 193, .24);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-check svg { display: block; width: 10px; height: 10px; }

.stApp .block-container:has(.st-key-pt_welcome) .pt-link-formhead {
  display: flex; align-items: baseline; justify-content: space-between; gap: 6px 14px; flex-wrap: wrap;
  min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-label {
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;
  line-height: 1.4; color: hsl(var(--text)) !important; white-space: nowrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-label-dot {
  width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0;
  background: #f6a6c1; box-shadow: 0 0 0 3px rgba(246, 166, 193, .13);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-helper {
  font-size: 11px; line-height: 1.45; color: hsl(var(--muted)) !important;
}

/* Link form row: input grows, button stays compact, both share one height. */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) {
  flex-direction: row !important; flex-wrap: nowrap !important; align-items: stretch !important;
  gap: 10px !important; width: 100% !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"] {
  padding: 0 !important; min-width: 0 !important; width: auto !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"]:first-child {
  flex: 1 1 auto !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"]:last-child {
  flex: 0 0 142px !important; width: 142px !important; max-width: 142px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
  gap: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] { width: 100% !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] [data-testid="stTextInputRootElement"] {
  background: transparent !important; border: none !important; box-shadow: none !important;
  border-radius: 14px !important; width: 100% !important;
  height: 52px !important; min-height: 52px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] label,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] [data-testid="InputInstructions"] {
  display: none !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] input {
  width: 100% !important; height: 52px !important; min-height: 52px !important;
  padding: 0 16px 0 44px !important; border-radius: 14px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  background-color: rgba(8, 5, 7, .52) !important;
  background-image: var(--pt-ico-id) !important; background-repeat: no-repeat !important;
  background-position: 15px center !important; background-size: 18px 18px !important;
  color: hsl(var(--text)) !important; caret-color: #f6a6c1;
  font-size: 14px !important; font-weight: 500 !important; line-height: 1.4 !important; letter-spacing: .03em;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] input::placeholder {
  color: rgba(214, 180, 193, .48) !important; opacity: 1 !important; letter-spacing: .02em;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] input:hover {
  border-color: rgba(246, 166, 193, .38) !important; background-color: rgba(255, 255, 255, .045) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] input:focus {
  outline: none !important; border-color: #e875a5 !important;
  background-color: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18), 0 6px 18px rgba(0, 0, 0, .18), inset 0 1px 2px rgba(0, 0, 0, .2) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] { width: 100% !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button {
  width: 100% !important; height: 52px !important; min-height: 52px !important; padding: 0 18px !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important; gap: 7px !important;
  border: none !important; border-radius: 999px !important;
  background: linear-gradient(100deg, #F6A6C1 0%, #E875A5 52%, #C9578B 100%) !important;
  color: #1a0a12 !important;
  box-shadow: 0 10px 24px rgba(201, 87, 139, .28), inset 0 1px 0 rgba(255, 255, 255, .32) !important;
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button:hover {
  filter: brightness(1.06) !important; transform: translateY(-1px);
  box-shadow: 0 14px 30px rgba(201, 87, 139, .36), inset 0 1px 0 rgba(255, 255, 255, .34) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button:active {
  transform: translateY(0) scale(.99);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button:focus-visible {
  outline: 2px solid #f6a6c1 !important; outline-offset: 3px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button > div {
  flex: 0 0 auto !important; width: auto !important; justify-content: center !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button p {
  margin: 0 !important; color: #1a0a12 !important;
  font-size: 13px !important; font-weight: 700 !important; line-height: 1.2 !important; letter-spacing: .01em;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button::after {
  content: '\2192'; font-size: 14px; line-height: 1; font-weight: 600; color: #1a0a12;
  transition: transform .18s ease;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button:hover::after {
  transform: translateX(2px);
}

.stApp .block-container:has(.st-key-pt_welcome) .pt-link-foot {
  display: flex; align-items: flex-start; gap: 8px; margin: 0; padding-top: 12px;
  border-top: 1px solid hsl(var(--stroke) / .75);
  font-size: 11.25px; line-height: 1.5; color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-foot svg {
  display: block; width: 14px; height: 14px; margin-top: 1px; flex-shrink: 0; color: #f3a9c8;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-link-foot strong {
  color: hsl(var(--text)); font-weight: 600;
}

/* Inline feedback inside the linking card */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlert"] {
  border-radius: 12px !important; padding: 0 !important; margin: 0 !important;
  border: none !important; background: transparent !important; box-shadow: none !important;
  overflow: visible !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlertContainer"] {
  display: flex !important; align-items: flex-start !important; gap: 9px !important;
  padding: 11px 14px !important; border-radius: 12px !important;
  border: 1px solid rgba(232, 117, 165, .38) !important;
  background: rgba(232, 117, 165, .11) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .035) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"])::before {
  content: '!'; flex: 0 0 auto; width: 17px; height: 17px; margin-top: 1px; border-radius: 50%;
  display: grid; place-items: center;
  font-size: 11px; font-weight: 800; line-height: 1; color: #1a0a12;
  background: linear-gradient(135deg, #F6A6C1, #E875A5);
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .13);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlertContainer"] > div {
  min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlert"] p,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlert"] span {
  margin: 0 !important; font-size: 12px !important; line-height: 1.5 !important; color: #f6bdd3 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] [data-testid="stAlert"] svg {
  color: #f6bdd3 !important; fill: #f6bdd3 !important; width: 15px !important; height: 15px !important;
}

/* ================================================ Appointments -- shared */
.stApp .block-container:has(.st-key-pt_welcome) .pt-panel-eyebrow {
  display: flex; align-items: center; gap: 8px; line-height: 1.2;
  font-size: 10px; font-weight: 700; letter-spacing: .19em; text-transform: uppercase;
  color: #f3a9c8 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-panel-eyebrow::before {
  content: ''; width: 18px; height: 1px; flex-shrink: 0;
  background: linear-gradient(90deg, rgba(246, 166, 193, .25), #f6a6c1);
}
.stApp .block-container:has(.st-key-pt_welcome) h2.pt-panel-title {
  margin: 5px 0 0 !important; padding: 0 !important;
  font-family: var(--font-display); font-weight: 400;
  font-size: clamp(2rem, 2.55vw, 2.35rem) !important; line-height: 1.05 !important; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) h2.pt-panel-title em {
  font-style: italic; padding-right: .05em;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: #e875a5 !important;
}

/* ---------------------------------------------- Book an appointment card */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card {
  position: relative; overflow: hidden; width: 100%;
  padding: 24px 26px !important; border-radius: 24px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  border-top-color: rgba(246, 166, 193, .22) !important;
  background:
    radial-gradient(74% 150% at 100% 0%, rgba(232, 117, 165, .16), transparent 56%),
    radial-gradient(46% 120% at 0% 100%, rgba(246, 166, 193, .055), transparent 62%),
    linear-gradient(140deg, hsl(var(--surface) / .98), hsl(330 18% 8% / .93)) !important;
  box-shadow: 0 24px 56px rgba(0, 0, 0, .35), inset 0 1px 0 rgba(255, 255, 255, .045) !important;
  gap: 13px !important;
  animation: fade-up .52s ease .04s both;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card::before {
  content: ''; position: absolute; top: 0; left: 26px; right: 26px; height: 1px; pointer-events: none; z-index: 2;
  background: linear-gradient(90deg, rgba(246, 166, 193, 0), rgba(246, 166, 193, .75), rgba(201, 87, 139, 0));
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card::after {
  content: ''; position: absolute; top: -140px; right: -90px; width: 300px; height: 300px;
  border-radius: 50%; pointer-events: none; z-index: 0;
  background: radial-gradient(circle, rgba(232, 117, 165, .14), transparent 68%);
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card > div { position: relative; z-index: 1; }
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

.stApp .block-container:has(.st-key-pt_welcome) .pt-book-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px 18px; flex-wrap: wrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-headmain {
  display: flex; align-items: center; gap: 14px; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-panel-icon {
  width: 46px; height: 46px; border-radius: 14px; flex-shrink: 0;
  display: grid; place-items: center; color: #f6a6c1;
  background: linear-gradient(135deg, rgba(246, 166, 193, .22), rgba(201, 87, 139, .15));
  border: 1px solid rgba(246, 166, 193, .28);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .07), 0 8px 20px rgba(0, 0, 0, .2);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-panel-icon svg { display: block; width: 22px; height: 22px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-headcopy { min-width: 0; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-idchip {
  display: inline-flex; align-items: center; gap: 7px; padding: 7px 12px; border-radius: 999px;
  border: 1px solid rgba(246, 166, 193, .24); background: rgba(10, 6, 9, .36);
  font-size: 11px; font-weight: 600; letter-spacing: .02em; color: hsl(var(--muted)) !important; white-space: nowrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-idchip > span { display: inline-grid; place-items: center; width: 14px; height: 14px; color: #f3a9c8; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-idchip svg { display: block; width: 14px; height: 14px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-idchip strong {
  color: hsl(var(--text)); font-weight: 700; letter-spacing: .04em;
}
.stApp .block-container:has(.st-key-pt_welcome) p.pt-book-note {
  display: flex; align-items: flex-start; gap: 9px; margin: 0 !important; padding: 10px 13px;
  border-radius: 12px; border: 1px solid hsl(var(--stroke) / .8); background: rgba(255, 255, 255, .022);
  font-size: 12px !important; line-height: 1.55 !important; color: hsl(var(--muted)) !important; max-width: none;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-note-ico {
  display: inline-grid; place-items: center; width: 15px; height: 15px; margin-top: 2px; flex-shrink: 0; color: #f3a9c8;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-book-note-ico svg { display: block; width: 15px; height: 15px; }

/* Booking form rows: stay side-by-side and wrap gracefully instead of the
   global <=900px column stack (fields wrap 2+1 on tablets, stack on phones). */
html body .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stHorizontalBlock"] {
  flex-direction: row !important; flex-wrap: wrap !important; align-items: flex-end !important;
  gap: 11px !important; width: 100% !important;
}
html body .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
  flex: 1 1 190px !important; width: auto !important; max-width: none !important; min-width: 0 !important; padding: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
  gap: 11px !important;
}

/* Labels and helper copy for every form control in the appointments area */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card label[data-testid="stWidgetLabel"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] label[data-testid="stWidgetLabel"] {
  margin-bottom: 2px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card label[data-testid="stWidgetLabel"] p,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] label[data-testid="stWidgetLabel"] p {
  margin: 0 !important; font-size: 11.5px !important; font-weight: 600 !important; letter-spacing: .015em;
  line-height: 1.35 !important; color: #e9d7df !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stCaptionContainer"] {
  margin: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stCaptionContainer"] p {
  margin: 0 !important; font-size: 11.5px !important; line-height: 1.55 !important; color: hsl(var(--muted)) !important;
}

/* Text fields (contact row + any future reschedule inputs) */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInputRootElement"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] div[data-testid="stTextInputRootElement"] {
  background: transparent !important; border: none !important; box-shadow: none !important; border-radius: 12px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInput"] input,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] div[data-testid="stTextInput"] input {
  height: 46px !important; min-height: 46px !important; width: 100% !important; padding: 0 14px !important;
  border-radius: 12px !important; border: 1px solid hsl(var(--stroke)) !important;
  background-color: rgba(8, 5, 7, .5) !important; color: hsl(var(--text)) !important;
  font-size: 13.5px !important; font-weight: 500 !important; line-height: 1.4 !important;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInput"] input::placeholder {
  color: rgba(214, 180, 193, .45) !important; opacity: 1 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInput"] input:hover {
  border-color: rgba(246, 166, 193, .36) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInput"] input:focus,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] div[data-testid="stTextInput"] input:focus {
  outline: none !important; border-color: #e875a5 !important; background-color: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18), inset 0 1px 2px rgba(0, 0, 0, .2) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [class*="st-key-pt_appt_contact_name"] div[data-testid="stTextInput"] input {
  padding-left: 40px !important; background-image: var(--pt-ico-user) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [class*="st-key-pt_appt_contact_phone"] div[data-testid="stTextInput"] input {
  padding-left: 40px !important; background-image: var(--pt-ico-phone) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [class*="st-key-pt_appt_contact_email"] div[data-testid="stTextInput"] input {
  padding-left: 40px !important; background-image: var(--pt-ico-mail) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}

/* Specialist combobox (Streamlit's react-aria selectbox) */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"] {
  min-height: 46px !important; padding: 0 6px 0 0 !important; border-radius: 12px !important;
  border: 1px solid hsl(var(--stroke)) !important; background: rgba(8, 5, 7, .5) !important;
  color: hsl(var(--text)) !important; box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:hover {
  border-color: rgba(246, 166, 193, .36) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within {
  border-color: #e875a5 !important; background: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] input[role="combobox"] {
  height: 44px !important; padding: 0 8px 0 14px !important; background: transparent !important; border: none !important;
  outline: none !important; box-shadow: none !important; color: hsl(var(--text)) !important;
  font-size: 13.5px !important; font-weight: 500 !important; text-overflow: ellipsis;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] input[role="combobox"]::placeholder {
  color: rgba(214, 180, 193, .45) !important; opacity: 1 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] button[aria-label="Open"] {
  background: transparent !important; border: none !important; box-shadow: none !important;
  color: #f3a9c8 !important; padding: 0 8px !important; flex-shrink: 0;
}

/* Date + time fields */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stDateInputField"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stDateInputField"] {
  width: 100% !important; height: 46px !important; min-height: 46px !important; padding: 0 12px 0 40px !important;
  border-radius: 12px !important; border: 1px solid hsl(var(--stroke)) !important;
  background-color: rgba(8, 5, 7, .5) !important;
  background-image: var(--pt-ico-cal) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
  color: hsl(var(--text)) !important;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stDateInputField"]:hover,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stDateInputField"]:hover {
  border-color: rgba(246, 166, 193, .36) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stDateInputField"]:focus-within,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stDateInputField"]:focus-within {
  border-color: #e875a5 !important; background-color: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stDateInputFieldsScroller"] {
  overflow: auto hidden !important; scrollbar-width: none;
}
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stDateInputFieldsScroller"]::-webkit-scrollbar { display: none; height: 0; }
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stDateInputField"] [role="spinbutton"] {
  color: hsl(var(--text)) !important; font-size: 13.5px !important; font-weight: 500 !important;
  border-radius: 6px !important; caret-color: transparent !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stDateInputField"] [role="spinbutton"]:focus {
  background: rgba(232, 117, 165, .28) !important; color: #fff !important; outline: none !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stTimeInputTimeDisplay"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stTimeInputTimeDisplay"] {
  width: 100% !important; height: 46px !important; min-height: 46px !important;
  display: flex !important; align-items: center !important; padding: 0 12px 0 40px !important;
  border-radius: 12px !important; border: 1px solid hsl(var(--stroke)) !important;
  background-color: rgba(8, 5, 7, .5) !important;
  background-image: var(--pt-ico-clock) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
  color: hsl(var(--text)) !important;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stTimeInputTimeDisplay"]:hover,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stTimeInputTimeDisplay"]:hover {
  border-color: rgba(246, 166, 193, .36) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stTimeInputTimeDisplay"]:focus-within,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stTimeInputTimeDisplay"]:focus-within {
  border-color: #e875a5 !important; background-color: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stTimeInputTimeDisplay"] [role="spinbutton"] {
  color: hsl(var(--text)) !important; font-size: 13.5px !important; font-weight: 500 !important;
  border-radius: 6px !important; caret-color: transparent !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [data-testid="stTimeInputTimeDisplay"] [role="spinbutton"]:focus {
  background: rgba(232, 117, 165, .28) !important; color: #fff !important; outline: none !important;
}

/* Notes textarea */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] > div {
  background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] textarea {
  min-height: 88px !important; padding: 12px 14px !important; border-radius: 12px !important;
  border: 1px solid hsl(var(--stroke)) !important; background-color: rgba(8, 5, 7, .5) !important;
  color: hsl(var(--text)) !important; font-size: 13.5px !important; line-height: 1.55 !important;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, .28), 0 1px 0 rgba(255, 255, 255, .02) !important; resize: vertical;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] textarea::placeholder {
  color: rgba(214, 180, 193, .45) !important; opacity: 1 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] textarea:hover {
  border-color: rgba(246, 166, 193, .36) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] textarea:focus {
  outline: none !important; border-color: #e875a5 !important; background-color: rgba(255, 255, 255, .055) !important;
  box-shadow: 0 0 0 3px rgba(232, 117, 165, .18) !important;
}

/* Primary "Book appointment" CTA */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [class*="st-key-pt_book_appt_btn"] { margin-top: 4px !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] { width: 100% !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button {
  width: 100% !important; height: 50px !important; min-height: 50px !important; padding: 0 22px !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important; gap: 9px !important;
  border: none !important; border-radius: 999px !important;
  background: linear-gradient(100deg, #F6A6C1 0%, #E875A5 52%, #C9578B 100%) !important;
  color: #1a0a12 !important;
  box-shadow: 0 12px 28px rgba(201, 87, 139, .30), inset 0 1px 0 rgba(255, 255, 255, .32) !important;
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button:hover {
  filter: brightness(1.06) !important; transform: translateY(-1px);
  box-shadow: 0 16px 34px rgba(201, 87, 139, .38), inset 0 1px 0 rgba(255, 255, 255, .34) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button:active {
  transform: translateY(0) scale(.995);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button:focus-visible {
  outline: 2px solid #f6a6c1 !important; outline-offset: 3px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button > div {
  flex: 0 0 auto !important; width: auto !important; justify-content: center !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button p {
  margin: 0 !important; color: #1a0a12 !important;
  font-size: 14px !important; font-weight: 700 !important; line-height: 1.2 !important; letter-spacing: .01em;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button::before {
  content: ''; width: 18px; height: 18px; flex: 0 0 auto; background-color: #1a0a12;
  -webkit-mask: var(--pt-mask-calplus) center / contain no-repeat; mask: var(--pt-mask-calplus) center / contain no-repeat;
}

/* ------------------------------------------- My appointments: header + list */
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_appts_section {
  gap: 14px !important; margin-top: 6px;
}
.stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_appts_section [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appts-head {
  display: flex; align-items: flex-end; justify-content: space-between; gap: 10px 16px; flex-wrap: wrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appts-count {
  display: inline-flex; align-items: center; gap: 7px; margin-bottom: 4px; padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(246, 166, 193, .22); background: rgba(10, 6, 9, .36);
  font-size: 11px; font-weight: 600; letter-spacing: .02em; color: hsl(var(--muted)) !important; white-space: nowrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appts-count > span { display: inline-grid; place-items: center; width: 13px; height: 13px; color: #f3a9c8; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appts-count svg { display: block; width: 13px; height: 13px; }

/* Empty state */
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty {
  display: flex; align-items: center; gap: 14px; padding: 20px 22px; border-radius: 20px;
  border: 1px dashed rgba(246, 166, 193, .26);
  background: linear-gradient(140deg, hsl(var(--surface) / .8), rgba(232, 117, 165, .05));
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty-icon {
  width: 44px; height: 44px; border-radius: 14px; flex-shrink: 0; display: grid; place-items: center;
  color: #f6a6c1; background: rgba(246, 166, 193, .1); border: 1px solid rgba(246, 166, 193, .22);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty-icon svg { display: block; width: 21px; height: 21px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty strong {
  display: block; margin-bottom: 2px; font-size: 13.5px; font-weight: 650; color: hsl(var(--text));
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty .pt-appt-empty-copy {
  display: block; font-size: 12px; line-height: 1.55; color: hsl(var(--muted));
}

/* Appointment cards */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] {
  position: relative; overflow: hidden; width: 100%;
  padding: 20px 22px !important; border-radius: 22px !important;
  border: 1px solid hsl(var(--stroke)) !important; border-top-color: rgba(246, 166, 193, .18) !important;
  background:
    radial-gradient(60% 150% at 100% 0%, rgba(232, 117, 165, .075), transparent 56%),
    linear-gradient(150deg, hsl(var(--surface) / .96), hsl(330 18% 7.5% / .9)) !important;
  box-shadow: 0 16px 40px rgba(0, 0, 0, .26), inset 0 1px 0 rgba(255, 255, 255, .035) !important;
  gap: 13px !important;
  animation: fade-up .45s ease both;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"]::before {
  content: ''; position: absolute; top: 0; left: 22px; right: 22px; height: 1px; pointer-events: none; z-index: 2;
  background: linear-gradient(90deg, rgba(246, 166, 193, 0), rgba(246, 166, 193, .55), rgba(201, 87, 139, 0));
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] > div { position: relative; z-index: 1; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"]:has(.pt-appt-tone-today) {
  border-top-color: rgba(255, 209, 102, .42) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"]:has(.pt-appt-tone-past) {
  background:
    radial-gradient(60% 150% at 100% 0%, rgba(232, 117, 165, .03), transparent 56%),
    linear-gradient(150deg, hsl(var(--surface) / .78), hsl(330 14% 8% / .76)) !important;
}

.stApp .block-container:has(.st-key-pt_welcome) .pt-appt {
  display: flex; align-items: flex-start; gap: 16px; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-lead {
  display: flex; align-items: flex-start; gap: 16px; flex: 1 1 auto; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile {
  flex: 0 0 auto; width: 72px; padding: 10px 5px 9px; border-radius: 16px;
  display: flex; flex-direction: column; align-items: center; gap: 1px; text-align: center;
  background: linear-gradient(160deg, rgba(246, 166, 193, .16), rgba(201, 87, 139, .08));
  border: 1px solid rgba(246, 166, 193, .26);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08), 0 10px 22px rgba(0, 0, 0, .18);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-mon {
  font-size: 9px; font-weight: 800; letter-spacing: .055em; text-transform: uppercase;
  line-height: 1.3; color: #f3a9c8 !important; white-space: nowrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-day {
  font-family: var(--font-display); font-weight: 400; font-size: 30px; line-height: 1.05; color: hsl(var(--text));
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-wk {
  font-size: 10px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  line-height: 1.4; color: hsl(var(--muted)) !important;
}
/* Status-toned date tiles */
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-today {
  background: linear-gradient(150deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  border-color: transparent;
  box-shadow: 0 12px 26px rgba(201, 87, 139, .32), inset 0 1px 0 rgba(255, 255, 255, .35);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-today .pt-appt-mon,
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-today .pt-appt-wk {
  color: rgba(26, 10, 18, .74) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-today .pt-appt-day { color: #1a0a12; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-upcoming {
  background: linear-gradient(160deg, rgba(88, 214, 141, .15), rgba(88, 214, 141, .045));
  border-color: rgba(88, 214, 141, .28);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-upcoming .pt-appt-mon { color: #8fe6b5 !important; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-unknown {
  background: linear-gradient(160deg, rgba(255, 200, 87, .14), rgba(255, 200, 87, .04));
  border-color: rgba(255, 200, 87, .28);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-unknown .pt-appt-mon { color: #ffd98a !important; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-past {
  background: rgba(255, 255, 255, .035); border-color: hsl(var(--stroke));
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-past .pt-appt-mon { color: hsl(var(--muted)) !important; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile-past .pt-appt-day { color: hsl(var(--muted)); }

.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-leadcopy {
  flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; gap: 10px;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-row {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 8px 14px; flex-wrap: wrap;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-doc {
  display: flex; align-items: center; gap: 11px; min-width: 0;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-avatar {
  width: 40px; height: 40px; border-radius: 50%; flex-shrink: 0; display: grid; place-items: center;
  font-size: 12px; font-weight: 800; letter-spacing: .04em; color: #f6c4d8;
  background: linear-gradient(140deg, rgba(246, 166, 193, .24), rgba(201, 87, 139, .14));
  border: 1px solid rgba(246, 166, 193, .28);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-doc-copy { min-width: 0; }
.stApp .block-container:has(.st-key-pt_welcome) h3.pt-appt-docname {
  margin: 0 !important; padding: 0 !important; font-family: inherit !important;
  font-size: 16px !important; font-weight: 650 !important; line-height: 1.3 !important; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-specialty {
  display: block; margin-top: 1px; font-size: 11.5px; font-weight: 600; letter-spacing: .02em;
  line-height: 1.4; color: #f3a9c8 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-tone-past .pt-appt-specialty { color: hsl(var(--muted)) !important; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-tone-past .pt-appt-avatar { color: hsl(var(--muted)); border-color: hsl(var(--stroke)); background: rgba(255, 255, 255, .04); }

/* Colourful status badges */
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px 5px 9px; border-radius: 999px;
  border: 1px solid transparent; white-space: nowrap; line-height: 1.3;
  font-size: 11px; font-weight: 700; letter-spacing: .015em;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-dot {
  width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; background: currentColor;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-today {
  color: #ffd98a !important; background: rgba(255, 200, 87, .13); border-color: rgba(255, 200, 87, .34);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-today .pt-appt-badge-dot {
  box-shadow: 0 0 0 3px rgba(255, 200, 87, .16); animation: pulse-soft 2s ease infinite;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-soon {
  color: #ffc0da !important; background: rgba(232, 117, 165, .16); border-color: rgba(232, 117, 165, .40);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-soon .pt-appt-badge-dot { box-shadow: 0 0 0 3px rgba(232, 117, 165, .16); }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-upcoming {
  color: #86e3b0 !important; background: rgba(88, 214, 141, .12); border-color: rgba(88, 214, 141, .32);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-upcoming .pt-appt-badge-dot { box-shadow: 0 0 0 3px rgba(88, 214, 141, .14); }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-past {
  color: #bdb3c8 !important; background: rgba(255, 255, 255, .05); border-color: hsl(var(--stroke));
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-past .pt-appt-badge-dot { box-shadow: 0 0 0 3px rgba(255, 255, 255, .06); }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-unknown {
  color: #ffd98a !important; background: rgba(255, 200, 87, .13); border-color: rgba(255, 200, 87, .34);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-unknown .pt-appt-badge-dot { box-shadow: 0 0 0 3px rgba(255, 200, 87, .16); }

/* Time + clinic facts */
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-facts {
  display: flex; align-items: center; flex-wrap: wrap; gap: 6px 8px;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact {
  display: inline-flex; align-items: center; gap: 6px; max-width: 100%;
  padding: 5px 10px 5px 8px; border-radius: 9px;
  background: rgba(255, 255, 255, .035); border: 1px solid hsl(var(--stroke) / .72);
  font-size: 11.5px; line-height: 1.4; color: hsl(var(--muted)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact strong {
  color: hsl(var(--text)); font-weight: 650; letter-spacing: .01em;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact-ico {
  display: inline-grid; place-items: center; width: 14px; height: 14px; flex-shrink: 0; color: #f3a9c8;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact-ico svg { display: block; width: 14px; height: 14px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact > span:last-child { min-width: 0; overflow-wrap: anywhere; }

/* Reason note */
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason {
  display: flex; align-items: flex-start; gap: 9px; padding: 9px 12px; border-radius: 11px;
  background: rgba(246, 166, 193, .055); border: 1px solid rgba(246, 166, 193, .13);
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason-ico {
  display: inline-grid; place-items: center; width: 15px; height: 15px; margin-top: 2px; flex-shrink: 0; color: #f3a9c8;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason-ico svg { display: block; width: 15px; height: 15px; }
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason-label {
  display: block; margin-bottom: 1px; font-size: 9.5px; font-weight: 700; letter-spacing: .14em;
  line-height: 1.4; text-transform: uppercase; color: #f3a9c8 !important;
}
.stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason p {
  margin: 0 !important; font-size: 12.5px !important; line-height: 1.5 !important;
  color: hsl(var(--text) / .92) !important; overflow-wrap: anywhere;
}

/* Reschedule disclosure inside a card */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] {
  margin: 0 !important; background: rgba(255, 255, 255, .024) !important;
  border: 1px solid hsl(var(--stroke) / .9) !important; border-radius: 14px !important;
  box-shadow: none !important; overflow: hidden;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] details {
  border: none !important; background: transparent !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] summary {
  padding: 10px 13px !important; min-height: 40px; border-radius: 14px !important;
  background: transparent !important; list-style: none;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] summary:hover {
  background: rgba(246, 166, 193, .055) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] summary p {
  margin: 0 !important; font-size: 12.5px !important; font-weight: 600 !important; letter-spacing: .01em;
  color: hsl(var(--text)) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] summary span[data-testid="stIconMaterial"] {
  color: #f3a9c8 !important; font-size: 18px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] details[open] > summary {
  border-bottom: 1px solid hsl(var(--stroke) / .75) !important; border-radius: 14px 14px 0 0 !important;
  background: rgba(246, 166, 193, .045) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpanderDetails"] {
  padding: 13px 13px 14px !important; background: transparent !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpanderDetails"] > div {
  gap: 11px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] { width: auto !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button {
  width: auto !important; min-width: 214px; height: 44px !important; min-height: 44px !important; padding: 0 24px !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important; gap: 8px !important;
  border: none !important; border-radius: 999px !important;
  background: linear-gradient(100deg, #F6A6C1 0%, #E875A5 52%, #C9578B 100%) !important; color: #1a0a12 !important;
  box-shadow: 0 10px 24px rgba(201, 87, 139, .26), inset 0 1px 0 rgba(255, 255, 255, .30) !important;
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button:hover {
  filter: brightness(1.06) !important; transform: translateY(-1px);
  box-shadow: 0 14px 30px rgba(201, 87, 139, .34), inset 0 1px 0 rgba(255, 255, 255, .32) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button:focus-visible {
  outline: 2px solid #f6a6c1 !important; outline-offset: 3px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button > div {
  flex: 0 0 auto !important; width: auto !important; justify-content: center !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button p {
  margin: 0 !important; color: #1a0a12 !important;
  font-size: 13px !important; font-weight: 700 !important; line-height: 1.2 !important;
}

/* Card action row (calendar / report / cancel) */
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] { gap: 0 !important; }
html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] {
  flex-direction: row !important; flex-wrap: nowrap !important; align-items: stretch !important;
  gap: 8px !important; width: 100% !important;
}
html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
  width: auto !important; flex: 1 1 0 !important; min-width: 0 !important; padding: 0 !important;
}
html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:only-child {
  flex: 0 0 auto !important; width: auto !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
  gap: 0 !important; height: 100% !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"],
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] { width: 100% !important; }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button {
  width: 100% !important; height: 42px !important; min-height: 42px !important; padding: 0 12px !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important; gap: 7px !important;
  border-radius: 12px !important; border: 1px solid hsl(var(--stroke)) !important;
  background: rgba(255, 255, 255, .035) !important; color: hsl(var(--text)) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .03) !important; filter: none !important;
  transition: background .18s ease, border-color .18s ease, color .18s ease, transform .18s ease !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button:hover,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button:hover {
  background: rgba(246, 166, 193, .09) !important; border-color: rgba(246, 166, 193, .34) !important;
  filter: none !important; transform: translateY(-1px);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button:active,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button:active {
  transform: translateY(0);
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button:focus-visible,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button:focus-visible {
  outline: 2px solid #f6a6c1 !important; outline-offset: 2px !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button > div,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button > div {
  flex: 0 1 auto !important; width: auto !important; min-width: 0; justify-content: center !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button p,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button p {
  margin: 0 !important; color: inherit !important; font-size: 12px !important; font-weight: 650 !important;
  line-height: 1.2 !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button::before,
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button::before {
  content: ''; width: 15px; height: 15px; flex: 0 0 auto; background-color: currentColor;
  -webkit-mask: var(--pt-act-ico) center / contain no-repeat; mask: var(--pt-act-ico) center / contain no-repeat;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_ics_"] button { --pt-act-ico: var(--pt-mask-calplus); }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_dl_appt_report_"] button { --pt-act-ico: var(--pt-mask-download); }
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_cancel_"] div[data-testid="stButton"] button {
  --pt-act-ico: var(--pt-mask-trash);
  color: #ff9fb0 !important; border-color: rgba(255, 130, 150, .26) !important; background: rgba(255, 107, 129, .065) !important;
}
.stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_cancel_"] div[data-testid="stButton"] button:hover {
  color: #ffd0d8 !important; border-color: rgba(255, 130, 150, .50) !important; background: rgba(255, 107, 129, .14) !important;
}

/* ----------------------- Dark pickers rendered at body level (portals) --
   Only active while the Appointments booking card is on the page, so no
   other page or the sign-in gate is affected. */
body:has(.st-key-pt_book_card) div:has(> [role="listbox"]) {
  background: #171014 !important; border: 1px solid hsl(var(--stroke)) !important;
  border-radius: 14px !important; box-shadow: 0 20px 48px rgba(0, 0, 0, .55) !important;
}
body:has(.st-key-pt_book_card) [role="listbox"] {
  scrollbar-width: thin; scrollbar-color: rgba(246, 166, 193, .35) transparent;
}
body:has(.st-key-pt_book_card) [role="listbox"]::-webkit-scrollbar { width: 8px; }
body:has(.st-key-pt_book_card) [role="listbox"]::-webkit-scrollbar-thumb { background: rgba(246, 166, 193, .28); border-radius: 999px; }
body:has(.st-key-pt_book_card) [role="listbox"] [role="option"] [data-item-hl] {
  display: flex; align-items: center; border-radius: 8px !important;
  color: #efe2e8 !important; background: transparent !important;
  font-size: 13px !important; font-weight: 500 !important;
}
body:has(.st-key-pt_book_card) [role="listbox"] [role="option"][data-selected="true"] [data-item-hl] {
  background: rgba(232, 117, 165, .20) !important; color: #ffd3e4 !important;
}
body:has(.st-key-pt_book_card) [role="listbox"] [role="option"]:hover [data-item-hl],
body:has(.st-key-pt_book_card) [role="listbox"] [role="option"][data-focused="true"] [data-item-hl] {
  background: rgba(246, 166, 193, .12) !important; color: #fff !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] {
  padding: 12px 14px !important; border-radius: 16px !important;
  background: #171014 !important; color: #f3e7ec !important;
  border: 1px solid hsl(var(--stroke)) !important;
  box-shadow: 0 22px 52px rgba(0, 0, 0, .58) !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] [role="application"] { color: #f3e7ec !important; }
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] header button { color: #f3e7ec !important; }
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] header button[aria-label="Previous month"],
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] header button[aria-label="Next month"] { color: #f3a9c8 !important; }
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] header button[aria-disabled="true"] {
  color: rgba(214, 180, 193, .26) !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] header button:not([aria-disabled="true"]):hover {
  background: rgba(246, 166, 193, .1) !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] th {
  color: #c79ab0 !important; font-size: 10.5px !important; font-weight: 700 !important; letter-spacing: .04em;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] td [role="button"] {
  color: #efe2e8 !important; font-size: 12.5px !important; font-weight: 500 !important; border-radius: 9px !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] td [role="button"]:hover:not([aria-disabled="true"]) {
  background: rgba(246, 166, 193, .16) !important; color: #fff !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] td [role="button"][aria-disabled="true"] {
  color: rgba(214, 180, 193, .28) !important; background: transparent !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] td [role="button"][data-selected="true"] {
  background: linear-gradient(135deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%) !important;
  color: #1a0a12 !important; font-weight: 800 !important;
  box-shadow: 0 4px 12px rgba(201, 87, 139, .35) !important;
}
body:has(.st-key-pt_book_card) [data-testid="stDateInputCalendar"] td [role="button"][data-today="true"]:not([data-selected="true"]) {
  color: #ffd3e4 !important; box-shadow: inset 0 0 0 1px rgba(246, 166, 193, .5) !important;
}

/* ------------------------------------------------------ Responsive rules */
@media (max-width: 900px) {
  /* Stack the linking card into a context block above the form. */
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) {
    flex-direction: column !important; gap: 18px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"] {
    flex: 0 0 auto !important; width: 100% !important; max-width: none !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"]:first-child {
    padding-right: 0 !important; padding-bottom: 18px !important;
    border-right: none !important; border-bottom: 1px solid hsl(var(--stroke) / .9) !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"]:last-child {
    padding-left: 0 !important; padding-top: 0 !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {
    height: auto !important; justify-content: flex-start !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) p.pt-link-desc { max-width: 640px; }

  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero { flex-direction: column; align-items: flex-start; gap: 14px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-id { flex: 0 0 auto; align-items: flex-start; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-status { flex-direction: row; flex-wrap: wrap; align-items: center; gap: 6px 12px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-meta { text-align: left; }

  /* Appointments: keep the card action row horizontal and let it wrap 2-up. */
  html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] {
    flex-direction: row !important; flex-wrap: wrap !important; gap: 8px !important;
  }
  html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    flex: 1 1 200px !important; width: auto !important; max-width: none !important; min-width: 0 !important;
  }
}

@media (max-width: 620px) {
  /* Extra bottom room so the floating AI button never covers the form. */
  .stApp .block-container:has(.st-key-pt_welcome) { padding-bottom: calc(112px + env(safe-area-inset-bottom, 0px)) !important; }

  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome { padding: 18px 16px !important; border-radius: 20px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome::before { left: 18px; right: 18px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero { gap: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero::before { top: -24px; right: -30px; width: 240px; height: 130px; opacity: .32; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-id { gap: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-avatar {
    width: 44px !important; height: 44px !important; border-radius: 13px !important; font-size: 14.5px !important;
    box-shadow: 0 0 0 4px rgba(246, 166, 193, .09), 0 9px 20px rgba(201, 87, 139, .28), inset 0 1px 0 rgba(255, 255, 255, .38);
  }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-eyebrow { gap: 7px !important; font-size: 9.5px !important; letter-spacing: .17em !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-rule { width: 14px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) h1.pt-hero-title { margin-top: 4px !important; font-size: clamp(1.6rem, 7vw, 1.85rem) !important; line-height: 1.07 !important; }
  .stApp .block-container:has(.st-key-pt_welcome) p.pt-hero-sub { margin-top: 5px !important; font-size: 12.5px !important; line-height: 1.55 !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-status { gap: 5px 10px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-status-pill { padding: 5px 10px !important; font-size: 10.5px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-hero-meta { font-size: 10.75px !important; }

  /* Compact dark menu tiles so the onboarding card stays within easy reach. */
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stHorizontalBlock"] { gap: 7px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] { gap: 7px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button {
    height: 38px !important; min-height: 38px !important; padding: 0 9px !important; gap: 7px !important; border-radius: 11px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button p { font-size: 11.5px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button span[data-testid="stIconMaterial"] { font-size: 16px !important; }

  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] { padding: 20px 16px 18px !important; border-radius: 20px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"]::before { left: 18px; right: 18px; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) { gap: 15px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"]:first-child {
    padding-bottom: 15px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(.pt-link-head) > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] { gap: 10px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-head { gap: 11px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-icon { width: 38px !important; height: 38px !important; border-radius: 11px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-icon svg { width: 19px !important; height: 19px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-eyebrow { font-size: 9.5px !important; letter-spacing: .17em !important; }
  .stApp .block-container:has(.st-key-pt_welcome) h2.pt-link-title { font-size: clamp(1.55rem, 6.8vw, 1.75rem) !important; line-height: 1.08 !important; }
  .stApp .block-container:has(.st-key-pt_welcome) p.pt-link-desc { font-size: 12.5px !important; line-height: 1.6 !important; }
  .stApp .block-container:has(.st-key-pt_welcome) ul.pt-link-points { gap: 6px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) ul.pt-link-points li { font-size: 11.5px !important; gap: 8px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-check { width: 16px !important; height: 16px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-helper { font-size: 10.75px !important; }

  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) {
    flex-direction: column !important; flex-wrap: nowrap !important; gap: 10px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"]:first-child,
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > [class*="st-key-link_id_input_"]) > div[data-testid="stColumn"]:last-child {
    flex: 0 0 auto !important; width: 100% !important; max-width: 100% !important; min-width: 0 !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] [data-testid="stTextInputRootElement"] {
    height: 50px !important; min-height: 50px !important; border-radius: 13px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_input_"] div[data-testid="stTextInput"] input {
    height: 50px !important; min-height: 50px !important; font-size: 16px !important; border-radius: 13px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button {
    height: 50px !important; min-height: 50px !important; font-size: 14px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-link_id_btn_"] div[data-testid="stButton"] button p { font-size: 14px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-link-foot { font-size: 11px !important; padding-top: 11px !important; }

  /* Appointments: tighter booking card + cards, 16px fields so iOS never zooms. */
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card { padding: 20px 18px !important; border-radius: 20px !important; gap: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card::before { left: 18px; right: 18px; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card .pt-book-head { gap: 11px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card .pt-book-headmain { gap: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card .pt-panel-icon { width: 40px !important; height: 40px !important; border-radius: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card .pt-panel-icon svg { width: 19px !important; height: 19px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card .pt-panel-eyebrow { font-size: 9.5px !important; letter-spacing: .17em !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card h2.pt-panel-title,
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_appts_section h2.pt-panel-title {
    font-size: clamp(1.7rem, 7vw, 1.95rem) !important; line-height: 1.08 !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-book-idchip { padding: 6px 11px !important; font-size: 10.5px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) p.pt-book-note { padding: 10px 12px !important; font-size: 11.5px !important; }

  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextInput"] input,
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] div[data-testid="stTextInput"] input {
    height: 48px !important; min-height: 48px !important; font-size: 16px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"] { min-height: 48px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stSelectbox"] input[role="combobox"] {
    height: 46px !important; font-size: 16px !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stDateInputField"],
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stDateInputField"] { height: 48px !important; min-height: 48px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [data-testid="stDateInputField"] [role="spinbutton"] { font-size: 16px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card [data-testid="stTimeInputTimeDisplay"],
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stTimeInputTimeDisplay"] { height: 48px !important; min-height: 48px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [data-testid="stTimeInputTimeDisplay"] [role="spinbutton"] { font-size: 16px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stTextArea"] textarea { font-size: 16px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button { height: 50px !important; min-height: 50px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_book_appt_btn"] div[data-testid="stButton"] button p { font-size: 14px !important; }

  .stApp .block-container:has(.st-key-pt_welcome) .pt-appts-count { margin-bottom: 2px; padding: 5px 11px; font-size: 10.5px; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] { padding: 17px 16px !important; border-radius: 20px !important; gap: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"]::before { left: 16px; right: 16px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt { gap: 12px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-lead { gap: 12px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-datetile { width: 60px; padding: 9px 4px 8px; border-radius: 14px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-mon { font-size: 8.5px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-day { font-size: 26px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-wk { font-size: 9.5px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-leadcopy { gap: 9px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-avatar { width: 36px; height: 36px; font-size: 11px; }
  .stApp .block-container:has(.st-key-pt_welcome) h3.pt-appt-docname { font-size: 15px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-specialty { font-size: 11px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge { padding: 4px 10px 4px 8px; font-size: 10.5px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-fact { font-size: 11px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason { padding: 8px 10px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-reason p { font-size: 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpander"] summary { padding: 10px 12px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"] [data-testid="stExpanderDetails"] { padding: 12px 12px 13px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] { width: 100% !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-resched_save_"] div[data-testid="stButton"] button { width: 100% !important; min-width: 0 !important; height: 46px !important; min-height: 46px !important; }

  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty { padding: 17px 16px; border-radius: 18px; gap: 12px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty-icon { width: 40px; height: 40px; border-radius: 12px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty strong { font-size: 13px; }
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-empty .pt-appt-empty-copy { font-size: 11.5px; }
}

@media (min-width: 561px) {
  /* The three-field contact row wraps 2+1 earlier so long emails stay readable. */
  html body .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:nth-child(3)) > div[data-testid="stColumn"] {
    flex-basis: 235px !important;
  }
}

@media (max-width: 560px) {
  /* Booking form fields + card actions stack full width on phones. */
  html body .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important;
  }
  html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] {
    flex-direction: column !important; flex-wrap: nowrap !important; gap: 8px !important;
  }
  html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
  html body .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:only-child {
    flex: 0 0 auto !important; width: 100% !important;
  }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stButton"] button,
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_actions_"] div[data-testid="stDownloadButton"] button {
    height: 44px !important; min-height: 44px !important;
  }
}

@media (max-width: 380px) {
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome { padding: 16px 14px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"] { padding: 18px 14px 16px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) h1.pt-hero-title { font-size: 1.55rem !important; }
  .stApp .block-container:has(.st-key-pt_welcome) h2.pt-link-title { font-size: 1.5rem !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button { padding: 0 7px !important; gap: 6px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button p { font-size: 11px !important; }
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-mobile_portal_nav div[data-testid="stButton"] button span[data-testid="stIconMaterial"] { font-size: 15px !important; }
}

@media (prefers-reduced-motion: reduce) {
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_welcome,
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_link_card_"],
  .stApp .block-container:has(.st-key-pt_welcome) .st-key-pt_book_card,
  .stApp .block-container:has(.st-key-pt_welcome) [class*="st-key-pt_appt_card_"],
  .stApp .block-container:has(.st-key-pt_welcome) .pt-status-dot,
  .stApp .block-container:has(.st-key-pt_welcome) .pt-appt-badge-today .pt-appt-badge-dot { animation: none !important; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(PT_CSS, unsafe_allow_html=True)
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
render_floating_ai_widget()

# ------------------------------------------------------------------- Auth gate
browser_cookies = get_browser_cookies()

st.session_state.setdefault("patient_authenticated", False)
st.session_state.setdefault("patient_user_id", "")
st.session_state.setdefault("patient_id", "")
st.session_state.setdefault("patient_name", "")
st.session_state.setdefault("patient_email", "")

if not st.session_state["patient_authenticated"] and browser_cookies:
    restored = restore_patient_login_from_cookies(browser_cookies)
    if restored:
        st.session_state["patient_authenticated"] = True
        st.session_state["patient_user_id"] = restored["patient_user_id"]
        st.session_state["patient_id"] = restored["patient_id"]
        st.session_state["patient_name"] = restored["patient_name"]
        st.session_state["patient_email"] = restored["email"]

if not st.session_state["patient_authenticated"]:
    st.markdown('<div class="login-topspace"></div>', unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 1.15, 1])
    with col_center:
        with st.container(key="login_card", border=True):
            st.markdown(
                f"""
                <div class="login-badge"><span class="dot"></span> Patient access only</div>
                <div class="login-logo">
                  {logo_img_tag(150)}
                  <p>Sign in to view your portal.</p>
                </div>
                <div class="login-divider"></div>
                <a class="btn btn-primary" href="/Patient_Login" target="_self"
                   style="width:100%; justify-content:center; box-sizing:border-box;">Go to sign in</a>
                """,
                unsafe_allow_html=True,
            )
    st.stop()

patient_name = st.session_state.get("patient_name") or "Patient"
patient_id = st.session_state.get("patient_id", "")
patient_user_id = st.session_state.get("patient_user_id", "")
patient_email = st.session_state.get("patient_email", "")
patient_initials = "".join(part[0].upper() for part in patient_name.split()[:2]) or "PT"

# ----------------------------------------------- Data scoped to this patient
# patient_id (the clinic chart ID) is only set once the patient links it --
# guard against matching on it being blank, since legacy/incomplete rows
# could also have an empty patient_id and would otherwise look like a match.
raw_history = read_screening_history()
my_records = [r for r in raw_history if patient_id and (r.get("patient_id") or "").strip() == patient_id]
my_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)

# Appointments this patient booked themselves are tagged with their own
# account id (patient_user_id) so booking works before any ID is linked;
# once linked, appointments the clinic booked under that chart ID (which
# carry a patient_id but no patient_user_id) show up too.
raw_appointments = read_appointments()
my_appointments = [
    a for a in raw_appointments
    if (a.get("patient_user_id") or "").strip() == patient_user_id
    or (patient_id and (a.get("patient_id") or "").strip() == patient_id)
]

with st.sidebar:
    if not (browser_cookies and browser_cookies.get(PATIENT_AUTH_COOKIE_NAME)):
        set_patient_login_cookie(
            patient_user_id=st.session_state.get("patient_user_id", ""),
            patient_id=patient_id,
            patient_name=patient_name,
            email=st.session_state.get("patient_email", ""),
            remember=True,
        )
    st.markdown(
        f"""
        <div class="brand">
          {logo_img_tag(120)}
        </div>
        <div class="profile" style="border-top:none; padding-top:0; margin:18px 0 16px;">
          <div class="avatar">{patient_initials}</div>
          <div>
            <strong>{patient_name}</strong>
            <span>{f'Patient ID {patient_id}' if patient_id else 'Patient ID not linked'}</span>
          </div>
        </div>
        <a class="btn btn-outline" href="/" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          &larr; Back to Home
        </a>
        """,
        unsafe_allow_html=True,
    )
    NAV_ITEMS = [
        ("Screening Reports", "description"),
        ("Appointments", "event"),
        ("Medical History", "folder_shared"),
        ("AI Assistant", "smart_toy"),
        ("Notifications", "notifications"),
        ("Education", "school"),
        ("Profile Settings", "settings"),
    ]
    st.session_state.setdefault("patient_dashboard_section", "Screening Reports")
    with st.container(key="sidebar-nav"):
        for label, icon in NAV_ITEMS:
            is_active = st.session_state["patient_dashboard_section"] == label
            slug = label.replace(" ", "_")
            with st.container(key=f"navitem-{slug}-active" if is_active else f"navitem-{slug}"):
                if st.button(label, key=f"navbtn_{slug}", icon=f":material/{icon}:", use_container_width=True):
                    st.session_state["patient_dashboard_section"] = label
                    st.rerun()
    section = st.session_state["patient_dashboard_section"]
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Sign out", key="patient_logout_btn", use_container_width=True):
        for k in ("patient_authenticated", "patient_user_id", "patient_id", "patient_name", "patient_email"):
            st.session_state.pop(k, None)
        clear_patient_login_cookie()
        time.sleep(0.6)
        st.switch_page("pages/Patient_Login.py")

_hero_first = _html.escape((patient_name.split() or ["there"])[0])
_hero_id = _html.escape(patient_id)
if patient_id:
    _hero_status = '<span class="pt-status-pill is-linked"><span class="pt-status-dot"></span>Records linked</span>'
    _hero_meta = f"Patient ID&nbsp;<strong>{_hero_id}</strong>"
else:
    _hero_status = '<span class="pt-status-pill is-unlinked"><span class="pt-status-dot"></span>Patient ID not linked</span>'
    _hero_meta = "Link your ID below to unlock reports"

with st.container(key="pt_welcome"):
    st.markdown(
        f"""
        <section class="pt-hero">
          <div class="pt-hero-id">
            <div class="pt-hero-avatar" aria-hidden="true">{patient_initials}</div>
            <div class="pt-hero-copy">
              <div class="pt-hero-eyebrow"><span class="pt-hero-rule" aria-hidden="true"></span>Patient Portal</div>
              <h1 class="pt-hero-title">Welcome back, <em>{_hero_first}.</em></h1>
              <p class="pt-hero-sub">Your screening reports, appointments, and account -- all in one place.</p>
            </div>
          </div>
          <div class="pt-hero-status">
            {_hero_status}
            <span class="pt-hero-meta">{_hero_meta}</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

with st.container(key="mobile_portal_nav"):
    m_cols = st.columns(2)
    for idx, (label, icon) in enumerate(NAV_ITEMS):
        slug = label.replace(" ", "_")
        m_key = f"mnavitem-active-{slug}" if section == label else f"mnavitem-{slug}"
        with m_cols[idx % 2]:
            with st.container(key=m_key):
                if st.button(label, key=f"mnavbtn_{slug}", icon=f":material/{icon}:", use_container_width=True):
                    st.session_state["patient_dashboard_section"] = label
                    st.rerun()

today = datetime.date.today()


def _appt_sort_key(a: dict):
    try:
        return datetime.datetime.strptime(f"{a['appt_date']} {a['appt_time']}", "%Y-%m-%d %H:%M")
    except (ValueError, KeyError):
        return datetime.datetime.max


my_appointments.sort(key=_appt_sort_key)


def _initials(name: str) -> str:
    """Two-letter monogram for a doctor's avatar, ignoring titles like Dr."""
    cleaned = re.sub(r"^(dr|prof|mr|mrs|ms|miss)\.?\s+", "", str(name or "").strip(), flags=re.I)
    parts = [p for p in re.split(r"[\s.]+", cleaned) if p]
    if not parts:
        return "DR"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _fmt_appt_time(raw) -> str:
    """Render a stored 24h HH:MM time as a friendly 12h label."""
    try:
        return datetime.datetime.strptime(str(raw).strip(), "%H:%M").strftime("%I:%M %p").lstrip("0")
    except (ValueError, TypeError):
        return "Time TBC"


def _render_link_id_prompt(key_suffix: str) -> None:
    """Shown wherever reports/history need a linked Patient ID but the
    account doesn't have one yet -- a one-time step, not required at signup."""
    with st.container(key=f"pt_link_card_{key_suffix}"):
        link_intro, link_form = st.columns([0.94, 1.06], gap="small")

        with link_intro:
            st.markdown(
                f"""
                <div class="pt-link-head">
                  <span class="pt-link-icon" aria-hidden="true">{PT_ICONS["idcard"]}</span>
                  <span class="pt-link-eyebrow">Connect your records</span>
                </div>
                <h2 class="pt-link-title">Link your <em>Patient ID.</em></h2>
                <p class="pt-link-desc">Enter the Patient ID from your clinic card or screening letter to connect
                this account to your mammogram reports and visits. You only need to do this once.</p>
                <ul class="pt-link-points">
                  <li><span class="pt-link-check" aria-hidden="true">{PT_ICONS["check"]}</span>Unlocks screening reports, medical history &amp; visits</li>
                  <li><span class="pt-link-check" aria-hidden="true">{PT_ICONS["check"]}</span>Matched privately to this account only</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )

        with link_form:
            st.markdown(
                """
                <div class="pt-link-formhead">
                  <span class="pt-link-label"><span class="pt-link-label-dot" aria-hidden="true"></span>Clinic Patient ID</span>
                  <span class="pt-link-helper">Printed on your clinic card or screening letter</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            link_error = ""
            link_col1, link_col2 = st.columns([1.7, 0.55], gap="small")
            with link_col1:
                entered_id = st.text_input(
                    "Patient ID", key=f"link_id_input_{key_suffix}",
                    placeholder="e.g. P-00001", label_visibility="collapsed",
                )
            with link_col2:
                if st.button("Link ID", key=f"link_id_btn_{key_suffix}", use_container_width=True):
                    ok, msg = link_patient_id(patient_user_id, entered_id)
                    if ok:
                        st.session_state["patient_id"] = msg
                        st.success("Patient ID linked.")
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        link_error = msg
            if link_error:
                st.error(link_error)
            st.markdown(
                f"""
                <div class="pt-link-foot">
                  <span aria-hidden="true">{PT_ICONS["shield"]}</span>
                  <span><strong>Private &amp; secure.</strong> Your ID is used only to match your records to this account.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ======================================================== Screening Reports
if section == "Screening Reports":
    if not patient_id:
        _render_link_id_prompt("reports")
    elif not my_records:
        st.markdown(
            """
            <div class="notice">
              <strong>No reports on file yet</strong>
              <span>Once your clinician logs a mammogram analysis under your Patient ID, it will appear
              here.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    for i, r in enumerate(my_records):
        pred = (r.get("predicted_class") or "").upper()
        tone = "amber" if pred == "MALIGNANT" else "green"
        with st.container(key=f"pt_report_{i}", border=True):
            header_col, image_col = st.columns([3, 1])
            with header_col:
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:14px; flex-wrap:wrap;">
                      <div>
                        <div class="eyebrow" style="margin-bottom:6px;">{r.get('timestamp', '')}</div>
                        <h3 style="font-size:15px; color:hsl(var(--text)); margin-bottom:2px;">{r.get('finding', 'n/a')}</h3>
                        <span style="color:hsl(var(--muted)); font-size:12px;">Screened by {r.get('doctor_name') or 'n/a'}</span>
                      </div>
                      <span class="status {tone}">{pred or 'N/A'}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class="summary-row" style="border-top:none;"><span>Image file</span><strong>{r.get('filename', 'n/a')}</strong></div>
                    <div class="summary-row"><span>Confidence</span><strong>{(lambda c: f'{float(c)*100:.1f}%' if c else 'n/a')(r.get('confidence'))}</strong></div>
                    """,
                    unsafe_allow_html=True,
                )
            image_path = (r.get("image_path") or "").strip()
            image_file = (REPORTS_DIR.parent / image_path) if image_path else None
            with image_col:
                if image_file and image_file.exists():
                    st.image(str(image_file), caption="Mammogram", use_container_width=True)
                else:
                    st.caption("No archived image (legacy entry).")

            gradcam_path = (r.get("gradcam_path") or "").strip()
            gradcam_file = (REPORTS_DIR.parent / gradcam_path) if gradcam_path else None
            if gradcam_file and gradcam_file.exists():
                with st.expander("Grad-CAM heatmap (model explanation)"):
                    st.image(str(gradcam_file), use_container_width=True)

            report_path = (r.get("report_path") or "").strip()
            report_file = (REPORTS_DIR.parent / report_path) if report_path else None
            if report_file and report_file.exists():
                with st.expander("View report"):
                    st.components.v1.html(report_file.read_text(encoding="utf-8"), height=700, scrolling=True)
            else:
                st.caption("Report file not found for this entry.")

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                if report_file and report_file.exists():
                    st.download_button(
                        "Download report (share with your doctor)", data=report_file.read_bytes(),
                        file_name=f"oncosense_report_{r.get('timestamp', '').replace(':', '').replace(' ', '_')}.html",
                        mime="text/html", use_container_width=True, key=f"pt_dl_report_{i}",
                    )
            with col_dl2:
                if image_file and image_file.exists():
                    st.download_button(
                        "Download mammogram image", data=image_file.read_bytes(),
                        file_name=f"oncosense_image_{r.get('timestamp', '').replace(':', '').replace(' ', '_')}.png",
                        mime="image/png", use_container_width=True, key=f"pt_dl_image_{i}",
                    )

# ============================================================= Appointments
elif section == "Appointments":
    with st.container(key="pt_book_card", border=True):
        book_id_chip = ""
        if patient_id:
            book_id_chip = (
                f'<span class="pt-book-idchip"><span>{PT_ICONS["idcard"]}</span>'
                f'Patient ID <strong>{_html.escape(str(patient_id))}</strong></span>'
            )
        st.markdown(
            f"""
            <div class="pt-book-head">
              <div class="pt-book-headmain">
                <span class="pt-panel-icon">{PT_ICONS["calendar_plus"]}</span>
                <div class="pt-book-headcopy">
                  <div class="pt-panel-eyebrow">Schedule a visit</div>
                  <h2 class="pt-panel-title">Book an <em>appointment.</em></h2>
                </div>
              </div>
              {book_id_chip}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="pt-book-note"><span class="pt-book-note-ico">{PT_ICONS["note"]}</span>'
            "<span>This records the appointment in OncoSense for your own tracking &mdash; it does not notify "
            "or confirm anything with the clinic, so please call or book with them directly as well.</span></p>",
            unsafe_allow_html=True,
        )
        pcol1, pcol2, pcol3 = st.columns(3)
        with pcol1:
            contact_name = st.text_input("Patient name", value=patient_name, key="pt_appt_contact_name")
        with pcol2:
            contact_phone = st.text_input("Phone number", key="pt_appt_contact_phone", placeholder="e.g. 98765 43210")
        with pcol3:
            contact_email = st.text_input("Email", value=patient_email, key="pt_appt_contact_email")

        specialist_option_labels = [f"{name} -- {specialty}, {clinic}" for name, specialty, clinic in SPECIALIST_OPTIONS]
        specialist_choice = st.selectbox(
            "Doctor / specialist", specialist_option_labels + ["Other (enter manually)"], key="pt_appt_specialist_choice",
        )
        st.caption(
            "A few real, publicly-sourced specialists to pick from -- verify current availability before "
            "relying on this for care. Not listed? Choose \"Other\" and enter their details."
        )

        if specialist_choice == "Other (enter manually)":
            scol1, scol2 = st.columns(2)
            with scol1:
                spec_name = st.text_input("Specialist name", key="pt_appt_specialist_name")
                spec_clinic = st.text_input("Clinic / hospital", key="pt_appt_clinic")
            with scol2:
                spec_specialty = st.selectbox(
                    "Specialty", ["Radiologist", "Breast Surgeon", "Medical Oncologist", "Breast Specialist / OB-GYN", "Other"],
                    key="pt_appt_specialty",
                )
                spec_phone = st.text_input("Phone", key="pt_appt_phone")
        else:
            chosen = SPECIALIST_OPTIONS[specialist_option_labels.index(specialist_choice)]
            spec_name, spec_specialty, spec_clinic = chosen[0], chosen[1], chosen[2]
            spec_phone = ""

        dcol1, dcol2 = st.columns(2)
        with dcol1:
            appt_date = st.date_input("Appointment date", key="pt_appt_date", min_value=today)
        with dcol2:
            appt_time = st.time_input("Appointment time", key="pt_appt_time", value=datetime.time(9, 0))

        reason = st.text_area(
            "Reason / notes", key="pt_appt_reason",
            placeholder="e.g. Follow-up on my latest screening result",
        )

        chosen_report_path = ""
        if my_records:
            report_labels = [f"{r.get('timestamp', 'n/a')} -- {(r.get('predicted_class') or 'n/a').upper()}" for r in my_records]
            report_choice = st.selectbox(
                "Share a report with this appointment (optional)", ["None"] + report_labels, key="pt_appt_report_choice",
            )
            if report_choice != "None":
                chosen_report_path = my_records[report_labels.index(report_choice)].get("report_path", "")

        if st.button("Book appointment", key="pt_book_appt_btn", use_container_width=True):
            spec_name_val = spec_name.strip() if isinstance(spec_name, str) else spec_name
            contact_name_val = contact_name.strip() if isinstance(contact_name, str) else contact_name
            if not spec_name_val:
                st.warning("Enter the specialist's name before booking.")
            elif not contact_name_val:
                st.warning("Enter the patient's name before booking.")
            else:
                add_appointment({
                    "patient_name": contact_name_val,
                    "patient_id": patient_id,
                    "patient_user_id": patient_user_id,
                    "patient_phone": contact_phone.strip() if isinstance(contact_phone, str) else contact_phone,
                    "patient_email": contact_email.strip() if isinstance(contact_email, str) else contact_email,
                    "specialist_name": spec_name_val,
                    "specialty": spec_specialty,
                    "clinic": spec_clinic.strip() if isinstance(spec_clinic, str) else spec_clinic,
                    "phone": spec_phone.strip() if isinstance(spec_phone, str) else spec_phone,
                    "appt_date": appt_date.strftime("%Y-%m-%d"),
                    "appt_time": appt_time.strftime("%H:%M"),
                    "reason": reason.strip(),
                    "report_path": chosen_report_path,
                    "doctor_name": "",
                    "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                st.success(f"Appointment recorded for {appt_date.strftime('%b %d, %Y')}.")
                time.sleep(0.6)
                st.rerun()

    with st.container(key="pt_appts_section"):
        appt_count = len(my_appointments)
        count_label = f"{appt_count} appointment{'s' if appt_count != 1 else ''}"
        st.markdown(
            f"""
            <div class="pt-appts-head">
              <div>
                <div class="pt-panel-eyebrow">Your schedule</div>
                <h2 class="pt-panel-title">My <em>appointments.</em></h2>
              </div>
              <span class="pt-appts-count"><span>{PT_ICONS["calendar"]}</span>{count_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not my_appointments:
            st.markdown(
                f"""
                <div class="pt-appt-empty">
                  <span class="pt-appt-empty-icon">{PT_ICONS["calendar_plus"]}</span>
                  <div>
                    <strong>No appointments booked yet</strong>
                    <span class="pt-appt-empty-copy">Use the form above to record your first visit. You can
                    reschedule it, add it to your calendar or cancel it at any time.</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        for appt in my_appointments:
            appt_id = appt["appointment_id"]
            try:
                a_date = datetime.datetime.strptime(appt["appt_date"], "%Y-%m-%d").date()
            except (ValueError, KeyError, TypeError):
                a_date = None
            days_away = (a_date - today).days if a_date else None
            if days_away is None:
                when_label, tone = "Date unknown", "unknown"
            elif days_away == 0:
                when_label, tone = "Today", "today"
            elif days_away == 1:
                when_label, tone = "Tomorrow", "soon"
            elif days_away > 1:
                when_label, tone = (f"In {days_away} days", "soon" if days_away <= 3 else "upcoming")
            else:
                when_label, tone = f"{abs(days_away)} days ago", "past"

            spec_name_txt = str(appt.get("specialist_name") or "").strip() or "Specialist"
            spec_specialty_txt = str(appt.get("specialty") or "").strip()
            spec_clinic_txt = str(appt.get("clinic") or "").strip()
            time_txt = _fmt_appt_time(appt.get("appt_time", ""))
            reason_txt = str(appt.get("reason") or "").strip()

            if a_date:
                tile_html = (
                    f'<div class="pt-appt-datetile pt-appt-datetile-{tone}" aria-hidden="true">'
                    f'<span class="pt-appt-mon">{a_date.strftime("%b %Y")}</span>'
                    f'<span class="pt-appt-day">{a_date.day}</span>'
                    f'<span class="pt-appt-wk">{a_date.strftime("%a")}</span></div>'
                )
            else:
                tile_html = (
                    f'<div class="pt-appt-datetile pt-appt-datetile-{tone}" aria-hidden="true">'
                    '<span class="pt-appt-mon">Date</span>'
                    '<span class="pt-appt-day">&ndash;</span>'
                    '<span class="pt-appt-wk">TBC</span></div>'
                )
            specialty_html = (
                f'<span class="pt-appt-specialty">{_html.escape(spec_specialty_txt)}</span>'
                if spec_specialty_txt else ""
            )
            reason_html = ""
            if reason_txt:
                reason_html = (
                    '<div class="pt-appt-reason">'
                    f'<span class="pt-appt-reason-ico">{PT_ICONS["note"]}</span>'
                    '<div><span class="pt-appt-reason-label">Reason for visit</span>'
                    f"<p>{_html.escape(reason_txt)}</p></div></div>"
                )

            with st.container(key=f"pt_appt_card_{appt_id}", border=True):
                st.markdown(
                    f"""
                    <div class="pt-appt pt-appt-tone-{tone}">
                      {tile_html}
                      <div class="pt-appt-leadcopy">
                        <div class="pt-appt-row">
                          <div class="pt-appt-doc">
                            <span class="pt-appt-avatar" aria-hidden="true">{_html.escape(_initials(spec_name_txt))}</span>
                            <div class="pt-appt-doc-copy">
                              <h3 class="pt-appt-docname">{_html.escape(spec_name_txt)}</h3>
                              {specialty_html}
                            </div>
                          </div>
                          <span class="pt-appt-badge pt-appt-badge-{tone}"><span class="pt-appt-badge-dot"></span>{_html.escape(when_label)}</span>
                        </div>
                        <div class="pt-appt-facts">
                          <span class="pt-appt-fact"><span class="pt-appt-fact-ico">{PT_ICONS["clock"]}</span><span>Time&nbsp;<strong>{_html.escape(time_txt)}</strong></span></span>
                          <span class="pt-appt-fact"><span class="pt-appt-fact-ico">{PT_ICONS["pin"]}</span><span>{_html.escape(spec_clinic_txt or "Clinic TBC")}</span></span>
                        </div>
                        {reason_html}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Reschedule", icon=":material/edit_calendar:"):
                    try:
                        cur_date = datetime.datetime.strptime(appt["appt_date"], "%Y-%m-%d").date()
                    except (ValueError, KeyError, TypeError):
                        cur_date = today
                    try:
                        cur_time = datetime.datetime.strptime(appt.get("appt_time", "09:00"), "%H:%M").time()
                    except (ValueError, TypeError):
                        cur_time = datetime.time(9, 0)
                    rcol1, rcol2 = st.columns(2)
                    with rcol1:
                        new_date = st.date_input(
                            "New date", value=max(cur_date, today), min_value=today,
                            key=f"resched_date_{appt_id}",
                        )
                    with rcol2:
                        new_time = st.time_input("New time", value=cur_time, key=f"resched_time_{appt_id}")
                    if st.button("Save new date/time", key=f"resched_save_{appt_id}", use_container_width=True):
                        update_appointment(appt_id, {
                            "appt_date": new_date.strftime("%Y-%m-%d"), "appt_time": new_time.strftime("%H:%M"),
                        })
                        st.success("Appointment rescheduled.")
                        time.sleep(0.5)
                        st.rerun()

                action_specs = []
                if a_date:
                    try:
                        a_time = datetime.datetime.strptime(appt.get("appt_time", "09:00"), "%H:%M").time()
                    except (ValueError, TypeError):
                        a_time = datetime.time(9, 0)
                    start_dt = datetime.datetime.combine(a_date, a_time)
                    ics_text = build_ics_event(
                        summary=f"Appointment with {appt.get('specialist_name', 'n/a')} ({appt.get('specialty', 'n/a')})",
                        description=f"Reason: {appt.get('reason') or 'n/a'}\nBooked via OncoSense patient portal.",
                        start=start_dt, end=start_dt + datetime.timedelta(minutes=30), location=appt.get("clinic") or "",
                    )
                    action_specs.append(("ics", "Add to calendar", "download", {
                        "data": ics_text.encode("utf-8"),
                        "file_name": f"appointment_{appt_id}.ics",
                        "mime": "text/calendar",
                        "key": f"pt_ics_{appt_id}",
                    }))
                report_path = (appt.get("report_path") or "").strip()
                report_file = (REPORTS_DIR.parent / report_path) if report_path else None
                if report_file and report_file.exists():
                    action_specs.append(("report", "Download shared report", "download", {
                        "data": report_file.read_bytes(),
                        "file_name": f"oncosense_report_{patient_id}.html",
                        "mime": "text/html",
                        "key": f"pt_dl_appt_report_{appt_id}",
                    }))
                action_specs.append(("cancel", "Cancel appointment", "button", {"key": f"pt_cancel_{appt_id}"}))

                with st.container(key=f"pt_appt_actions_{appt_id}"):
                    acols = st.columns(len(action_specs), gap="small")
                    for acol, (_, label, kind, kwargs) in zip(acols, action_specs):
                        with acol:
                            if kind == "download":
                                st.download_button(label, use_container_width=True, **kwargs)
                            elif st.button(label, use_container_width=True, **kwargs):
                                delete_appointment(appt_id)
                                st.rerun()

# =========================================================== Medical History
elif section == "Medical History":
    if not patient_id:
        _render_link_id_prompt("history")
    elif not my_records:
        st.caption("No medical history on file yet.")
    for i, r in enumerate(my_records):
        with st.container(key=f"pt_history_{i}", border=True):
            st.markdown(
                f"""
                <div class="eyebrow" style="margin-bottom:8px;">{r.get("timestamp", "n/a")}</div>
                <span style="color:hsl(var(--muted)); font-size:12px;">Screened by {r.get('doctor_name') or 'n/a'}</span>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="summary-row" style="border-top:none;"><span>Age at visit</span><strong>{r.get('age', 'n/a')}</strong></div>
                <div class="summary-row"><span>Breast side / view</span><strong>{r.get('breast_side', 'n/a')} / {r.get('view', 'n/a')}</strong></div>
                <div class="summary-row"><span>Family history of breast cancer</span><strong>{r.get('family_history', 'n/a')}</strong></div>
                <div class="summary-row"><span>Previous breast cancer</span><strong>{r.get('previous_cancer', 'n/a')}</strong></div>
                <div class="summary-row"><span>Previous breast biopsy</span><strong>{r.get('previous_biopsy', 'n/a')}</strong></div>
                <div class="summary-row"><span>Previous mammogram</span><strong>{r.get('previous_mammogram', 'n/a')}</strong></div>
                <div class="summary-row"><span>Previous abnormal mammogram</span><strong>{r.get('previous_abnormal_mammogram', 'n/a')}</strong></div>
                <div class="summary-row"><span>Menopausal status</span><strong>{r.get('menopausal_status', 'n/a')}</strong></div>
                <div class="summary-row"><span>Breast symptoms</span><strong>{r.get('breast_symptoms', 'n/a')}</strong></div>
                {f'<div class="summary-row"><span>Clinical stage estimate</span><strong>{format_stage_name(r.get("estimated_stage"))}</strong></div>' if (r.get('estimated_stage') or '').strip() else ''}
                """,
                unsafe_allow_html=True,
            )

# ============================================================= AI Assistant
elif section == "AI Assistant":
    st.session_state.setdefault("ai_chat_history", [])

    st.markdown(
        """
        <style>
        .block-container { padding-bottom: calc(96px + env(safe-area-inset-bottom, 0px)) !important; }
        div[data-testid="stChatInput"] {
            position: fixed !important; bottom: 0 !important; left: 300px !important; right: 0 !important;
            top: auto !important; max-width: 760px; margin: 0 auto; z-index: 9500;
            background: hsl(var(--bg));
            padding: 14px 20px calc(18px + env(safe-area-inset-bottom, 0px)) !important;
            border-top: 1px solid hsl(var(--stroke));
        }
        @media (max-width: 1024px) {
          div[data-testid="stChatInput"] {
              left: 0 !important;
          }
        }
        </style>
        <div class="notice">
          <strong>Educational only -- not a diagnosis.</strong>
          <span>This assistant can explain mammograms, breast health, and what your report means in
          plain language. It cannot diagnose you or recommend treatment -- always discuss your specific
          results and care decisions with your doctor.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not is_ai_assistant_configured():
        st.caption("The AI service isn't connected on this server yet -- the assistant will say so below.")

    if st.session_state["ai_chat_history"]:
        if st.button("Clear chat", key="ai_chat_clear_btn"):
            st.session_state["ai_chat_history"] = []
            st.rerun()

    if my_records:
        if st.button("Explain my most recent report", key="ai_chat_explain_report_btn"):
            latest = my_records[0]
            conf = latest.get("confidence")
            conf_pct = f"{float(conf) * 100:.1f}%" if conf else "n/a"
            report_summary = (
                f"Date: {latest.get('timestamp', 'n/a')}\n"
                f"Finding: {latest.get('finding', 'n/a')}\n"
                f"AI prediction: {(latest.get('predicted_class') or 'n/a').upper()}\n"
                f"Confidence: {conf_pct}\n"
                f"Estimated stage (clinician-entered, if any): {format_stage_name(latest.get('estimated_stage')) if latest.get('estimated_stage') else 'not recorded'}"
            )
            question = (
                f"Here is my latest OncoSense screening report:\n{report_summary}\n\n"
                "Can you explain in simple terms what this means?"
            )
            st.session_state["ai_chat_history"].append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                reply = ask_breast_health_assistant(st.session_state["ai_chat_history"])
            st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})
            st.rerun()

    for turn in st.session_state["ai_chat_history"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    if prompt := st.chat_input("Ask about mammograms, breast health, or your report..."):
        st.session_state["ai_chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = ask_breast_health_assistant(st.session_state["ai_chat_history"])
            st.markdown(reply)
        st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})

# ============================================================= Notifications
elif section == "Notifications":
    st.caption("In-app notifications only -- this demo has no email/SMS service connected.")
    notifications = []
    for appt in my_appointments:
        try:
            a_date = datetime.datetime.strptime(appt["appt_date"], "%Y-%m-%d").date()
        except (ValueError, KeyError):
            continue
        days_away = (a_date - today).days
        if 0 <= days_away <= 7:
            when = "today" if days_away == 0 else ("tomorrow" if days_away == 1 else f"in {days_away} days")
            notifications.append((
                appt.get("created_at", ""),
                f"Appointment reminder",
                f"Your appointment with {appt.get('specialist_name', 'n/a')} is {when} ({appt.get('appt_date')} at {appt.get('appt_time')}).",
            ))
        try:
            created = datetime.datetime.strptime(appt.get("created_at", ""), "%Y-%m-%d %H:%M:%S")
            if (datetime.datetime.now() - created).days < 2:
                notifications.append((
                    appt.get("created_at", ""), "Appointment confirmed",
                    f"Your appointment with {appt.get('specialist_name', 'n/a')} on {appt.get('appt_date')} has been recorded.",
                ))
        except ValueError:
            pass
    for r in my_records[:5]:
        notifications.append((
            r.get("timestamp", ""), "Report available",
            f"Your {r.get('timestamp', 'n/a')} screening report is ready to view -- finding: {r.get('finding', 'n/a')}.",
        ))

    notifications.sort(key=lambda n: n[0], reverse=True)
    if not notifications:
        st.markdown(
            """
            <div class="notice">
              <strong>No notifications</strong>
              <span>Reminders for upcoming appointments and new reports will show up here.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    for ts, title, body in notifications:
        st.markdown(
            f"""
            <div class="notice">
              <strong>{title} &middot; <span style="font-weight:400; color:hsl(var(--muted));">{ts}</span></strong>
              <span>{body}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ================================================================ Education
elif section == "Education":
    symptoms_preview_html = "".join(
        f"<li>{name} -- {desc}</li>" for name, desc, _ in SYMPTOMS_ITEMS[:4]
    )
    st.markdown(
        f"""
        <div class="panel">
          <h2>Breast Health Education</h2>
          <p class="panel-intro">A few warning signs to know -- the full Education Center covers
          screening guidance, risk factors, staging, treatment, and FAQs.</p>
          <ul style="color:hsl(var(--muted)); font-size:13px; line-height:1.9; margin:0 0 18px 18px; padding:0;">
            {symptoms_preview_html}
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<a class="btn btn-primary" href="/Education" target="_self">Visit the full Education Center &rarr;</a>',
        unsafe_allow_html=True,
    )

# ============================================================ Profile Settings
elif section == "Profile Settings":
    with st.container(key="pt_profile_card", border=True):
        st.markdown('<h2 style="margin-bottom:16px;">Profile</h2>', unsafe_allow_html=True)
        if patient_id:
            st.markdown(
                f'<div class="summary-row" style="border-top:none;"><span>Patient ID</span><strong>{patient_id}</strong></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No Patient ID linked yet -- link it to see your screening reports.")
            _render_link_id_prompt("profile")
        pf_name = st.text_input("Full name", value=patient_name, key="pf_name")
        pf_email = st.text_input("Email", value=patient_email, key="pf_email")
        if st.button("Save profile", key="pt_save_profile_btn"):
            ok, msg = update_patient_profile(patient_user_id, pf_name, pf_email)
            if ok:
                st.session_state["patient_name"] = pf_name.strip()
                st.session_state["patient_email"] = pf_email.strip()
                st.success("Profile updated.")
                time.sleep(0.5)
                st.rerun()
            else:
                st.error(msg)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    with st.container(key="pt_password_card", border=True):
        st.markdown('<h2 style="margin-bottom:16px;">Change password</h2>', unsafe_allow_html=True)
        cur_pw = st.text_input("Current password", type="password", key="pf_current_pw")
        new_pw = st.text_input("New password (min. 8 characters)", type="password", key="pf_new_pw")
        confirm_pw = st.text_input("Confirm new password", type="password", key="pf_confirm_pw")
        if st.button("Update password", key="pt_change_pw_btn"):
            if new_pw != confirm_pw:
                st.error("New passwords do not match.")
            else:
                ok, msg = change_patient_password(patient_user_id, cur_pw, new_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    if st.button("Sign out", key="pt_profile_signout_btn", use_container_width=True):
        for k in ("patient_authenticated", "patient_user_id", "patient_id", "patient_name", "patient_email"):
            st.session_state.pop(k, None)
        clear_patient_login_cookie()
        time.sleep(0.6)
        st.switch_page("pages/Patient_Login.py")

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
