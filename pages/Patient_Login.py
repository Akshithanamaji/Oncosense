"""OncoSense -- patient sign in, registration, and password reset.

Public page (reachable at /Patient_Login) separate from the clinician sign-in
on pages/Screening.py: its own account table (outputs/patients.csv), its own
password hashing, and its own browser cookie, so a doctor session never
grants patient-portal access and vice versa. On success, redirects to
pages/Patient_Dashboard.py.

There's no email service wired up in this app, so "forgot password" can't
actually send an email -- the reset link is shown directly on screen instead,
clearly labeled as a local stand-in for that delivery step.
"""
import sys
import time
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_logo_favicon = _ROOT / "assets" / "logo.png"
st.set_page_config(
    page_title="OncoSense -- Patient Login",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
    initial_sidebar_state="collapsed",
)

sys.path.insert(0, str(_ROOT))

from oncosense_common import (  # noqa: E402
    CSS,
    authenticate_patient,
    generate_password_reset_token,
    get_browser_cookies,
    install_page_router,
    logo_img_tag,
    desktop_header_html,
    register_patient,
    render_floating_ai_widget,
    render_mobile_navbar,
    reset_password_with_token,
    restore_patient_login_from_cookies,
    set_patient_login_cookie,
)

install_page_router("/Patient_Login")

# ---------------------------------------------------------------------------
# Patient Portal sign-in -- page-scoped icons, styles and markup.
# Everything is scoped under .st-key-pt_auth / .st-key-pt_auth_card so this
# redesign cannot leak into other pages or sections (including the Doctor
# Portal's own sign-in card, which uses the shared .st-key-login_card rules).
# ---------------------------------------------------------------------------
_STROKE = 'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
PT_ICONS = {
    "user": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="8" r="3.6"/><path d="M4.8 20a7.2 7.2 0 0 1 14.4 0"/></svg>',
    "lock": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="5" y="10.5" width="14" height="10" rx="2.6"/><path d="M8.2 10.5V8a3.8 3.8 0 0 1 7.6 0v2.5"/><circle cx="12" cy="15.5" r="1.1" fill="currentColor" stroke="none"/></svg>',
    "file": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M6.8 3.5h6.4l4.3 4.3V19a1.5 1.5 0 0 1-1.5 1.5H6.8A1.5 1.5 0 0 1 5.3 19V5a1.5 1.5 0 0 1 1.5-1.5Z"/><path d="M13 3.7v4.4h4.3"/><path d="M8.8 12h6.4M8.8 15.6h4.6"/></svg>',
    "calendar": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="3.5" y="5" width="17" height="15.5" rx="2.6"/><path d="M8 3v4M16 3v4M3.5 10h17"/><path d="m9.3 15 1.9 1.9 3.6-3.8"/></svg>',
    "idcard": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="3" y="5.5" width="18" height="13" rx="2.6"/><circle cx="8.6" cy="11" r="1.8"/><path d="M5.9 15.9c.5-1.3 1.5-2 2.7-2s2.2.7 2.7 2"/><path d="M14.2 10.3h4M14.2 13.8h3"/></svg>',
    "shield": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 4.6 5.9v5.5c0 4.4 3 7.9 7.4 9.2 4.4-1.3 7.4-4.8 7.4-9.2V5.9L12 3Z"/><path d="m8.9 12 2.2 2.2 4-4.2"/></svg>',
    "alert": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 2.8 19.2a.8.8 0 0 0 .7 1.2h17a.8.8 0 0 0 .7-1.2L12 3Z"/><path d="M12 9.5v4.2"/><circle cx="12" cy="16.9" r=".9" fill="currentColor" stroke="none"/></svg>',
    "check": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="8.6"/><path d="m8.2 12.2 2.6 2.6 5-5.2"/></svg>',
    "info": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="9"/><path d="M12 11v5.2"/><circle cx="12" cy="7.9" r=".9" fill="currentColor" stroke="none"/></svg>',
}


def _pt_header_html(tile: str, eyebrow: str, title_html: str, sub: str) -> str:
    return (
        '<div class="pt-card-head">'
        '<div class="pt-card-top">'
        f'<span class="pt-card-tile" aria-hidden="true">{PT_ICONS[tile]}</span>'
        f'<span class="pt-card-eyebrow">{eyebrow}</span>'
        '</div>'
        f'<h2 class="pt-card-title">{title_html}</h2>'
        f'<p class="pt-card-sub">{sub}</p>'
        '</div>'
    )


def _pt_alert(kind: str, text: str) -> str:
    ico = {"error": "alert", "success": "check", "info": "info"}[kind]
    role = "alert" if kind == "error" else "status"
    return (
        f'<div class="pt-alert pt-alert--{kind}" role="{role}">'
        f'<span class="pt-alert-ico" aria-hidden="true">{PT_ICONS[ico]}</span>'
        f'<span>{text}</span></div>'
    )


def _pt_note(text: str) -> str:
    return (
        f'<div class="pt-note"><span class="pt-note-ico" aria-hidden="true">{PT_ICONS["info"]}</span>'
        f'<span>{text}</span></div>'
    )


PT_CSS = """
<style>
/* ======================================================================
   Patient Portal sign-in -- page-scoped redesign.
   Every rule is scoped to the page shell (.st-key-pt_auth) or the auth
   card (.st-key-pt_auth_card), so other pages and the Doctor Portal login
   are untouched.
   ====================================================================== */
section[data-testid="stSidebar"] { display: none !important; }
div[data-testid="stSidebarCollapsedControl"] { display: none !important; }

/* Content sits 10px below the fixed header at every breakpoint. */
.stApp .block-container:has(.st-key-pt_auth) { padding-top: 98px !important; }
.stApp [data-testid="stMainBlockContainer"] > div:has(.st-key-pt_auth) { gap: 0 !important; }
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(div.st-key-pt_auth) > *,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(div.st-key-pt_auth) > div.stElementContainer.element-container,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(div.st-key-pt_auth) > div[data-testid="stLayoutWrapper"] {
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
@media (max-width: 1024px) {
  .stApp .block-container:has(.st-key-pt_auth) { padding-top: 70px !important; }
}

.stApp .st-key-pt_auth {
  max-width: 1120px; width: 100%; margin: 0 auto; padding-bottom: 26px;
  gap: 0 !important;
  --pt-ico-muted: %23ada0a5;
  --pt-ico-mail: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ada0a5' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='5' width='18' height='14' rx='3'/%3E%3Cpath d='m4 7.5 8 5.5 8-5.5'/%3E%3C/svg%3E");
  --pt-ico-lock: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ada0a5' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='5' y='10.5' width='14' height='10' rx='2.6'/%3E%3Cpath d='M8.2 10.5V8a3.8 3.8 0 0 1 7.6 0v2.5'/%3E%3Ccircle cx='12' cy='15.5' r='1.1' fill='%23ada0a5' stroke='none'/%3E%3C/svg%3E");
  --pt-ico-user: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ada0a5' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='8' r='3.5'/%3E%3Cpath d='M4.8 20a7.2 7.2 0 0 1 14.4 0'/%3E%3C/svg%3E");
}
@media (min-width: 1025px) {
  .stApp .st-key-pt_auth { min-height: calc(100vh - 172px); justify-content: center; }
}
.stApp .st-key-pt_auth [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp .st-key-pt_auth div[data-testid="stHorizontalBlock"] {
  gap: 44px !important; align-items: center !important;
}
.stApp .st-key-pt_auth div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] { gap: 0 !important; }

/* ------------------------------------------------------------- Hero side */
.stApp .st-key-pt_auth .pt-hero { min-width: 0; padding: 4px 0; }
.stApp .st-key-pt_auth .pt-hero-top {
  display: flex; align-items: center; justify-content: space-between; gap: 14px; margin-bottom: 26px;
}
.stApp .st-key-pt_auth .pt-hero-logo img { display: block; height: 80px !important; width: auto !important; max-width: 160px; object-fit: contain; }
.stApp .st-key-pt_auth .pt-badge {
  display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(246,166,193,.24); background: rgba(246,166,193,.07);
  font-size: 10.5px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; color: #f3a9c8;
  white-space: nowrap;
}
.stApp .st-key-pt_auth .pt-dot {
  width: 6px; height: 6px; border-radius: 50%; background: #58d68d;
  box-shadow: 0 0 0 3px rgba(88,214,141,.16); flex-shrink: 0;
}
.stApp .st-key-pt_auth .pt-h1 {
  margin: 0; font-family: var(--font-display); font-weight: 400;
  font-size: clamp(2.35rem, 3.6vw, 3.15rem); line-height: 1.04; letter-spacing: -.01em;
  color: hsl(var(--text)) !important;
}
.stApp .st-key-pt_auth .pt-h1 em,
.stApp .st-key-pt_auth .pt-card-title em {
  font-style: italic;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: #e875a5 !important;
}
.stApp .st-key-pt_auth p.pt-lead {
  margin: 16px 0 0; max-width: 450px; font-size: 14px; line-height: 1.7;
  color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .pt-features {
  list-style: none; margin: 26px 0 0; padding: 0; max-width: 450px;
  display: flex; flex-direction: column; gap: 9px;
}
.stApp .st-key-pt_auth .pt-feature {
  display: flex; align-items: center; gap: 13px; min-width: 0; padding: 11px 14px; border-radius: 15px;
  border: 1px solid hsl(var(--stroke) / .85);
  background: linear-gradient(120deg, rgba(255,255,255,.04), rgba(255,255,255,.012));
  transition: border-color .2s ease, transform .2s ease;
}
.stApp .st-key-pt_auth .pt-feature:hover { border-color: rgba(246,166,193,.32); transform: translateX(2px); }
.stApp .st-key-pt_auth .pt-feature-ico {
  display: inline-grid; place-items: center; flex-shrink: 0; width: 36px; height: 36px; border-radius: 11px;
  background: linear-gradient(135deg, rgba(246,166,193,.18), rgba(201,87,139,.12));
  border: 1px solid rgba(246,166,193,.22); color: #f6a6c1;
}
.stApp .st-key-pt_auth .pt-feature-ico svg { display: block; width: 18px; height: 18px; }
.stApp .st-key-pt_auth .pt-feature-copy { min-width: 0; }
.stApp .st-key-pt_auth .pt-feature-copy strong { display: block; font-size: 13px; font-weight: 600; line-height: 1.3; color: hsl(var(--text)); }
.stApp .st-key-pt_auth .pt-feature-copy span { display: block; margin-top: 2px; font-size: 11.75px; line-height: 1.45; color: hsl(var(--muted)); }
.stApp .st-key-pt_auth p.pt-trust {
  display: flex; align-items: flex-start; gap: 8px; margin: 18px 0 0; max-width: 440px;
  font-size: 11px; line-height: 1.5; color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .pt-trust svg { display: block; width: 14px; height: 14px; margin-top: 1px; color: #f3a9c8; flex-shrink: 0; }

/* ----------------------------------------------------------- Auth card */
.stApp .st-key-pt_auth .st-key-pt_auth_card {
  position: relative; width: 100%; max-width: 470px; margin: 0 auto;
  padding: 26px 26px 22px !important; border-radius: 24px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  background:
    radial-gradient(120% 80% at 100% 0%, rgba(232,117,165,.10), transparent 55%),
    linear-gradient(180deg, hsl(var(--surface) / .97), hsl(var(--surface) / .82)) !important;
  box-shadow: 0 30px 70px rgba(0,0,0,.48), inset 0 1px 0 rgba(255,255,255,.035) !important;
  gap: 14px !important;
  align-items: stretch !important;
  overflow: hidden;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card::before {
  content: ''; position: absolute; top: 0; left: 26px; right: 26px; height: 1px; pointer-events: none;
  background: linear-gradient(90deg, rgba(246,166,193,0), rgba(246,166,193,.75), rgba(201,87,139,0));
}
.stApp .st-key-pt_auth .pt-card-head { display: flex; flex-direction: column; min-width: 0; }
.stApp .st-key-pt_auth .pt-card-top { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 13px; }
.stApp .st-key-pt_auth .pt-card-tile {
  display: inline-grid; place-items: center; width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(135deg, #F6A6C1, #E875A5 55%, #C9578B); color: #1a0a12;
  box-shadow: 0 8px 20px rgba(201,87,139,.30); flex-shrink: 0;
}
.stApp .st-key-pt_auth .pt-card-tile svg { display: block; width: 20px; height: 20px; }
.stApp .st-key-pt_auth .pt-card-eyebrow {
  font-size: 10px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase;
  color: hsl(var(--muted)); white-space: nowrap;
}
.stApp .st-key-pt_auth .pt-card-title {
  margin: 0; font-family: var(--font-display); font-weight: 400;
  font-size: clamp(1.8rem, 2.6vw, 2.1rem); line-height: 1.06; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .st-key-pt_auth p.pt-card-sub {
  margin: 8px 0 0; font-size: 12.5px; line-height: 1.6; color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .pt-card-foot {
  display: block; margin-top: 2px; padding-top: 13px; border-top: 1px solid hsl(var(--stroke) / .8);
  font-size: 10.75px; line-height: 1.55; text-align: center; color: hsl(var(--muted)) !important;
  white-space: normal !important; overflow-wrap: anywhere;
}
.stApp .st-key-pt_auth .pt-card-foot > span { display: inline; white-space: normal !important; }
.stApp .st-key-pt_auth .pt-card-foot svg {
  display: inline-block; width: 13px; height: 13px; margin-right: 5px; vertical-align: -2px; color: #f3a9c8;
}
.stApp .st-key-pt_auth .pt-card-foot strong { color: hsl(var(--text)); font-weight: 600; }
.stApp .st-key-pt_auth .pt-reset-foot { text-align: center; margin-top: 2px; padding-top: 12px; border-top: 1px solid hsl(var(--stroke) / .8); }
.stApp .st-key-pt_auth a.pt-back-link {
  color: hsl(var(--muted)) !important; font-size: 12px; font-weight: 500; text-decoration: none !important;
  transition: color .18s ease;
}
.stApp .st-key-pt_auth a.pt-back-link:hover { color: #f3a9c8 !important; }

/* --------------------------------------------------------------- Alerts */
.stApp .st-key-pt_auth .pt-alert {
  display: flex; align-items: flex-start; gap: 9px; padding: 11px 13px; border-radius: 12px;
  border: 1px solid; font-size: 12.25px; line-height: 1.55;
}
.stApp .st-key-pt_auth .pt-alert-ico { flex-shrink: 0; width: 15px; height: 15px; margin-top: 2px; }
.stApp .st-key-pt_auth .pt-alert-ico svg { display: block; width: 100%; height: 100%; }
.stApp .st-key-pt_auth .pt-alert--error {
  background: rgba(232,117,165,.10); border-color: rgba(232,117,165,.32); color: #f3b3ce !important;
}
.stApp .st-key-pt_auth .pt-alert--success {
  background: rgba(88,214,141,.09); border-color: rgba(88,214,141,.30); color: #8fe5b5 !important;
}
.stApp .st-key-pt_auth .pt-alert--info {
  background: rgba(246,166,193,.06); border-color: hsl(var(--stroke)); color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .pt-note {
  display: flex; align-items: flex-start; gap: 10px; padding: 11px 12px; border-radius: 12px;
  background: rgba(255,255,255,.028); border: 1px solid hsl(var(--stroke));
  font-size: 11.75px; line-height: 1.55; color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .pt-note-ico { flex-shrink: 0; width: 15px; height: 15px; margin-top: 1px; color: #f3a9c8; }
.stApp .st-key-pt_auth .pt-note-ico svg { display: block; width: 100%; height: 100%; }

/* ----------------------------------------------------------- Segmented tabs */
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTabs"] { width: 100%; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [role="tablist"] {
  display: flex !important; align-items: center !important; gap: 4px !important;
  width: 100% !important; padding: 4px !important; margin: 0 0 15px !important;
  background: rgba(255,255,255,.03) !important; border: 1px solid hsl(var(--stroke)) !important;
  border-radius: 13px !important; box-sizing: border-box !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [role="tablist"]::-webkit-scrollbar { display: none; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"] {
  flex: 1 1 0 !important; min-width: 0 !important; justify-content: center !important; align-items: center !important;
  padding: 9px 6px !important; border-radius: 10px !important; cursor: pointer;
  background: transparent !important; border: none !important;
  transition: background .18s ease, box-shadow .18s ease;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"] p {
  margin: 0 !important; font-size: 12.5px !important; font-weight: 600 !important; line-height: 1.2 !important;
  color: hsl(var(--muted)) !important; white-space: nowrap !important;
  transition: color .18s ease;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"]:hover p { color: hsl(var(--text)) !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"][aria-selected="true"] {
  background: linear-gradient(135deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%) !important;
  box-shadow: 0 6px 16px rgba(201,87,139,.30), inset 0 1px 0 rgba(255,255,255,.28) !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"][aria-selected="true"] p {
  color: #1a0a12 !important; font-weight: 700 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [role="tab"] .react-aria-SelectionIndicator { display: none !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [role="tabpanel"],
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTabPanel"] { padding: 0 !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [role="tabpanel"] > div[data-testid="stVerticalBlock"],
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTabPanel"] > div[data-testid="stVerticalBlock"] {
  gap: 12px !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTabPanel"] > div[data-testid="stVerticalBlock"] > * { margin-top: 0 !important; margin-bottom: 0 !important; }

/* ---------------------------------------------------------------- Forms */
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stForm"] {
  border: none !important; padding: 0 !important; background: transparent !important; box-shadow: none !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stForm"] > div[data-testid="stVerticalBlock"] { gap: 12px !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stForm"] div[data-testid="stTextInput"] label[data-testid="stWidgetLabel"] {
  padding: 0 !important; margin-bottom: 1px !important; min-height: 0 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] label[data-testid="stWidgetLabel"] p {
  margin: 0 !important; font-size: 12px !important; font-weight: 600 !important; line-height: 1.4 !important;
  letter-spacing: .01em; color: hsl(var(--text)) !important;
}

/* Inputs */
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTextInputRootElement"] {
  position: relative !important; width: 100% !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] input {
  width: 100% !important; min-height: 47px !important;
  padding: 0.7rem 0.9rem !important; border-radius: 12px !important;
  border: 1px solid hsl(var(--stroke)) !important;
  background-color: rgba(255,255,255,.03) !important;
  color: hsl(var(--text)) !important; font-size: 13.5px !important; line-height: 1.4 !important;
  box-shadow: inset 0 1px 2px rgba(0,0,0,.22) !important;
  transition: border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] input::placeholder {
  color: rgba(173,160,165,.6) !important; opacity: 1 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] input:hover {
  border-color: rgba(246,166,193,.34) !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] input:focus {
  outline: none !important; border-color: #e875a5 !important;
  background-color: rgba(255,255,255,.045) !important;
  box-shadow: 0 0 0 3px rgba(232,117,165,.18), inset 0 1px 2px rgba(0,0,0,.18) !important;
}
/* Field icons (by widget key) */
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pl_email div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pr_email div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-fp_email div[data-testid="stTextInput"] input {
  padding-left: 41px !important;
  background-image: var(--pt-ico-mail) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pr_name div[data-testid="stTextInput"] input {
  padding-left: 41px !important;
  background-image: var(--pt-ico-user) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pl_password div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pr_password div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-pr_confirm div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-reset_new_pw div[data-testid="stTextInput"] input,
.stApp .st-key-pt_auth .st-key-pt_auth_card div.st-key-reset_confirm_pw div[data-testid="stTextInput"] input {
  padding-left: 41px !important; padding-right: 46px !important;
  background-image: var(--pt-ico-lock) !important; background-repeat: no-repeat !important;
  background-position: 13px center !important; background-size: 17px 17px !important;
}
/* Password visibility toggle sits inside the field's right padding */
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTextInputRootElement"] > div:has(> button) {
  position: absolute !important; top: 50% !important; right: 6px !important; transform: translateY(-50%) !important;
  display: flex !important; align-items: center !important; justify-content: center !important; z-index: 2 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTextInputRootElement"] > div:has(> button) button {
  width: 34px !important; height: 34px !important; min-height: 34px !important; padding: 0 !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important;
  background: transparent !important; border: none !important; border-radius: 9px !important;
  color: hsl(var(--muted)) !important; box-shadow: none !important;
  transition: background .18s ease, color .18s ease !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTextInputRootElement"] > div:has(> button) button:hover {
  background: rgba(232,117,165,.14) !important; color: #f6a6c1 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTextInputRootElement"] > div:has(> button) button span[data-testid="stIconMaterial"] {
  font-size: 19px !important; color: inherit !important;
}

/* Checkbox */
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label {
  display: flex !important; align-items: center !important; gap: 9px !important; cursor: pointer !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label > div:first-of-type {
  width: 18px !important; height: 18px !important; min-width: 18px !important; border-radius: 6px !important;
  border: 1.5px solid hsl(var(--stroke)) !important; background: rgba(255,255,255,.03) !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important;
  transition: background .15s ease, border-color .15s ease !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {
  background: linear-gradient(135deg, #F6A6C1, #C9578B) !important; border-color: transparent !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label > div:first-of-type svg { width: 10px !important; height: 8px !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label > div:first-of-type svg polyline {
  stroke: #1a0a12 !important; stroke-width: 2 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p {
  margin: 0 !important; font-size: 12px !important; font-weight: 500 !important; line-height: 1.4 !important;
  color: hsl(var(--muted)) !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stCheckbox"] label:hover > div:first-of-type { border-color: rgba(246,166,193,.45) !important; }

/* Primary action buttons */
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stElementContainer"]:has(div[data-testid="stFormSubmitButton"]) { width: 100% !important; }
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] { width: 100% !important; margin-top: 4px; }
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button {
  width: 100% !important; min-height: 47px !important; padding: 0.72rem 1.2rem !important;
  display: flex !important; align-items: center !important; justify-content: center !important; gap: 7px !important;
  border: none !important; border-radius: 999px !important;
  background: linear-gradient(95deg, #F6A6C1 0%, #E875A5 52%, #C9578B 100%) !important;
  color: #1a0a12 !important; font-size: 13.5px !important; font-weight: 700 !important;
  box-shadow: 0 10px 24px rgba(201,87,139,.26) !important;
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button:hover {
  filter: brightness(1.06); transform: translateY(-1px);
  box-shadow: 0 14px 30px rgba(201,87,139,.34) !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button:active { transform: translateY(0); }
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button:focus-visible {
  outline: 2px solid #f6a6c1 !important; outline-offset: 3px !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button p {
  margin: 0 !important; color: #1a0a12 !important; font-size: 13.5px !important; font-weight: 700 !important;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button::after {
  content: '\\2192'; font-size: 14px; line-height: 1; font-weight: 600; color: #1a0a12;
  transition: transform .18s ease;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button:hover::after { transform: translateX(2px); }

.stApp .st-key-pt_auth .st-key-pt_auth_card a.pt-btn-link {
  display: flex !important; align-items: center !important; justify-content: center !important; gap: 7px !important;
  width: 100%; min-height: 47px; margin-top: 12px; padding: 0.72rem 1.2rem; box-sizing: border-box;
  border-radius: 999px !important; text-decoration: none !important;
  background: linear-gradient(95deg, #F6A6C1 0%, #E875A5 52%, #C9578B 100%) !important;
  color: #1a0a12 !important; font-size: 13.5px; font-weight: 700;
  box-shadow: 0 10px 24px rgba(201,87,139,.26);
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
.stApp .st-key-pt_auth .st-key-pt_auth_card a.pt-btn-link:hover {
  filter: brightness(1.06); transform: translateY(-1px); color: #1a0a12 !important;
  box-shadow: 0 14px 30px rgba(201,87,139,.34);
}
.stApp .st-key-pt_auth .st-key-pt_auth_card a.pt-btn-link span { font-size: 14px; line-height: 1; }

/* ------------------------------------------------------------ Responsive */
@media (max-width: 1024px) {
  .stApp .st-key-pt_auth div[data-testid="stHorizontalBlock"] { gap: 26px !important; }
  .stApp .st-key-pt_auth .pt-hero-top { margin-bottom: 20px; }
  .stApp .st-key-pt_auth .pt-features { margin-top: 20px; }
}
@media (max-width: 900px) {
  .stApp .st-key-pt_auth div[data-testid="stHorizontalBlock"] { gap: 18px !important; align-items: stretch !important; }
  .stApp .st-key-pt_auth .pt-hero { width: 100%; max-width: 590px; margin: 0 auto; padding: 0 2px; }
  .stApp .st-key-pt_auth .pt-hero-logo img { height: 64px !important; }
  .stApp .st-key-pt_auth .pt-h1 { font-size: clamp(2.05rem, 5.4vw, 2.55rem); }
  .stApp .st-key-pt_auth p.pt-lead { margin-top: 12px; font-size: 13.5px; max-width: 520px; }
  .stApp .st-key-pt_auth .pt-features {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; max-width: none; margin-top: 18px;
  }
  .stApp .st-key-pt_auth .pt-feature { flex-direction: column; align-items: flex-start; gap: 9px; padding: 12px; }
  .stApp .st-key-pt_auth p.pt-trust { margin-top: 14px; max-width: none; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card { max-width: 470px; margin: 0 auto; }
}
@media (max-width: 640px) {
  /* Extra bottom room so the floating AI button never covers the card footer. */
  .stApp .st-key-pt_auth { padding-bottom: 78px; }
  .stApp .st-key-pt_auth div[data-testid="stHorizontalBlock"] { gap: 14px !important; }
  .stApp .st-key-pt_auth .pt-hero { max-width: none; padding: 0; }
  .stApp .st-key-pt_auth .pt-hero-top { margin-bottom: 12px; }
  .stApp .st-key-pt_auth .pt-hero-logo { display: none; }
  .stApp .st-key-pt_auth .pt-h1 { font-size: clamp(1.95rem, 9.2vw, 2.35rem); line-height: 1.05; }
  .stApp .st-key-pt_auth p.pt-lead { margin-top: 10px; font-size: 13px; line-height: 1.6; }
  .stApp .st-key-pt_auth .pt-features,
  .stApp .st-key-pt_auth p.pt-trust { display: none; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card {
    max-width: 100% !important; padding: 20px 16px 17px !important; border-radius: 20px !important; gap: 13px !important;
  }
  .stApp .st-key-pt_auth .st-key-pt_auth_card::before { left: 20px; right: 20px; }
  .stApp .st-key-pt_auth .pt-card-top { margin-bottom: 11px; }
  .stApp .st-key-pt_auth .pt-card-tile { width: 36px; height: 36px; border-radius: 11px; }
  .stApp .st-key-pt_auth .pt-card-tile svg { width: 18px; height: 18px; }
  .stApp .st-key-pt_auth .pt-card-title { font-size: 1.72rem; }
  .stApp .st-key-pt_auth p.pt-card-sub { margin-top: 6px; font-size: 12.25px; line-height: 1.55; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card [role="tablist"] {
    gap: 3px !important; padding: 3px !important; margin-bottom: 12px !important; border-radius: 12px !important;
  }
  .stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"] { padding: 8px 4px !important; border-radius: 9px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"] p { font-size: 11.5px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stForm"] > div[data-testid="stVerticalBlock"] { gap: 11px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stTextInput"] input {
    font-size: 16px !important; min-height: 48px !important; border-radius: 12px !important;
  }
  .stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button { min-height: 48px !important; font-size: 14px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card div[data-testid="stFormSubmitButton"] button p { font-size: 14px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card a.pt-btn-link { min-height: 48px; font-size: 14px; }
  .stApp .st-key-pt_auth .pt-alert { font-size: 12px; padding: 10px 12px; }
  .stApp .st-key-pt_auth .pt-note { font-size: 11.5px; padding: 10px 11px; }
  .stApp .st-key-pt_auth .pt-card-foot { font-size: 10.5px; padding-top: 12px; }
}
@media (max-width: 380px) {
  .stApp .st-key-pt_auth .st-key-pt_auth_card { padding: 18px 13px 15px !important; }
  .stApp .st-key-pt_auth .st-key-pt_auth_card [data-testid="stTab"] p { font-size: 11px !important; }
  .stApp .st-key-pt_auth .pt-h1 { font-size: 1.9rem; }
}
</style>
"""

st.markdown(CSS + PT_CSS, unsafe_allow_html=True)
render_mobile_navbar("/Patient_Login")
st.markdown(
    f"""
    <div style="position:fixed; inset:0; z-index:-1; overflow:hidden; pointer-events:none;">
      <div class="hero-glow"></div>
      <div class="hero-grain"></div>
    </div>
    {desktop_header_html(
        '<a class="btn btn-outline" href="/" target="_self" style="padding:9px 18px; font-size:12.5px;">Home</a>'
        '<a class="btn btn-outline" href="/Screening" target="_self" style="padding:9px 18px; font-size:12.5px;">Doctor Login</a>'
    )}
    """,
    unsafe_allow_html=True,
)
render_floating_ai_widget()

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

if st.session_state["patient_authenticated"]:
    st.switch_page("pages/Patient_Dashboard.py")

reset_token = st.query_params.get("reset_token", "")

# ------------------------------------------------------------ Page markup
hero_features = [
    ("file", "Screening reports", "View and download your mammogram reports."),
    ("calendar", "Appointments", "Book, reschedule, and track your clinic visits."),
    ("idcard", "Account &amp; profile", "Link your clinic Patient ID and keep your details up to date."),
]
features_html = "".join(
    f'<li class="pt-feature"><span class="pt-feature-ico" aria-hidden="true">{PT_ICONS[icon]}</span>'
    f'<span class="pt-feature-copy"><strong>{title}</strong><span>{desc}</span></span></li>'
    for icon, title, desc in hero_features
)
hero_html = f"""
<section class="pt-hero">
  <div class="pt-hero-top">
    <div class="pt-hero-logo">{logo_img_tag(80)}</div>
    <span class="pt-badge"><span class="pt-dot"></span>Patient access</span>
  </div>
  <h1 class="pt-h1">Welcome back to<br>your <em>patient portal.</em></h1>
  <p class="pt-lead">A private, patient-first space for your breast-health records, upcoming visits,
  and the next steps in your care.</p>
  <ul class="pt-features">{features_html}</ul>
  <p class="pt-trust"><span aria-hidden="true">{PT_ICONS["shield"]}</span><span>Your patient account is private
  and separate from the Doctor Portal.</span></p>
</section>
"""

card_foot_html = (
    f'<div class="pt-card-foot"><span aria-hidden="true">{PT_ICONS["lock"]}</span>'
    '<span>New to OncoSense? Choose <strong>Register</strong> above to create an account.</span></div>'
)
reset_foot_html = (
    '<div class="pt-reset-foot"><a class="pt-back-link" href="/Patient_Login" target="_self">&larr; Back to sign in</a></div>'
)

with st.container(key="pt_auth"):
    col_hero, col_auth = st.columns([1.05, 0.95], gap="large")

    with col_hero:
        st.markdown(hero_html, unsafe_allow_html=True)

    with col_auth:
        with st.container(key="pt_auth_card"):
            if reset_token:
                # --------------------------------------------- Reset password
                st.markdown(
                    _pt_header_html(
                        "lock", "Account recovery", "Set a <em>new password</em>",
                        "Choose a new password for your patient portal account, then sign in as usual.",
                    ),
                    unsafe_allow_html=True,
                )
                reset_error = st.session_state.pop("reset_pw_error", None)
                if reset_error:
                    st.markdown(_pt_alert("error", reset_error), unsafe_allow_html=True)
                with st.form("reset_password_form"):
                    new_pw = st.text_input("New password", type="password", key="reset_new_pw")
                    confirm_pw = st.text_input("Confirm new password", type="password", key="reset_confirm_pw")
                    reset_submitted = st.form_submit_button("Update password")
                if reset_submitted:
                    if new_pw != confirm_pw:
                        st.session_state["reset_pw_error"] = "Passwords do not match."
                    else:
                        ok, msg = reset_password_with_token(reset_token, new_pw)
                        if ok:
                            st.markdown(_pt_alert("success", msg), unsafe_allow_html=True)
                            st.markdown(
                                '<a class="pt-btn-link" href="/Patient_Login" target="_self">'
                                'Go to sign in <span aria-hidden="true">&rarr;</span></a>',
                                unsafe_allow_html=True,
                            )
                            st.stop()
                        else:
                            st.session_state["reset_pw_error"] = msg
                    st.rerun()
                st.markdown(reset_foot_html, unsafe_allow_html=True)
            else:
                st.markdown(
                    _pt_header_html(
                        "user", "Patient portal", "Access your <em>portal.</em>",
                        "Sign in to view your screening reports, manage appointments, and more.",
                    ),
                    unsafe_allow_html=True,
                )
                tab_signin, tab_register, tab_forgot = st.tabs(["Sign In", "Register", "Forgot Password"])

                # ----------------------------------------------- Tab: Sign in
                with tab_signin:
                    error = st.session_state.pop("patient_login_error", None)
                    if error:
                        st.markdown(_pt_alert("error", error), unsafe_allow_html=True)
                    with st.form("patient_login_form"):
                        pl_email = st.text_input("Email", key="pl_email", placeholder="jane.doe@example.com")
                        pl_password = st.text_input("Password", type="password", key="pl_password")
                        pl_remember = st.checkbox("Keep me signed in on this device", value=True, key="pl_remember")
                        pl_submitted = st.form_submit_button("Sign in")
                    if pl_submitted:
                        if not pl_email.strip() or not pl_password:
                            st.session_state["patient_login_error"] = "Enter your email and password."
                        else:
                            result = authenticate_patient(pl_email, pl_password)
                            if not result:
                                st.session_state["patient_login_error"] = "Incorrect email or password."
                            else:
                                st.session_state["patient_authenticated"] = True
                                st.session_state["patient_user_id"] = result["patient_user_id"]
                                st.session_state["patient_id"] = result["patient_id"]
                                st.session_state["patient_name"] = result["patient_name"]
                                st.session_state["patient_email"] = result["email"]
                                set_patient_login_cookie(remember=pl_remember, **result)
                                time.sleep(0.35)
                        st.rerun()

                # ----------------------------------------------- Tab: Register
                with tab_register:
                    reg_error = st.session_state.pop("patient_register_error", None)
                    if reg_error:
                        st.markdown(_pt_alert("error", reg_error), unsafe_allow_html=True)
                    with st.form("patient_register_form"):
                        reg_name = st.text_input("Full name", key="pr_name", placeholder="Jane Doe")
                        reg_email = st.text_input("Email", key="pr_email", placeholder="jane.doe@example.com")
                        reg_password = st.text_input("Password (min. 8 characters)", type="password", key="pr_password")
                        reg_confirm = st.text_input("Confirm password", type="password", key="pr_confirm")
                        reg_submitted = st.form_submit_button("Create account")
                    if reg_submitted:
                        if reg_password != reg_confirm:
                            st.session_state["patient_register_error"] = "Passwords do not match."
                        else:
                            ok, msg = register_patient(reg_name, reg_email, reg_password)
                            if not ok:
                                st.session_state["patient_register_error"] = msg
                            else:
                                result = authenticate_patient(reg_email, reg_password)
                                if result:
                                    st.session_state["patient_authenticated"] = True
                                    st.session_state["patient_user_id"] = result["patient_user_id"]
                                    st.session_state["patient_id"] = result["patient_id"]
                                    st.session_state["patient_name"] = result["patient_name"]
                                    st.session_state["patient_email"] = result["email"]
                                    set_patient_login_cookie(remember=True, **result)
                                    time.sleep(0.35)
                        st.rerun()

                # ------------------------------------------ Tab: Forgot password
                with tab_forgot:
                    st.markdown(
                        _pt_note(
                            "This demo has no email service connected, so your reset link is shown directly "
                            "below instead of being emailed -- in a production deployment it would be sent to "
                            "your inbox instead."
                        ),
                        unsafe_allow_html=True,
                    )
                    with st.form("patient_forgot_form"):
                        fp_email = st.text_input("Email", key="fp_email", placeholder="jane.doe@example.com")
                        fp_submitted = st.form_submit_button("Get reset link")
                    if fp_submitted:
                        token = generate_password_reset_token(fp_email)
                        if token:
                            st.markdown(
                                _pt_alert("success", "Reset link generated (valid for 30 minutes):"),
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                f'<a class="pt-btn-link" href="/Patient_Login?reset_token={token}" target="_self">'
                                'Open reset link <span aria-hidden="true">&rarr;</span></a>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                _pt_alert("info", "If an account exists with that email, a reset link has been generated."),
                                unsafe_allow_html=True,
                            )

                st.markdown(card_foot_html, unsafe_allow_html=True)
