"""OncoSense -- doctor view of patient-booked appointments.

A clinician-facing read view, reachable at /Appointments: shows the details
of appointments patients have booked with specialists (via the Patient
Portal), with a "days away" reminder and a calendar/report download.

Booking a new appointment is a patient self-service action -- see
pages/Patient_Dashboard.py -- so it doesn't live here; this page is read-only
for the booking details themselves (no creating, rescheduling, or
cancelling). The one management action it does offer is marking a booked
appointment "Completed" once the visit has happened.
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
    page_title="OncoSense -- Appointments",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
)

sys.path.insert(0, str(_ROOT))

from oncosense_common import (  # noqa: E402
    CSS,
    REPORTS_DIR,
    build_ics_event,
    clear_login_cookie,
    desktop_header_html,
    get_browser_cookies,
    install_page_router,
    logo_img_tag,
    read_appointments,
    render_floating_ai_widget,
    restore_login_from_cookies,
    update_appointment,
)

install_page_router("/Appointments")

# ---------------------------------------------------------------------------
# Patient Appointments -- page-scoped styles, icons and markup helpers.
# Everything is scoped under .st-key-appt_shell (plus the .appt-* classes it
# wraps) so this redesign cannot leak into other pages or sections.
# ---------------------------------------------------------------------------
APPT_CSS = """
<style>
/* Keep the page content tight under the top bar. Streamlit inserts several
   zero-height helper blocks (CSS/components/FAB anchor) above the page shell
   that each add a 1rem flex gap -- cancel them for this page only and use a
   small, consistent top inset instead. */
.stApp .block-container:has(.st-key-appt_shell) {
  padding-top: 98px !important;
}
.stApp [data-testid="stMainBlockContainer"] > div:has(.st-key-appt_shell) {
  gap: 0 !important;
}
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"] .st-key-appt_shell) > *,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] div.st-key-appt_shell) > div.stElementContainer.element-container,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] div.st-key-appt_shell) > div[data-testid="stLayoutWrapper"] {
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
@media (max-width: 1024px) {
  .stApp .block-container:has(.st-key-appt_shell) {
    padding-top: 70px !important;
  }
}

/* --------------------------------------------------------- Appointments */
.stApp .st-key-appt_shell {
  max-width: 1040px;
  margin: 0 auto;
  width: 100%;
  gap: 12px !important;
}
.stApp .st-key-appt_shell [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

/* Header + overview */
.appt-hero {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: end;
  gap: 22px;
  padding: 0 2px 2px;
}
.appt-hero-copy { min-width: 0; }
.appt-kicker {
  display: inline-flex; align-items: center; gap: 8px;
  margin-bottom: 10px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .18em;
  text-transform: uppercase; color: #f3a9c8;
}
.appt-kicker-icon {
  width: 26px; height: 26px; border-radius: 8px;
  display: grid; place-items: center; flex-shrink: 0;
  background: linear-gradient(135deg, rgba(246,166,193,.24), rgba(201,87,139,.20));
  border: 1px solid rgba(246,166,193,.28);
  color: #f6a6c1;
}
.appt-kicker-icon svg { width: 14px; height: 14px; }
.stApp .st-key-appt_shell .appt-heading {
  margin: 0;
  font-family: var(--font-display);
  font-size: clamp(2rem, 3.2vw, 2.8rem);
  font-weight: 400;
  line-height: 1.06;
  letter-spacing: -.01em;
  color: hsl(var(--text)) !important;
}
.appt-heading em {
  font-style: italic;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  color: #e875a5;
}
.stApp .st-key-appt_shell p.appt-sub {
  margin: 10px 0 0;
  max-width: 600px;
  font-size: 13.5px;
  line-height: 1.6;
  color: hsl(var(--muted)) !important;
}
.appt-overview {
  display: flex; align-items: stretch;
  padding: 10px 4px;
  border-radius: 18px;
  background: linear-gradient(160deg, hsl(var(--surface) / .95), hsl(var(--surface) / .6));
  border: 1px solid hsl(var(--stroke));
  box-shadow: 0 14px 34px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.03);
  -webkit-backdrop-filter: blur(10px);
  backdrop-filter: blur(10px);
}
.appt-stat {
  position: relative;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  min-width: 82px; padding: 4px 18px;
}
.appt-stat + .appt-stat::before {
  content: ''; position: absolute; left: 0; top: 20%; bottom: 20%; width: 1px;
  background: hsl(var(--stroke));
}
.appt-stat-value {
  font-size: 23px; font-weight: 700; line-height: 1.05; letter-spacing: -.02em;
  font-variant-numeric: tabular-nums; color: hsl(var(--text));
}
.appt-stat-label {
  display: inline-flex; align-items: center; gap: 5px;
  margin-top: 6px;
  font-size: 9px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: hsl(var(--muted)); white-space: nowrap;
}
.appt-stat-dot {
  width: 5px; height: 5px; border-radius: 50%;
  background: currentColor; display: inline-block;
}
.appt-stat--upcoming .appt-stat-value { color: #7dd3fc; }
.appt-stat--upcoming .appt-stat-dot { color: #38bdf8; box-shadow: 0 0 0 3px rgba(56,189,248,.15); }
.appt-stat--done .appt-stat-value { color: #6ee7b7; }
.appt-stat--done .appt-stat-dot { color: #34d399; box-shadow: 0 0 0 3px rgba(52,211,153,.15); }

/* Schedule list heading */
.appt-list-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 0 2px; margin-top: 0;
}
.appt-list-title {
  display: inline-flex; align-items: center; gap: 8px; min-width: 0;
  font-size: 13px; font-weight: 700; letter-spacing: .01em; color: hsl(var(--text));
}
.appt-list-title > svg { width: 15px; height: 15px; color: hsl(var(--accent)); flex-shrink: 0; }
.appt-list-count {
  display: inline-flex; align-items: center; height: 20px; padding: 0 8px;
  border-radius: 999px;
  background: hsl(var(--stroke) / .55); border: 1px solid hsl(var(--stroke));
  color: hsl(var(--muted)); font-size: 10px; font-weight: 600; letter-spacing: .02em;
  white-space: nowrap;
}
.appt-list-sort {
  display: inline-flex; align-items: center; gap: 6px;
  color: hsl(var(--muted)); font-size: 11px; font-weight: 500; white-space: nowrap;
}
.appt-list-sort svg { width: 12.5px; height: 12.5px; opacity: .8; }

/* Appointment card (the Streamlit container with key="appt_card_<id>") */
.stApp .st-key-appt_shell [class*="st-key-appt_card_"] {
  position: relative;
  overflow: hidden;
  padding: 16px 18px 14px 20px !important;
  gap: 13px !important;
  border-radius: 18px !important;
  border: 1px solid hsl(330 13% 18.5%) !important;
  background: linear-gradient(155deg, hsl(330 16% 10.5% / .98) 0%, hsl(330 16% 7.5% / .98) 100%) !important;
  box-shadow: 0 10px 28px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.025);
  transition: border-color .22s ease, box-shadow .22s ease, transform .22s ease;
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:hover {
  border-color: hsl(330 24% 27%) !important;
  box-shadow: 0 16px 38px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.035);
  transform: translateY(-2px);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]::before {
  content: '';
  position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px;
  border-radius: 0 4px 4px 0;
  background: linear-gradient(180deg, #F6A6C1, #C9578B);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--completed)::before {
  background: linear-gradient(180deg, #6ee7b7, #10b981);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--today)::before {
  background: linear-gradient(180deg, #fde68a, #f59e0b);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--tomorrow)::before {
  background: linear-gradient(180deg, #c4b5fd, #8b5cf6);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--upcoming)::before {
  background: linear-gradient(180deg, #7dd3fc, #38bdf8);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--past)::before {
  background: linear-gradient(180deg, #fda4af, #f43f5e);
}
.stApp .st-key-appt_shell [class*="st-key-appt_card_"]:has(.appt-card--unknown)::before {
  background: linear-gradient(180deg, #cbd5e1, #64748b);
}

/* Per-status colour tokens */
.appt-card {
  --accent-ink: #ffd3e4;
  --accent-bg: rgba(232,117,165,.13);
  --accent-bg-strong: rgba(232,117,165,.22);
  --accent-border: rgba(246,166,193,.30);
  display: flex; flex-direction: column; gap: 13px;
}
.appt-card--completed { --accent-ink: #a7f3d0; --accent-bg: rgba(52,211,153,.10); --accent-bg-strong: rgba(52,211,153,.18); --accent-border: rgba(110,231,183,.28); }
.appt-card--today { --accent-ink: #fde68a; --accent-bg: rgba(251,191,36,.11); --accent-bg-strong: rgba(251,191,36,.20); --accent-border: rgba(251,191,36,.32); }
.appt-card--tomorrow { --accent-ink: #c4b5fd; --accent-bg: rgba(139,92,246,.13); --accent-bg-strong: rgba(139,92,246,.22); --accent-border: rgba(167,139,250,.30); }
.appt-card--upcoming { --accent-ink: #7dd3fc; --accent-bg: rgba(56,189,248,.10); --accent-bg-strong: rgba(56,189,248,.18); --accent-border: rgba(125,211,252,.28); }
.appt-card--past { --accent-ink: #fda4af; --accent-bg: rgba(251,113,133,.10); --accent-bg-strong: rgba(251,113,133,.18); --accent-border: rgba(253,164,175,.28); }
.appt-card--unknown { --accent-ink: #cbd5e1; --accent-bg: rgba(148,163,184,.11); --accent-bg-strong: rgba(148,163,184,.18); --accent-border: rgba(203,213,225,.26); }

/* Card top row: date/time | patient | status */
.appt-head {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  grid-template-areas: "when patient status";
  align-items: center;
  column-gap: 18px;
  row-gap: 10px;
}
.appt-when { grid-area: when; display: flex; align-items: center; gap: 12px; }
.appt-date {
  width: 62px; min-width: 62px; height: 70px;
  border-radius: 14px;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px;
  background: linear-gradient(160deg, var(--accent-bg-strong), hsl(330 14% 8% / .35));
  border: 1px solid var(--accent-border);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.07);
}
.appt-date-month { font-size: 9px; font-weight: 700; letter-spacing: .15em; line-height: 1; text-transform: uppercase; color: var(--accent-ink); }
.appt-date-day { font-size: 25px; font-weight: 700; line-height: 1.08; letter-spacing: -.02em; color: hsl(var(--text)); font-variant-numeric: tabular-nums; }
.appt-date-weekday { font-size: 8.5px; font-weight: 700; letter-spacing: .1em; line-height: 1; text-transform: uppercase; color: hsl(var(--muted)); }
.appt-time { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.appt-time-label { font-size: 8.5px; font-weight: 700; letter-spacing: .14em; line-height: 1; text-transform: uppercase; color: hsl(var(--muted)); }
.appt-time-value {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 13px; font-weight: 700; line-height: 1.25; letter-spacing: -.01em;
  color: hsl(var(--text)); white-space: nowrap; font-variant-numeric: tabular-nums;
}
.appt-time-value svg { width: 13.5px; height: 13.5px; color: var(--accent-ink); flex-shrink: 0; }

.appt-patient { grid-area: patient; display: flex; align-items: center; gap: 11px; min-width: 0; }
.appt-avatar {
  width: 40px; height: 40px; border-radius: 50%; flex-shrink: 0;
  display: grid; place-items: center;
  font-size: 12.5px; font-weight: 700; letter-spacing: .03em; color: #2a0d1b;
  background: linear-gradient(135deg, #fbd0e0 0%, #e875a5 100%);
  border: 2px solid rgba(255,255,255,.12);
  box-shadow: 0 4px 12px rgba(0,0,0,.25);
}
.appt-patient-info { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.appt-name-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; }
.appt-name { font-size: 16px; font-weight: 700; line-height: 1.25; letter-spacing: -.01em; color: hsl(var(--text)); overflow-wrap: anywhere; }
.appt-id-chip {
  display: inline-flex; align-items: center; gap: 4px; height: 20px; padding: 0 7px;
  border-radius: 6px;
  background: hsl(var(--stroke) / .5); border: 1px solid hsl(var(--stroke));
  color: hsl(var(--muted)); font-size: 9.5px; font-weight: 600; letter-spacing: .03em;
  white-space: nowrap;
}
.appt-id-chip svg { width: 11px; height: 11px; }
.appt-contact { display: flex; align-items: center; flex-wrap: wrap; gap: 3px 14px; min-width: 0; font-size: 11.5px; line-height: 1.4; color: hsl(var(--muted)); }
.appt-contact-item { display: inline-flex; align-items: center; gap: 5px; min-width: 0; color: hsl(var(--muted)); text-decoration: none; }
.appt-contact-item svg { width: 12px; height: 12px; flex-shrink: 0; opacity: .85; }
.appt-contact-item span { overflow-wrap: anywhere; }
.stApp .st-key-appt_shell a.appt-contact-item { color: hsl(var(--muted)) !important; text-decoration: none !important; transition: color .18s ease; }
.stApp .st-key-appt_shell a.appt-contact-item:hover { color: hsl(var(--text)) !important; }
.appt-contact-empty { font-style: italic; opacity: .72; }

.appt-status-wrap { grid-area: status; justify-self: end; align-self: start; }
.appt-badge {
  display: inline-flex; align-items: center; gap: 6px; height: 28px; padding: 0 11px 0 9px;
  border-radius: 999px;
  background: var(--accent-bg); border: 1px solid var(--accent-border);
  color: var(--accent-ink);
  font-size: 11px; font-weight: 700; letter-spacing: .015em; line-height: 1; white-space: nowrap;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.04);
}
.appt-badge svg { width: 13px; height: 13px; flex-shrink: 0; }

/* Card detail strip */
.appt-details {
  display: grid;
  grid-template-columns: minmax(0, 1.1fr) minmax(0, 1.25fr) minmax(0, .95fr);
  padding: 11px 2px;
  border-radius: 13px;
  background: hsl(330 14% 6.5% / .55);
  border: 1px solid hsl(var(--stroke) / .7);
}
.appt-details--two { grid-template-columns: minmax(0, 1.1fr) minmax(0, 1.25fr); }
.appt-detail { display: flex; align-items: flex-start; gap: 9px; padding: 0 12px; min-width: 0; }
.appt-detail + .appt-detail { border-left: 1px solid hsl(var(--stroke) / .6); }
.appt-detail-icon {
  width: 29px; height: 29px; border-radius: 9px; flex-shrink: 0;
  display: grid; place-items: center; margin-top: 1px;
  background: var(--accent-bg); border: 1px solid var(--accent-border); color: var(--accent-ink);
}
.appt-detail-icon svg { width: 14px; height: 14px; }
.appt-detail-text { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.appt-detail-label { font-size: 8.5px; font-weight: 700; letter-spacing: .13em; line-height: 1.3; text-transform: uppercase; color: hsl(var(--muted)); }
.appt-detail-value { font-size: 12.5px; font-weight: 600; line-height: 1.4; color: hsl(var(--text)); overflow-wrap: anywhere; }
.appt-detail-sub { font-size: 11px; line-height: 1.4; color: hsl(var(--muted)); overflow-wrap: anywhere; }
.appt-detail-phone { display: inline-flex; align-items: center; gap: 4px; margin-top: 1px; }
.appt-detail-phone svg { width: 10.5px; height: 10.5px; flex-shrink: 0; }

/* Reason callout */
.appt-reason {
  display: flex; align-items: flex-start; gap: 9px;
  padding: 9px 12px;
  border-radius: 11px;
  background: linear-gradient(90deg, rgba(232,117,165,.085), rgba(232,117,165,.02));
  border: 1px solid rgba(232,117,165,.16);
}
.appt-reason-icon { display: grid; place-items: center; flex-shrink: 0; margin-top: 1px; color: hsl(var(--accent)); }
.appt-reason-icon svg { width: 13.5px; height: 13.5px; }
.appt-reason-body { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.appt-reason-label { font-size: 8.5px; font-weight: 700; letter-spacing: .13em; line-height: 1.3; text-transform: uppercase; color: #f0a9c6; }
.appt-reason-text { font-size: 12px; line-height: 1.5; color: hsl(330 14% 86%); overflow-wrap: anywhere; white-space: pre-wrap; }

/* Action row inside the card */
div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] {
  gap: 8px !important;
  align-items: center !important;
  margin-top: 0;
  padding-top: 12px;
  border-top: 1px solid hsl(var(--stroke) / .65);
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"],
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] { width: 100%; }
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button,
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button {
  width: 100%;
  min-height: 38px !important;
  padding: 0.4rem 0.7rem !important;
  border-radius: 11px !important;
  background: hsl(var(--stroke) / .38) !important;
  border: 1px solid hsl(var(--stroke)) !important;
  color: hsl(var(--text)) !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  transition: background .18s ease, border-color .18s ease, color .18s ease, transform .18s ease, filter .18s ease;
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button:hover:not(:disabled),
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button:hover:not(:disabled) {
  background: rgba(232,117,165,.14) !important;
  border-color: rgba(246,166,193,.48) !important;
  color: #fff !important;
  transform: translateY(-1px);
  filter: none !important;
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button:active:not(:disabled),
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button:active:not(:disabled) { transform: translateY(0); }
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button div[data-testid="stMarkdownContainer"],
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button p,
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button p {
  margin: 0 !important;
  color: inherit !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  line-height: 1.2 !important;
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stDownloadButton"] button span[data-testid="stIconMaterial"],
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button span[data-testid="stIconMaterial"] {
  color: inherit !important;
  font-size: 16px !important;
  flex-shrink: 0;
}

/* Primary action: Mark as completed */
div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child div[data-testid="stButton"] button:not(:disabled) {
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 50%, #C9578B 100%) !important;
  border-color: transparent !important;
  color: #200b15 !important;
  font-weight: 700 !important;
  box-shadow: 0 6px 16px rgba(201,87,139,.22) !important;
}
div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child div[data-testid="stButton"] button:not(:disabled):hover {
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 50%, #C9578B 100%) !important;
  border-color: transparent !important;
  color: #200b15 !important;
  filter: brightness(1.07) !important;
}
div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child div[data-testid="stButton"] button:not(:disabled) p,
div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child div[data-testid="stButton"] button:not(:disabled) span[data-testid="stIconMaterial"] {
  color: #200b15 !important;
  font-weight: 700 !important;
}

/* Disabled "Completed" button -> calm emerald state */
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button:disabled {
  background: rgba(52,211,153,.09) !important;
  border-color: rgba(110,231,183,.26) !important;
  color: #6ee7b7 !important;
  opacity: 1 !important;
  cursor: default;
  box-shadow: none !important;
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button:disabled p,
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stButton"] button:disabled span[data-testid="stIconMaterial"] {
  color: #6ee7b7 !important;
}

/* "No report attached" caption styled as a quiet placeholder */
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stCaptionContainer"] {
  display: flex; align-items: center; justify-content: center;
  min-height: 38px; padding: 4px 8px;
  border-radius: 11px;
  background: hsl(var(--stroke) / .16);
  border: 1px dashed hsl(var(--stroke) / .9);
  text-align: center;
}
div.stApp .st-key-appt_shell [class*="st-key-appt_card_"] div[data-testid="stCaptionContainer"] p {
  margin: 0 !important;
  color: hsl(var(--muted)) !important;
  font-size: 11px !important;
  line-height: 1.3 !important;
}

/* Empty state */
.appt-empty {
  display: flex; flex-direction: column; align-items: center; text-align: center; gap: 6px;
  padding: 42px 24px;
  border-radius: 18px;
  background: linear-gradient(160deg, hsl(var(--surface) / .9), hsl(var(--surface) / .45));
  border: 1px dashed hsl(var(--stroke));
}
.appt-empty-icon {
  width: 52px; height: 52px; border-radius: 16px;
  display: grid; place-items: center; margin-bottom: 6px;
  background: linear-gradient(135deg, rgba(246,166,193,.22), rgba(201,87,139,.16));
  border: 1px solid rgba(246,166,193,.26); color: #f6a6c1;
}
.appt-empty-icon svg { width: 24px; height: 24px; }
.appt-empty-title { font-size: 15px; font-weight: 700; letter-spacing: -.01em; color: hsl(var(--text)); }
.appt-empty-text { max-width: 430px; font-size: 12.5px; line-height: 1.6; color: hsl(var(--muted)); }

/* Responsive: laptop widths, tablet and mobile */
@media (max-width: 1100px) {
  .appt-hero { grid-template-columns: 1fr; align-items: start; gap: 14px; }
  .appt-overview { width: 100%; }
  .appt-stat { flex: 1; min-width: 0; padding: 4px 8px; }
}

@media (max-width: 900px) {
  div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] {
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    align-items: stretch !important;
  }
  div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    width: auto !important;
    flex: 1 1 calc(50% - 4px) !important;
    min-width: 0 !important;
  }
  div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
    flex: 1 1 100% !important;
  }
}

@media (max-width: 720px) {
  .appt-head {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas: "when status" "patient patient";
    column-gap: 10px;
    row-gap: 12px;
    align-items: start;
  }
  .appt-details, .appt-details--two { grid-template-columns: 1fr; padding: 4px 0; }
  .appt-detail { padding: 9px 12px; }
  .appt-detail + .appt-detail { border-left: none; border-top: 1px solid hsl(var(--stroke) / .6); }
}

@media (max-width: 640px) {
  .stApp .st-key-appt_shell { gap: 10px !important; }
  .appt-hero { gap: 12px; padding: 0 1px; }
  .appt-kicker { margin-bottom: 8px; font-size: 9.5px; letter-spacing: .15em; }
  .appt-kicker-icon { width: 23px; height: 23px; border-radius: 7px; }
  .stApp .st-key-appt_shell .appt-heading { font-size: clamp(1.75rem, 7.6vw, 2.15rem); }
  .stApp .st-key-appt_shell p.appt-sub { margin-top: 8px; font-size: 12.5px; line-height: 1.55; }
  .appt-overview { padding: 8px 2px; border-radius: 15px; }
  .appt-stat-value { font-size: 19px; }
  .appt-stat-label { margin-top: 5px; font-size: 8px; letter-spacing: .09em; }
  .appt-list-head { padding: 0 1px; }
  .appt-list-title { gap: 6px; font-size: 12px; }
  .appt-list-sort { font-size: 10px; }
  .appt-list-sort span { display: none; }

  .stApp .st-key-appt_shell [class*="st-key-appt_card_"] {
    padding: 13px 12px 12px 15px !important;
    gap: 11px !important;
    border-radius: 16px !important;
  }
  .stApp .st-key-appt_shell [class*="st-key-appt_card_"]::before { top: 12px; bottom: 12px; }
  .appt-card { gap: 11px; }
  .appt-when { gap: 10px; }
  .appt-date { width: 56px; min-width: 56px; height: 64px; border-radius: 12px; }
  .appt-date-month { font-size: 8.5px; }
  .appt-date-day { font-size: 22px; }
  .appt-date-weekday { font-size: 8px; }
  .appt-time-label { font-size: 8px; }
  .appt-time-value { font-size: 12.5px; }
  .appt-avatar { width: 36px; height: 36px; font-size: 11.5px; }
  .appt-name { font-size: 15px; }
  .appt-badge { height: 26px; padding: 0 9px 0 8px; gap: 5px; font-size: 10.5px; }
  .appt-badge svg { width: 12px; height: 12px; }
  .appt-detail { padding: 8px 11px; }
  .appt-detail-value { font-size: 12px; }
  .appt-reason { padding: 8px 10px; }
  .appt-reason-text { font-size: 11.5px; }
  div.stApp .st-key-appt_shell div[class*="st-key-appt_card_"] div[data-testid="stLayoutWrapper"] div[data-testid="stHorizontalBlock"] { padding-top: 11px; }
  .appt-empty { padding: 30px 16px; border-radius: 16px; }
}
</style>
"""

APPT_ICON_PATHS = {
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "calendar-plus": '<path d="M8 2v4M16 2v4"/><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M3 10h18M12 14v4M10 16h4"/>',
    "calendar-clock": '<path d="M8 2v4M16 2v4"/><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M3 10h18M12 14v3l2.5 1.5"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "stethoscope": '<path d="M11 2v2"/><path d="M5 2v2"/><path d="M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>',
    "map-pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "phone": '<path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"/>',
    "mail": '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/>',
    "id-card": '<rect x="2" y="5" width="20" height="14" rx="2"/><circle cx="8" cy="12" r="2"/><path d="M14 10h4M14 14h4"/>',
    "note": '<path d="M15.5 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V8.5L15.5 3Z"/><path d="M15 3v6h6"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
    "sunrise": '<path d="M12 2v6M4.93 10.93l1.41 1.41M2 18h2M20 18h2M19.07 10.93l-1.41 1.41M22 22H2M8 6l4-4 4 4M16 18a4 4 0 0 0-8 0"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "help-circle": '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "sort": '<path d="M3 6h18M6 12h12M10 18h4"/>',
}
APPT_STATUS_ICONS = {
    "completed": "check-circle",
    "today": "sparkles",
    "tomorrow": "sunrise",
    "upcoming": "calendar-clock",
    "past": "history",
    "unknown": "help-circle",
}


def _appt_icon(name: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{APPT_ICON_PATHS[name]}</svg>'
    )


def _appt_esc(value) -> str:
    return _html.escape(str(value if value is not None else ""), quote=True)


def _appt_text(appt: dict, field: str) -> str:
    return str(appt.get(field) or "").strip()


def _appt_status(appt: dict, a_date, today: datetime.date) -> tuple[str, str]:
    """Returns (label, tone) -- the original countdown wording, plus a richer
    colour tone used only for the badge/date tile styling."""
    is_completed = (appt.get("status") or "").strip().lower() == "completed"
    days_away = (a_date - today).days if a_date else None
    if is_completed:
        return "Completed", "completed"
    if days_away is None:
        return "Date unknown", "unknown"
    if days_away == 0:
        return "Today", "today"
    if days_away == 1:
        return "Tomorrow", "tomorrow"
    if days_away > 1:
        return f"In {days_away} days", "upcoming"
    return f"{abs(days_away)} days ago", "past"


def _appt_header_html(total: int, upcoming: int, completed: int) -> str:
    return (
        '<section class="appt-hero">'
        '<div class="appt-hero-copy">'
        f'<div class="appt-kicker"><span class="appt-kicker-icon">{_appt_icon("calendar")}</span>'
        '<span>Patient scheduling</span></div>'
        '<h2 class="section-heading appt-heading">Patient appointment<br><em>bookings.</em></h2>'
        '<p class="section-sub appt-sub">Appointments patients have booked with specialists through their portal -- '
        'for your visibility, not for managing here. Patients book, reschedule, or cancel their own '
        'appointments from the Patient Portal.</p>'
        '</div>'
        '<div class="appt-overview" aria-label="Appointment summary">'
        f'<div class="appt-stat"><span class="appt-stat-value">{total}</span>'
        '<span class="appt-stat-label">Total</span></div>'
        f'<div class="appt-stat appt-stat--upcoming"><span class="appt-stat-value">{upcoming}</span>'
        '<span class="appt-stat-label"><i class="appt-stat-dot"></i>Upcoming</span></div>'
        f'<div class="appt-stat appt-stat--done"><span class="appt-stat-value">{completed}</span>'
        '<span class="appt-stat-label"><i class="appt-stat-dot"></i>Completed</span></div>'
        '</div>'
        '</section>'
    )


def _appt_list_head_html(total: int) -> str:
    booked_label = "1 booked" if total == 1 else f"{total} booked"
    return (
        '<div class="appt-list-head">'
        f'<div class="appt-list-title">{_appt_icon("calendar-clock")}'
        f'<span>Appointment schedule</span><span class="appt-list-count">{booked_label}</span></div>'
        f'<div class="appt-list-sort">{_appt_icon("sort")}<span>Sorted by date &amp; time</span></div>'
        '</div>'
    )


def _appt_empty_html() -> str:
    return (
        '<div class="appt-empty">'
        f'<div class="appt-empty-icon">{_appt_icon("calendar")}</div>'
        '<div class="appt-empty-title">No appointments booked yet</div>'
        '<div class="appt-empty-text">Once a patient books an appointment from their portal, it will show up '
        'here with a reminder countdown and a calendar download.</div>'
        '</div>'
    )


def _appt_card_html(appt: dict, a_date, when_label: str, status_key: str) -> str:
    patient_name = _appt_text(appt, "patient_name") or "n/a"
    patient_id = _appt_text(appt, "patient_id")
    patient_phone = _appt_text(appt, "patient_phone")
    patient_email = _appt_text(appt, "patient_email")
    specialist = _appt_text(appt, "specialist_name") or "n/a"
    specialty = _appt_text(appt, "specialty") or "n/a"
    clinic = _appt_text(appt, "clinic") or "n/a"
    clinic_phone = _appt_text(appt, "phone")
    created_at = _appt_text(appt, "created_at")
    reason = _appt_text(appt, "reason")
    raw_date = _appt_text(appt, "appt_date")
    raw_time = _appt_text(appt, "appt_time")

    # Date tile + time
    if a_date:
        month_label = a_date.strftime("%b").upper()
        day_label = f"{a_date.day:02d}"
        weekday_label = a_date.strftime("%a").upper()
        date_aria = a_date.strftime("%A, %B %d, %Y")
    else:
        month_label, day_label, weekday_label = "TBD", "--", "NO DATE"
        date_aria = "Date unknown"
    try:
        time_label = datetime.datetime.strptime(raw_time, "%H:%M").strftime("%I:%M %p")
    except ValueError:
        time_label = raw_time or "n/a"

    # Patient avatar + identity chips
    name_parts = [p for p in re.split(r"\s+", patient_name) if p and p[0].isalnum()]
    initials = "".join(p[0].upper() for p in name_parts[:2]) or "PT"
    id_chip = (
        f'<span class="appt-id-chip" title="Patient ID">{_appt_icon("id-card")}'
        f'<span>ID {_appt_esc(patient_id)}</span></span>'
    ) if patient_id else ""

    contact_items = []
    if patient_phone:
        tel_digits = re.sub(r"[^0-9+]", "", patient_phone)
        if tel_digits:
            contact_items.append(
                f'<a class="appt-contact-item" href="tel:{_appt_esc(tel_digits)}" title="Patient phone" '
                f'aria-label="Patient phone: {_appt_esc(patient_phone)}">{_appt_icon("phone")}'
                f'<span>{_appt_esc(patient_phone)}</span></a>'
            )
        else:
            contact_items.append(
                f'<span class="appt-contact-item" title="Patient phone">{_appt_icon("phone")}'
                f'<span>{_appt_esc(patient_phone)}</span></span>'
            )
    if patient_email:
        contact_items.append(
            f'<a class="appt-contact-item" href="mailto:{_appt_esc(patient_email)}" title="Patient email" '
            f'aria-label="Patient email: {_appt_esc(patient_email)}">{_appt_icon("mail")}'
            f'<span>{_appt_esc(patient_email)}</span></a>'
        )
    if not contact_items:
        contact_items.append('<span class="appt-contact-item appt-contact-empty">No phone or email on file</span>')

    # Status badge
    badge_icon = APPT_STATUS_ICONS.get(status_key, "calendar")
    badge_html = (
        f'<span class="appt-badge appt-badge--{status_key}">{_appt_icon(badge_icon)}'
        f'<span>{_appt_esc(when_label)}</span></span>'
    )

    # Detail strip: doctor, location (+ clinic phone), booked on
    clinic_phone_html = (
        f'<span class="appt-detail-sub appt-detail-phone">{_appt_icon("phone")}'
        f'<span>Clinic phone: {_appt_esc(clinic_phone)}</span></span>'
    ) if clinic_phone else ""
    booked_html = (
        '<div class="appt-detail appt-detail--booked">'
        f'<span class="appt-detail-icon">{_appt_icon("calendar-plus")}</span>'
        '<div class="appt-detail-text"><span class="appt-detail-label">Booked on</span>'
        f'<span class="appt-detail-value">{_appt_esc(created_at)}</span></div></div>'
    ) if created_at else ""
    details_class = "appt-details" if created_at else "appt-details appt-details--two"
    details_html = (
        f'<div class="{details_class}">'
        '<div class="appt-detail appt-detail--doctor">'
        f'<span class="appt-detail-icon">{_appt_icon("stethoscope")}</span>'
        '<div class="appt-detail-text"><span class="appt-detail-label">Doctor</span>'
        f'<span class="appt-detail-value">{_appt_esc(specialist)}</span>'
        f'<span class="appt-detail-sub">{_appt_esc(specialty)}</span></div></div>'
        '<div class="appt-detail appt-detail--location">'
        f'<span class="appt-detail-icon">{_appt_icon("map-pin")}</span>'
        '<div class="appt-detail-text"><span class="appt-detail-label">Location</span>'
        f'<span class="appt-detail-value">{_appt_esc(clinic)}</span>{clinic_phone_html}</div></div>'
        f'{booked_html}</div>'
    )

    reason_html = (
        '<div class="appt-reason">'
        f'<span class="appt-reason-icon">{_appt_icon("note")}</span>'
        '<div class="appt-reason-body"><span class="appt-reason-label">Reason</span>'
        f'<span class="appt-reason-text">{_appt_esc(reason)}</span></div></div>'
    ) if reason else ""

    return (
        f'<div class="appt-card appt-card--{status_key}">'
        '<div class="appt-head">'
        '<div class="appt-when">'
        f'<div class="appt-date" title="{_appt_esc(raw_date or "Date unknown")}" aria-label="Appointment date: {_appt_esc(date_aria)}">'
        f'<span class="appt-date-month">{_appt_esc(month_label)}</span>'
        f'<span class="appt-date-day">{_appt_esc(day_label)}</span>'
        f'<span class="appt-date-weekday">{_appt_esc(weekday_label)}</span></div>'
        '<div class="appt-time"><span class="appt-time-label">Time</span>'
        f'<span class="appt-time-value">{_appt_icon("clock")}<span>{_appt_esc(time_label)}</span></span></div>'
        '</div>'
        '<div class="appt-patient">'
        f'<div class="appt-avatar" aria-hidden="true">{_appt_esc(initials)}</div>'
        '<div class="appt-patient-info">'
        f'<div class="appt-name-row"><span class="appt-name">{_appt_esc(patient_name)}</span>{id_chip}</div>'
        f'<div class="appt-contact">{"".join(contact_items)}</div>'
        '</div>'
        '</div>'
        f'<div class="appt-status-wrap">{badge_html}</div>'
        '</div>'
        f'{details_html}'
        f'{reason_html}'
        '</div>'
    )


st.markdown(CSS + APPT_CSS, unsafe_allow_html=True)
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

browser_cookies = get_browser_cookies()

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("doctor_name", "")
st.session_state.setdefault("doctor_email", "")

if not st.session_state["authenticated"] and browser_cookies:
    restored = restore_login_from_cookies(browser_cookies)
    if restored:
        st.session_state["authenticated"] = True
        st.session_state["doctor_name"], st.session_state["doctor_email"] = restored

if not st.session_state["authenticated"]:
    st.markdown('<div class="login-topspace"></div>', unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 1.15, 1])
    with col_center:
        with st.container(key="login_card", border=True):
            st.markdown(
                f"""
                <div class="login-badge"><span class="dot"></span> Clinician access only</div>
                <div class="login-logo">
                  {logo_img_tag(150)}
                  <p>Sign in on the screening workspace to view<br>appointments.</p>
                </div>
                <div class="login-divider"></div>
                <a class="btn btn-primary" href="/Screening" target="_self"
                   style="width:100%; justify-content:center; box-sizing:border-box;">Go to sign in</a>
                """,
                unsafe_allow_html=True,
            )
    st.stop()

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
        <a class="btn btn-outline" href="/Screening" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          &larr; Back to Screening
        </a>
        <a class="btn btn-outline" href="/History" target="_self"
           style="width:100%; justify-content:center; box-sizing:border-box; margin-bottom:10px;">
          Patient Screening History &rarr;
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
        time.sleep(0.6)
        st.rerun()

# ------------------------------------------------------- Appointments data
appointments = read_appointments()
today = datetime.date.today()


def _sort_key(a: dict):
    try:
        return datetime.datetime.strptime(f"{a['appt_date']} {a['appt_time']}", "%Y-%m-%d %H:%M")
    except (ValueError, KeyError, TypeError):
        return datetime.datetime.max


appointments.sort(key=_sort_key)
prepared_appointments = []
for _appt in appointments:
    try:
        _a_date = datetime.datetime.strptime(_appt["appt_date"], "%Y-%m-%d").date()
    except (ValueError, KeyError, TypeError):
        _a_date = None
    _when_label, _status_key = _appt_status(_appt, _a_date, today)
    prepared_appointments.append((_appt, _a_date, _when_label, _status_key))

total_appointments = len(prepared_appointments)
completed_appointments = sum(1 for _, _, _, key in prepared_appointments if key == "completed")
upcoming_appointments = sum(
    1 for _, _, _, key in prepared_appointments if key in ("today", "tomorrow", "upcoming")
)

# ------------------------------------------------- Patient Appointments UI
with st.container(key="appt_shell"):
    st.markdown(
        _appt_header_html(total_appointments, upcoming_appointments, completed_appointments),
        unsafe_allow_html=True,
    )

    if not prepared_appointments:
        st.markdown(_appt_empty_html(), unsafe_allow_html=True)
    else:
        st.markdown(_appt_list_head_html(total_appointments), unsafe_allow_html=True)

        for appt, a_date, when_label, status_key in prepared_appointments:
            is_completed = status_key == "completed"

            with st.container(key=f"appt_card_{appt['appointment_id']}", border=True):
                st.markdown(
                    _appt_card_html(appt, a_date, when_label, status_key),
                    unsafe_allow_html=True,
                )

                col_ics, col_report, col_complete = st.columns(3, vertical_alignment="center")
                with col_ics:
                    if a_date:
                        try:
                            a_time = datetime.datetime.strptime(appt.get("appt_time", "09:00"), "%H:%M").time()
                        except (ValueError, TypeError):
                            a_time = datetime.time(9, 0)
                        start_dt = datetime.datetime.combine(a_date, a_time)
                        end_dt = start_dt + datetime.timedelta(minutes=30)
                        ics_text = build_ics_event(
                            summary=f"Appointment with {appt.get('specialist_name', 'n/a')} ({appt.get('specialty', 'n/a')})",
                            description=(
                                f"Patient: {appt.get('patient_name', 'n/a')}\n"
                                f"Reason: {appt.get('reason') or 'n/a'}\n"
                                f"Booked via OncoSense"
                            ),
                            start=start_dt, end=end_dt, location=appt.get("clinic") or "",
                        )
                        st.download_button(
                            "Add to calendar", data=ics_text.encode("utf-8"),
                            file_name=f"appointment_{appt['appointment_id']}.ics", mime="text/calendar",
                            icon=":material/event:", use_container_width=True, key=f"ics_{appt['appointment_id']}",
                        )
                with col_report:
                    report_path = (appt.get("report_path") or "").strip()
                    report_file = (REPORTS_DIR.parent / report_path) if report_path else None
                    if report_file and report_file.exists():
                        st.download_button(
                            "Download report", data=report_file.read_bytes(),
                            file_name=f"oncosense_report_{appt.get('patient_id') or 'patient'}.html", mime="text/html",
                            icon=":material/download:", use_container_width=True, key=f"dl_report_{appt['appointment_id']}",
                        )
                    else:
                        st.caption("No report attached")
                with col_complete:
                    if is_completed:
                        st.button(
                            "Completed", key=f"completed_{appt['appointment_id']}",
                            icon=":material/check_circle:", use_container_width=True, disabled=True,
                        )
                    else:
                        if st.button(
                            "Mark as completed", key=f"complete_{appt['appointment_id']}",
                            icon=":material/check_circle:", use_container_width=True,
                        ):
                            update_appointment(appt["appointment_id"], {"status": "Completed"})
                            st.success("Marked as completed.")
                            time.sleep(0.4)
                            st.rerun()

st.markdown(
    """
    <footer class="site-footer">
      <div class="footer-links"><a href="/" target="_self">&larr; Back to Home</a></div>
      <div class="footer-bottom">
        <strong>Educational research demo</strong> &bull; Not for clinical use &bull; Appointments recorded
        here are not confirmed with any clinic -- always book or verify directly.
      </div>
    </footer>
    """,
    unsafe_allow_html=True,
)
