"""OncoSense -- Breast Health Education Center.

A public, non-gated reference page (reachable at /Education) covering
general breast-health education: warning signs, screening/mammogram
guidance, risk factors and common misconceptions, healthy-lifestyle
guidance, and FAQs about diagnosis and treatment.

Deliberately lightweight like app.py (no torch/ML imports) so it loads
fast and needs no clinician sign-in -- this content is meant for anyone,
not just the gated screening workspace.
"""
import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_logo_favicon = _ROOT / "assets" / "logo.png"
st.set_page_config(
    page_title="OncoSense -- Breast Health Education Center",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
    initial_sidebar_state="collapsed",
)

sys.path.insert(0, str(_ROOT))

from oncosense_common import (  # noqa: E402
    BREAST_DENSITY_CATEGORIES,
    CANCER_STAGES,
    CANCER_SUBTYPES,
    CAUSES_ITEMS,
    CSS,
    DIAGNOSTIC_STEPS,
    FAQ_ITEMS,
    ICONS,
    LIFESTYLE_TIPS,
    MISCONCEPTIONS,
    RISK_TIERS,
    SCREENING_GUIDELINES,
    SCREENING_STEPS,
    SYMPTOMS_ITEMS,
    TREATMENT_OPTIONS,
    install_page_router,
    logo_img_tag,
    desktop_header_html,
    render_floating_ai_widget,
    render_mobile_navbar,
)

install_page_router("/Education")

# ---------------------------------------------------------------------------
# Breast Health Education Center -- page-scoped icons, styles and markup.
# Everything is scoped under .st-key-edu_shell (plus the .edu-* classes it
# wraps) so this redesign cannot leak into other pages or sections.
# ---------------------------------------------------------------------------
_STROKE = 'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
EDU_ICONS = {
    "book": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5v-15Z"/><path d="M4 20.5A2.5 2.5 0 0 1 6.5 18H20v3H6.5A2.5 2.5 0 0 1 4 20.5Z"/><path d="M8 7.5h8M8 11h5"/></svg>',
    "chevron": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="m9 6 6 6-6 6"/></svg>',
    "alert": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 2.8 19.2a.8.8 0 0 0 .7 1.2h17a.8.8 0 0 0 .7-1.2L12 3Z"/><path d="M12 9.5v4.2"/><circle cx="12" cy="16.9" r=".9" fill="currentColor" stroke="none"/></svg>',
    "scan": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16"/><path d="M7.5 9.2c2.6-2.3 6.4-2.3 9 0"/><path d="M7.5 14.8c2.6 2.3 6.4 2.3 9 0"/><circle cx="12" cy="12" r="1.5"/></svg>',
    "shield": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 4.5 6v5.6c0 4.5 3.1 8 7.5 9.4 4.4-1.4 7.5-4.9 7.5-9.4V6L12 3Z"/><path d="m9 12 2.2 2.2L15.2 10"/></svg>',
    "shield-alert": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 4.5 6v5.6c0 4.5 3.1 8 7.5 9.4 4.4-1.4 7.5-4.9 7.5-9.4V6L12 3Z"/><path d="M12 8.5v4.2"/><circle cx="12" cy="15.6" r=".85" fill="currentColor" stroke="none"/></svg>',
    "search": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/></svg>',
    "medkit": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="3.5" y="7" width="17" height="13" rx="2.5"/><path d="M9 7V5.5A1.5 1.5 0 0 1 10.5 4h3A1.5 1.5 0 0 1 15 5.5V7"/><path d="M12 10.5v6M9 13.5h6"/></svg>',
    "heart": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 20.5s-7.5-4.6-7.5-10.2a4.3 4.3 0 0 1 7.5-2.6 4.3 4.3 0 0 1 7.5 2.6c0 5.6-7.5 10.2-7.5 10.2Z"/></svg>',
    "faq": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="9"/><path d="M9.6 9.2a2.5 2.5 0 0 1 4.8 1c0 1.7-2.4 2.1-2.4 3.6"/><circle cx="12" cy="17" r=".9" fill="currentColor" stroke="none"/></svg>',
    "myth": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="8.5"/><path d="m6 6 12 12"/></svg>',
    "check": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
    "info": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="9"/><path d="M12 11v5.2"/><circle cx="12" cy="7.9" r=".9" fill="currentColor" stroke="none"/></svg>',
    "calendar": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="3.5" y="5" width="17" height="15.5" rx="2.5"/><path d="M8 3v4M16 3v4M3.5 10h17"/></svg>',
    "x": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M6 6l12 12M18 6 6 18"/></svg>',
    "dna": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M7.5 3c0 4.5 9 4.5 9 9s-9 4.5-9 9"/><path d="M16.5 3c0 4.5-9 4.5-9 9s9 4.5 9 9"/><path d="M8.6 7h6.8M8.6 17h6.8"/></svg>',
    "hormone": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="3" y="8.5" width="18" height="7" rx="3.5"/><path d="M12 8.5v7"/></svg>',
    "radiation": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="2.4"/><path d="M12 3.2v3.2M12 17.6v3.2M3.2 12h3.2M17.6 12h3.2M5.8 5.8 8 8M16 16l2.2 2.2M18.2 5.8 16 8M8 16l-2.2 2.2"/></svg>',
    "target": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3.6"/><path d="M12 2.5V6M12 18v3.5M2.5 12H6M18 12h3.5"/></svg>',
    "cells": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="8" cy="8.5" r="3.2"/><circle cx="16" cy="9.5" r="2.6"/><circle cx="11.5" cy="16.5" r="3"/></svg>',
    "stages": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M4 20h16"/><rect x="5" y="13" width="3.6" height="7" rx="1"/><rect x="10.2" y="9.5" width="3.6" height="10.5" rx="1"/><rect x="15.4" y="5.5" width="3.6" height="14.5" rx="1"/></svg>',
    "scale": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3.5v17M7.5 20.5h9M4.5 6.5h15"/><path d="M4.5 6.5 2.2 12.4a2.6 2.6 0 0 0 4.6 0L4.5 6.5ZM19.5 6.5l-2.3 5.9a2.6 2.6 0 0 0 4.6 0l-2.3-5.9Z"/></svg>',
    "glass": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M7 3h10l-1.2 7.2a4 4 0 0 1-7.6 0L7 3Z"/><path d="M12 14.5V21M8.5 21h7"/></svg>',
    "nosmoke": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="2.5" y="13" width="12.5" height="3.5" rx="1"/><path d="M18 14.8h3.5M16.5 9.2c1.6-.7 1.6-2.4.4-3.4M14 6.5c1-.5 1-1.5.3-2.2"/><path d="m4 4 16 16"/></svg>',
    "leaf": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M5 19c0-8.5 5.5-13.5 14.5-14 0 9-5.5 14.5-14.5 14Z"/><path d="M5 19c3.2-5.2 6.8-8.2 10.5-10.2"/></svg>',
    "eye": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M2.5 12S6 5.8 12 5.8 21.5 12 21.5 12 18 18.2 12 18.2 2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="3"/></svg>',
}


def _edu_icon(name: str) -> str:
    """Return an inline SVG icon from the page's own set or the shared set."""
    return EDU_ICONS.get(name) or ICONS.get(name, "")


def _tile(name: str, cls: str) -> str:
    return f'<span class="edu-tile {cls}" aria-hidden="true">{_edu_icon(name)}</span>'


def _sec_head(num: str, icon: str, eyebrow: str, title_html: str, desc: str) -> str:
    return (
        '<header class="edu-sec-head">'
        '<div class="edu-sec-head-row">'
        f'{_tile(icon, "edu-sec-ico")}'
        '<div class="edu-sec-titles">'
        f'<div class="edu-sec-kicker"><span class="edu-sec-num">{num}</span>{eyebrow}</div>'
        f'<h2 class="edu-sec-title">{title_html}</h2>'
        '</div></div>'
        f'<p class="edu-sec-sub">{desc}</p>'
        '</header>'
    )


def _subhead(icon: str, label: str) -> str:
    return (
        f'<div class="edu-subhead"><span class="edu-ico edu-subhead-ico" aria-hidden="true">{_edu_icon(icon)}</span>'
        f'<span>{label}</span></div>'
    )


def _disclaimer(text: str) -> str:
    return (
        f'<p class="edu-disclaimer"><span class="edu-ico edu-disclaimer-ico" aria-hidden="true">{_edu_icon("info")}</span>'
        f'<span>{text}</span></p>'
    )


def _step(num: str, title: str, desc: str) -> str:
    return (
        f'<div class="edu-step"><span class="edu-step-num">{num}</span>'
        f'<strong class="edu-step-title">{title}</strong>'
        f'<p class="edu-step-desc">{desc}</p></div>'
    )


def _card(icon: str, num: str, title: str, desc: str, caps: bool = False) -> str:
    title_cls = "edu-card-title edu-card-title--caps" if caps else "edu-card-title"
    return (
        '<div class="edu-card">'
        f'<div class="edu-card-head">{_tile(icon, "edu-card-ico")}<span class="edu-card-num">{num}</span></div>'
        f'<h3 class="{title_cls}">{title}</h3>'
        f'<p class="edu-card-desc">{desc}</p>'
        '</div>'
    )


EDU_CSS = """
<style>
/* ======================================================================
   Breast Health Education Center -- page-scoped redesign.
   Scoped to the page shell (.st-key-edu_shell) and page-specific .edu-*
   classes, so other pages and sections are untouched.
   ====================================================================== */
/* Public page: no Streamlit sidebar or collapsed control. */
section[data-testid="stSidebar"] { display: none !important; }
div[data-testid="stSidebarCollapsedControl"] { display: none !important; }

/* Content sits 10px below the fixed header at every breakpoint. Cancel the
   zero-height setup blocks' flex gaps on this page only. */
.stApp .block-container:has(.st-key-edu_shell) { padding-top: 98px !important; }
.stApp [data-testid="stMainBlockContainer"] > div:has(.st-key-edu_shell) { gap: 0 !important; }
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"] .st-key-edu_shell) > *,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] div.st-key-edu_shell) > div.stElementContainer.element-container,
div.stApp [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(> div[data-testid="stLayoutWrapper"] div.st-key-edu_shell) > div[data-testid="stLayoutWrapper"] {
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
@media (max-width: 1024px) {
  .stApp .block-container:has(.st-key-edu_shell) { padding-top: 70px !important; }
}

.stApp .st-key-edu_shell {
  max-width: 1120px;
  width: 100%;
  margin: 0 auto;
  gap: 14px !important;
}
.stApp .st-key-edu_shell [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

/* ----------------------------------------------------------- Shared bits */
.stApp .st-key-edu_shell .edu-ico { display: inline-grid; place-items: center; line-height: 0; flex-shrink: 0; }
.stApp .st-key-edu_shell .edu-ico svg { display: block; width: 100%; height: 100%; }
.stApp .st-key-edu_shell .edu-tile {
  display: inline-grid; place-items: center; flex-shrink: 0; line-height: 0;
  --tile: 34px; --ico: 17px; --radius: 10px;
  width: var(--tile); height: var(--tile); border-radius: var(--radius);
  background: linear-gradient(135deg, rgba(246,166,193,.20), rgba(201,87,139,.14));
  border: 1px solid rgba(246,166,193,.24);
  color: #f6a6c1;
}
.stApp .st-key-edu_shell .edu-tile svg { display: block; width: var(--ico); height: var(--ico); }
.stApp .st-key-edu_shell .edu-kicker-ico { --tile: 26px; --ico: 14px; --radius: 8px; }
.stApp .st-key-edu_shell .edu-sec-ico { --tile: 44px; --ico: 21px; --radius: 13px; }
.stApp .st-key-edu_shell .edu-index-ico { --tile: 28px; --ico: 14px; --radius: 9px; }
.stApp .st-key-edu_shell .edu-sym-ico,
.stApp .st-key-edu_shell .edu-card-ico,
.stApp .st-key-edu_shell .edu-callout-ico,
.stApp .st-key-edu_shell .edu-panel-ico { --tile: 34px; --ico: 17px; --radius: 10px; }
.stApp .st-key-edu_shell .edu-tier-ico { --tile: 38px; --ico: 19px; --radius: 11px; }

/* ------------------------------------------------------------------ Hero */
.stApp .st-key-edu_shell .edu-hero {
  display: grid; grid-template-columns: minmax(0, 1.06fr) minmax(0, .94fr);
  gap: 28px; align-items: center; padding: 2px 2px 4px;
}
.stApp .st-key-edu_shell .edu-hero-copy { min-width: 0; }
.stApp .st-key-edu_shell .edu-kicker {
  display: inline-flex; align-items: center; gap: 9px; margin-bottom: 12px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; color: #f3a9c8;
}
.stApp .st-key-edu_shell .edu-h1 {
  margin: 0; font-family: var(--font-display); font-weight: 400;
  font-size: clamp(2.25rem, 3.9vw, 3.15rem); line-height: 1.04; letter-spacing: -.01em;
  color: hsl(var(--text)) !important;
}
.stApp .st-key-edu_shell .edu-h1 em,
.stApp .st-key-edu_shell .edu-sec-title em {
  font-style: italic;
  background: linear-gradient(90deg, #F6A6C1 0%, #E875A5 55%, #C9578B 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: #e875a5 !important;
}
.stApp .st-key-edu_shell p.edu-lead {
  margin: 14px 0 0; max-width: 560px; font-size: 14px; line-height: 1.68; color: hsl(var(--muted)) !important;
}
.stApp .st-key-edu_shell .edu-hero-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.stApp .st-key-edu_shell .edu-meta {
  display: inline-flex; align-items: baseline; gap: 6px; padding: 6px 12px; border-radius: 999px;
  border: 1px solid hsl(var(--stroke)); background: hsl(var(--surface) / .55);
  font-size: 11.5px; color: hsl(var(--muted)); white-space: nowrap;
}
.stApp .st-key-edu_shell .edu-meta strong { font-size: 13px; font-weight: 700; color: #f3a9c8; }

/* "On this page" quick-nav card */
.stApp .st-key-edu_shell .edu-index {
  min-width: 0; padding: 14px 14px 12px; border-radius: 20px;
  background: linear-gradient(165deg, hsl(var(--surface) / .96), hsl(var(--surface) / .60));
  border: 1px solid hsl(var(--stroke));
  box-shadow: 0 16px 38px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.035);
}
.stApp .st-key-edu_shell .edu-index-head { display: flex; align-items: center; justify-content: space-between; padding: 2px 6px 9px; }
.stApp .st-key-edu_shell .edu-index-title {
  font-size: 10.5px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; color: hsl(var(--muted));
}
.stApp .st-key-edu_shell .edu-index-count {
  font-size: 10px; font-weight: 600; letter-spacing: .04em; color: #f3a9c8;
  padding: 2px 8px; border-radius: 999px; background: rgba(232,117,165,.12); border: 1px solid rgba(232,117,165,.18);
}
.stApp .st-key-edu_shell .edu-index-list { display: flex; flex-direction: column; gap: 2px; }
.stApp .st-key-edu_shell a.edu-index-item {
  display: flex; align-items: center; gap: 11px; padding: 7px 8px; border-radius: 11px;
  text-decoration: none !important; color: hsl(var(--text)) !important;
  font-size: 13px; font-weight: 500; line-height: 1.25; transition: background .18s ease;
}
.stApp .st-key-edu_shell a.edu-index-item:hover { background: hsl(var(--stroke) / .6); }
.stApp .st-key-edu_shell a.edu-index-item .edu-index-label { flex: 1; min-width: 0; }
.stApp .st-key-edu_shell .edu-index-arrow {
  width: 15px; height: 15px; color: hsl(var(--muted)); transition: transform .18s ease, color .18s ease;
}
.stApp .st-key-edu_shell a.edu-index-item:hover .edu-index-arrow { color: #f3a9c8; transform: translateX(2px); }

/* --------------------------------------------------------- Section cards */
.stApp .st-key-edu_shell .edu-section,
.stApp .st-key-edu_shell .st-key-edu_faq {
  position: relative;
  padding: 24px 26px 26px !important;
  border-radius: 22px;
  border: 1px solid hsl(var(--stroke));
  background: linear-gradient(180deg, hsl(var(--surface) / .92), hsl(var(--surface) / .64));
  box-shadow: 0 14px 34px rgba(0,0,0,.16), inset 0 1px 0 rgba(255,255,255,.03);
  scroll-margin-top: 104px;
}
.stApp .st-key-edu_shell .edu-section::before {
  content: ''; position: absolute; inset: 0 0 auto 0; height: 1px; pointer-events: none;
  background: linear-gradient(90deg, rgba(246,166,193,.35), rgba(246,166,193,0) 55%);
  border-radius: 22px 22px 0 0;
}
.stApp .st-key-edu_shell .edu-sec-head { margin-bottom: 18px; }
.stApp .st-key-edu_shell .edu-sec-head-row { display: flex; align-items: center; gap: 14px; }
.stApp .st-key-edu_shell .edu-sec-titles { min-width: 0; }
.stApp .st-key-edu_shell .edu-sec-kicker {
  display: flex; align-items: center; gap: 8px; margin-bottom: 5px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; color: #f3a9c8;
}
.stApp .st-key-edu_shell .edu-sec-num {
  display: inline-grid; place-items: center; padding: 2px 6px; border-radius: 999px;
  font-size: 9.5px; font-weight: 700; letter-spacing: .08em; line-height: 1;
  background: rgba(232,117,165,.14); border: 1px solid rgba(232,117,165,.20); color: #f3a9c8;
}
.stApp .st-key-edu_shell .edu-sec-title {
  margin: 0; font-family: var(--font-display); font-weight: 400;
  font-size: clamp(1.7rem, 2.6vw, 2.2rem); line-height: 1.08; letter-spacing: -.005em;
  color: hsl(var(--text)) !important;
}
.stApp .st-key-edu_shell p.edu-sec-sub {
  margin: 12px 0 0; max-width: 780px; font-size: 13.5px; line-height: 1.66; color: hsl(var(--muted)) !important;
}
.stApp .st-key-edu_shell .edu-subhead {
  display: flex; align-items: center; gap: 9px; margin: 22px 0 12px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; color: #f3a9c8;
}
.stApp .st-key-edu_shell .edu-subhead-ico { width: 14px; height: 14px; color: #f3a9c8; }
.stApp .st-key-edu_shell .edu-subhead::after {
  content: ''; flex: 1; height: 1px; margin-left: 4px;
  background: linear-gradient(90deg, rgba(246,166,193,.26), rgba(246,166,193,0));
}
.stApp .st-key-edu_shell p.edu-disclaimer {
  display: flex; align-items: flex-start; gap: 8px; margin: 14px 0 0;
  font-size: 11.5px; line-height: 1.6; color: hsl(var(--muted)) !important;
}
.stApp .st-key-edu_shell .edu-disclaimer-ico { width: 14px; height: 14px; margin-top: 2px; opacity: .85; }

/* --------------------------------------------------------- Warning signs */
.stApp .st-key-edu_shell .edu-sym-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-sym-card {
  display: flex; flex-direction: column; align-items: flex-start; min-width: 0;
  padding: 15px 15px 16px; border-radius: 15px;
  background: linear-gradient(165deg, rgba(255,255,255,.035), rgba(255,255,255,.008)), hsl(var(--surface) / .8);
  border: 1px solid hsl(var(--stroke));
  transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
}
.stApp .st-key-edu_shell .edu-sym-card:hover {
  transform: translateY(-2px); border-color: rgba(246,166,193,.36); box-shadow: 0 12px 26px rgba(0,0,0,.26);
}
.stApp .st-key-edu_shell .edu-sym-ico { margin-bottom: 12px; }
.stApp .st-key-edu_shell .edu-sym-title {
  display: block; margin-bottom: 5px; font-size: 13px; font-weight: 600; line-height: 1.35; color: hsl(var(--text));
}
.stApp .st-key-edu_shell p.edu-sym-desc { margin: 0; font-size: 12.25px; line-height: 1.55; color: hsl(var(--muted)) !important; }
.stApp .st-key-edu_shell .edu-callout {
  display: flex; align-items: flex-start; gap: 13px; margin-top: 16px; padding: 14px 16px; border-radius: 15px;
  background: linear-gradient(120deg, rgba(232,117,165,.10), rgba(246,166,193,.035));
  border: 1px solid rgba(246,166,193,.22);
}
.stApp .st-key-edu_shell .edu-callout strong { display: block; margin-bottom: 3px; font-size: 13px; font-weight: 600; color: hsl(var(--text)); }
.stApp .st-key-edu_shell .edu-callout p { margin: 0; font-size: 12.5px; line-height: 1.62; color: hsl(var(--muted)) !important; }

/* --------------------------------------------- Screening & mammograms -- */
.stApp .st-key-edu_shell .edu-age-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-age-card {
  min-width: 0; padding: 16px 16px 17px; border-radius: 15px;
  background: linear-gradient(165deg, rgba(255,255,255,.035), rgba(255,255,255,.008)), hsl(var(--surface) / .8);
  border: 1px solid hsl(var(--stroke));
  transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
}
.stApp .st-key-edu_shell .edu-age-card:hover {
  transform: translateY(-2px); border-color: rgba(246,166,193,.36); box-shadow: 0 12px 26px rgba(0,0,0,.26);
}
.stApp .st-key-edu_shell .edu-age {
  display: inline-flex; align-items: center; justify-content: center; min-width: 68px;
  margin-bottom: 12px; padding: 5px 13px; border-radius: 11px;
  font-family: var(--font-display); font-style: italic; font-size: 26px; line-height: 1.1; color: #f6a6c1;
  background: rgba(246,166,193,.10); border: 1px solid rgba(246,166,193,.24);
}
.stApp .st-key-edu_shell .edu-age-body h3 { margin: 0 0 6px; font-size: 13.5px; font-weight: 600; line-height: 1.4; color: hsl(var(--text)); }
.stApp .st-key-edu_shell .edu-age-body p { margin: 0; font-size: 12.5px; line-height: 1.62; color: hsl(var(--muted)) !important; }

.stApp .st-key-edu_shell .edu-steps { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-steps--5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.stApp .st-key-edu_shell .edu-step {
  min-width: 0; padding: 15px 15px 16px; border-radius: 15px;
  background: rgba(255,255,255,.022); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-step-num {
  display: inline-grid; place-items: center; width: 32px; height: 32px; margin-bottom: 11px; border-radius: 10px;
  font-size: 11px; font-weight: 700; letter-spacing: .04em; color: #1a0a12;
  background: linear-gradient(135deg, #F6A6C1, #C9578B); box-shadow: 0 6px 14px rgba(201,87,139,.28);
}
.stApp .st-key-edu_shell .edu-step-title {
  display: block; margin-bottom: 5px; font-size: 13px; font-weight: 600; line-height: 1.4; color: hsl(var(--text));
}
.stApp .st-key-edu_shell p.edu-step-desc { margin: 0; font-size: 12.25px; line-height: 1.56; color: hsl(var(--muted)) !important; }

.stApp .st-key-edu_shell .edu-note {
  display: flex; align-items: flex-start; gap: 11px; margin-top: 16px; padding: 13px 15px; border-radius: 14px;
  background: rgba(255,255,255,.022); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-note p { margin: 0; font-size: 12.5px; line-height: 1.66; color: hsl(var(--muted)) !important; }
.stApp .st-key-edu_shell .edu-note strong { color: hsl(var(--text)); font-weight: 600; }
.stApp .st-key-edu_shell .edu-note-ico { width: 17px; height: 17px; margin-top: 1px; color: #f3a9c8; }

.stApp .st-key-edu_shell .edu-panel {
  margin-top: 16px; padding: 18px; border-radius: 17px;
  background: rgba(255,255,255,.024); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-panel-head { display: flex; align-items: flex-start; gap: 13px; margin-bottom: 14px; }
.stApp .st-key-edu_shell .edu-panel-head h3 { margin: 0 0 5px; font-size: 14px; font-weight: 600; line-height: 1.4; color: hsl(var(--text)); }
.stApp .st-key-edu_shell p.edu-panel-intro { margin: 0; font-size: 12.5px; line-height: 1.6; color: hsl(var(--muted)) !important; }
.stApp .st-key-edu_shell .edu-density-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.stApp .st-key-edu_shell .edu-density {
  display: flex; align-items: flex-start; gap: 11px; min-width: 0; padding: 11px 12px; border-radius: 12px;
  background: hsl(var(--surface) / .62); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-density-letter {
  display: inline-grid; place-items: center; flex-shrink: 0; width: 30px; height: 30px; border-radius: 9px;
  font-family: var(--font-display); font-style: italic; font-size: 19px; line-height: 1;
  color: #f6a6c1; background: rgba(246,166,193,.10); border: 1px solid rgba(246,166,193,.24);
}
.stApp .st-key-edu_shell .edu-density-body strong { display: block; margin-bottom: 2px; font-size: 12.5px; font-weight: 600; color: hsl(var(--text)); }
.stApp .st-key-edu_shell .edu-density-body span { display: block; font-size: 12px; line-height: 1.5; color: hsl(var(--muted)); }

/* --------------------------------------------------- Risk factors & myths */
.stApp .st-key-edu_shell .edu-tier-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-tier-card {
  min-width: 0; padding: 16px 18px 17px; border-radius: 15px;
  background: rgba(255,255,255,.024); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-tier-head { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.stApp .st-key-edu_shell .edu-tier-head h3 { margin: 0; font-size: 14.5px; font-weight: 600; line-height: 1.3; color: hsl(var(--text)); }
.stApp .st-key-edu_shell .edu-tier-card p { margin: 0; font-size: 12.5px; line-height: 1.64; color: hsl(var(--muted)) !important; }
.stApp .st-key-edu_shell .edu-tier-card--avg .edu-tier-ico {
  background: linear-gradient(135deg, rgba(88,214,141,.20), rgba(88,214,141,.07));
  border-color: rgba(88,214,141,.28); color: #6fdba3;
}
.stApp .st-key-edu_shell .edu-tier-card--high .edu-tier-ico {
  background: linear-gradient(135deg, rgba(246,166,193,.22), rgba(232,117,165,.12));
  border-color: rgba(246,166,193,.30); color: #f6a6c1;
}

.stApp .st-key-edu_shell .edu-cards-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-cards-grid--2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.stApp .st-key-edu_shell .edu-cards-grid--treat { grid-template-columns: repeat(6, minmax(0, 1fr)); }
.stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card { grid-column: span 2; }
.stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card:nth-child(n+4) { grid-column: span 3; }
.stApp .st-key-edu_shell .edu-card {
  min-width: 0; padding: 16px 16px 17px; border-radius: 15px;
  background: linear-gradient(165deg, rgba(255,255,255,.035), rgba(255,255,255,.008)), hsl(var(--surface) / .8);
  border: 1px solid hsl(var(--stroke));
  transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
}
.stApp .st-key-edu_shell .edu-card:hover {
  transform: translateY(-2px); border-color: rgba(246,166,193,.36); box-shadow: 0 12px 26px rgba(0,0,0,.26);
}
.stApp .st-key-edu_shell .edu-card-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 11px; }
.stApp .st-key-edu_shell .edu-card-num {
  font-family: var(--font-display); font-style: italic; font-size: 22px; line-height: 1; color: rgba(246,166,193,.55);
}
.stApp .st-key-edu_shell .edu-card-title {
  display: block; margin: 0 0 6px; font-size: 13.5px; font-weight: 600; line-height: 1.4; color: hsl(var(--text));
}
.stApp .st-key-edu_shell .edu-card-title--caps { font-size: 11.5px; letter-spacing: .09em; }
.stApp .st-key-edu_shell p.edu-card-desc { margin: 0; font-size: 12.5px; line-height: 1.62; color: hsl(var(--muted)) !important; }

.stApp .st-key-edu_shell .edu-myth-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-myth-card {
  min-width: 0; border-radius: 15px; overflow: hidden;
  border: 1px solid hsl(var(--stroke)); background: rgba(255,255,255,.02);
}
.stApp .st-key-edu_shell .edu-mf { padding: 13px 16px 14px; }
.stApp .st-key-edu_shell .edu-mf--myth {
  background: linear-gradient(120deg, rgba(232,117,165,.08), rgba(232,117,165,.015));
  border-bottom: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-mf--fact { background: linear-gradient(120deg, rgba(88,214,141,.055), rgba(88,214,141,.008)); }
.stApp .st-key-edu_shell .edu-mf-tag {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px 3px 8px; border-radius: 999px; line-height: 1.2;
  font-size: 9.5px; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;
}
.stApp .st-key-edu_shell .edu-mf-tag svg { width: 11px; height: 11px; }
.stApp .st-key-edu_shell .edu-mf--myth .edu-mf-tag { background: rgba(232,117,165,.16); color: #f0a9c6; }
.stApp .st-key-edu_shell .edu-mf--fact .edu-mf-tag { background: rgba(88,214,141,.14); color: #6fdba3; }
.stApp .st-key-edu_shell .edu-mf p.edu-mf-text { margin: 8px 0 0; }
.stApp .st-key-edu_shell .edu-mf--myth p.edu-mf-text { font-size: 13px; font-style: italic; line-height: 1.52; color: hsl(var(--text)) !important; }
.stApp .st-key-edu_shell .edu-mf--fact p.edu-mf-text { font-size: 12.5px; line-height: 1.62; color: hsl(var(--muted)) !important; }

/* ------------------------------------------------ Diagnosis & staging -- */
.stApp .st-key-edu_shell .edu-stage-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.stApp .st-key-edu_shell .edu-stage-card {
  min-width: 0; padding: 14px 14px 15px; border-radius: 15px;
  background: rgba(255,255,255,.024); border: 1px solid hsl(var(--stroke));
}
.stApp .st-key-edu_shell .edu-stage-top { display: flex; align-items: center; gap: 9px; margin-bottom: 9px; }
.stApp .st-key-edu_shell .edu-stage-num {
  display: inline-grid; place-items: center; flex-shrink: 0; width: 34px; height: 34px; border-radius: 10px;
  font-family: var(--font-display); font-style: italic; font-size: 22px; line-height: 1; color: #f6a6c1;
  background: rgba(246,166,193,.10); border: 1px solid rgba(246,166,193,.24);
}
.stApp .st-key-edu_shell .edu-stage-top h3 { margin: 0; font-size: 13px; font-weight: 600; line-height: 1.3; color: hsl(var(--text)); }
.stApp .st-key-edu_shell .edu-stage-card p { margin: 0; font-size: 12px; line-height: 1.56; color: hsl(var(--muted)) !important; }

/* ------------------------------------------------------------------ FAQs */
.stApp .st-key-edu_shell #faqs { scroll-margin-top: 122px; }
.stApp .st-key-edu_shell .st-key-edu_faq { gap: 10px !important; }
.stApp .st-key-edu_shell .st-key-edu_faq .edu-sec-head { margin-bottom: 2px; }
.stApp .st-key-edu_shell .st-key-edu_faq div[data-testid="stHorizontalBlock"] { gap: 10px !important; align-items: flex-start !important; }
.stApp .st-key-edu_shell .st-key-edu_faq div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] { gap: 8px !important; }
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] {
  background: rgba(255,255,255,.026) !important; border: 1px solid hsl(var(--stroke)) !important;
  border-radius: 13px !important; overflow: hidden; transition: border-color .18s ease, background .18s ease;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"]:hover {
  border-color: rgba(246,166,193,.36) !important; background: rgba(255,255,255,.045) !important;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] details {
  border: none !important; border-radius: 13px !important; background: transparent !important;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] summary {
  display: flex !important; align-items: center !important; gap: 9px !important;
  padding: 11px 13px !important; min-height: 42px; cursor: pointer;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] summary p {
  margin: 0 !important; font-size: 12.75px !important; font-weight: 500 !important; line-height: 1.4 !important;
  color: hsl(var(--text)) !important;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
  color: #f3a9c8 !important; font-size: 18px !important; transition: transform .2s ease;
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] details[open] summary [data-testid="stIconMaterial"] {
  transform: rotate(90deg);
}
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpanderDetails"] { padding: 0 13px 12px 13px !important; }
.stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpanderDetails"] p.edu-faq-answer {
  margin: 0 !important; padding: 10px 2px 0 !important; border-top: 1px dashed hsl(var(--stroke));
  font-size: 12.5px !important; line-height: 1.66 !important; color: hsl(var(--muted)) !important;
}

/* ------------------------------------------------------------ Responsive */
@media (max-width: 1024px) {
  .stApp .st-key-edu_shell .edu-sym-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stApp .st-key-edu_shell .edu-steps,
  .stApp .st-key-edu_shell .edu-steps--5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stApp .st-key-edu_shell .edu-steps--5 > .edu-step:last-child:nth-child(odd) { grid-column: 1 / -1; }
  .stApp .st-key-edu_shell .edu-stage-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  .stApp .st-key-edu_shell .edu-hero { grid-template-columns: minmax(0, 1fr); gap: 18px; padding: 0; }
  .stApp .st-key-edu_shell .edu-index { padding: 12px; border-radius: 18px; }
  .stApp .st-key-edu_shell .edu-index-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 6px; }
  .stApp .st-key-edu_shell a.edu-index-item { padding: 7px 8px; gap: 8px; font-size: 12px; }
  .stApp .st-key-edu_shell .edu-index-ico { --tile: 25px; --ico: 13px; --radius: 8px; }
  .stApp .st-key-edu_shell .edu-age-grid { grid-template-columns: 1fr; gap: 10px; }
  .stApp .st-key-edu_shell .edu-age-card {
    display: grid; grid-template-columns: auto minmax(0, 1fr); align-items: center; column-gap: 14px; padding: 13px 14px;
  }
  .stApp .st-key-edu_shell .edu-age { margin: 0; min-width: 78px; padding: 6px 12px; font-size: 23px; }
  .stApp .st-key-edu_shell .edu-cards-grid--treat { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card,
  .stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card:nth-child(n+4) { grid-column: auto; }
  .stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card:last-child:nth-child(odd) { grid-column: 1 / -1; }
  .stApp .st-key-edu_shell .edu-cards-grid--life { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 820px) {
  .stApp .st-key-edu_shell .edu-tier-grid,
  .stApp .st-key-edu_shell .edu-myth-grid { grid-template-columns: 1fr; }
}
@media (max-width: 700px) {
  .stApp .st-key-edu_shell .edu-cards-grid--2,
  .stApp .st-key-edu_shell .edu-cards-grid--3 { grid-template-columns: 1fr; }
  .stApp .st-key-edu_shell .edu-density-grid { grid-template-columns: 1fr; }
  .stApp .st-key-edu_shell .edu-stage-grid { grid-template-columns: 1fr; gap: 8px; }
  .stApp .st-key-edu_shell .edu-stage-card {
    display: grid; grid-template-columns: 32px minmax(0, 1fr); column-gap: 11px; row-gap: 2px; align-items: center;
    padding: 11px 12px; border-radius: 13px;
  }
  .stApp .st-key-edu_shell .edu-stage-top { display: contents; }
  .stApp .st-key-edu_shell .edu-stage-num { grid-column: 1; grid-row: 1 / 3; width: 30px; height: 30px; font-size: 19px; border-radius: 9px; }
  .stApp .st-key-edu_shell .edu-stage-top h3 { grid-column: 2; grid-row: 1; font-size: 12.5px; }
  .stApp .st-key-edu_shell .edu-stage-card p { grid-column: 2; grid-row: 2; font-size: 11.5px; line-height: 1.5; }
}
@media (max-width: 640px) {
  .stApp .st-key-edu_shell { gap: 12px !important; }
  .stApp .st-key-edu_shell .edu-hero { gap: 16px; }
  .stApp .st-key-edu_shell .edu-kicker { margin-bottom: 10px; }
  .stApp .st-key-edu_shell .edu-h1 { font-size: clamp(2.05rem, 10vw, 2.5rem); }
  .stApp .st-key-edu_shell p.edu-lead { margin-top: 12px; font-size: 13px; line-height: 1.62; }
  .stApp .st-key-edu_shell .edu-hero-meta { margin-top: 14px; gap: 6px; }
  .stApp .st-key-edu_shell .edu-meta { padding: 5px 10px; font-size: 10.5px; }
  .stApp .st-key-edu_shell .edu-meta strong { font-size: 12px; }
  .stApp .st-key-edu_shell .edu-index { border-radius: 16px; padding: 10px 10px 8px; }
  .stApp .st-key-edu_shell .edu-index-arrow { display: none; }
  .stApp .st-key-edu_shell a.edu-index-item { font-size: 11.5px; padding: 7px 6px; gap: 7px; }

  .stApp .st-key-edu_shell .edu-section,
  .stApp .st-key-edu_shell .st-key-edu_faq {
    padding: 18px 15px 19px !important; border-radius: 18px; scroll-margin-top: 76px;
  }
  .stApp .st-key-edu_shell .edu-sec-head { margin-bottom: 14px; }
  .stApp .st-key-edu_shell .edu-sec-head-row { gap: 11px; align-items: flex-start; }
  .stApp .st-key-edu_shell .edu-sec-ico { --tile: 38px; --ico: 18px; --radius: 11px; }
  .stApp .st-key-edu_shell .edu-sec-title { font-size: 1.62rem; }
  .stApp .st-key-edu_shell p.edu-sec-sub { margin-top: 10px; font-size: 12.5px; line-height: 1.6; }
  .stApp .st-key-edu_shell .edu-subhead { margin: 18px 0 10px; font-size: 10px; }

  .stApp .st-key-edu_shell .edu-sym-grid { gap: 9px; }
  .stApp .st-key-edu_shell .edu-sym-card { padding: 12px 12px 13px; border-radius: 13px; }
  .stApp .st-key-edu_shell .edu-sym-ico { --tile: 29px; --ico: 15px; --radius: 9px; margin-bottom: 9px; }
  .stApp .st-key-edu_shell .edu-sym-title { font-size: 12px; margin-bottom: 4px; }
  .stApp .st-key-edu_shell p.edu-sym-desc { font-size: 11px; line-height: 1.5; }
  .stApp .st-key-edu_shell .edu-callout { padding: 12px 13px; gap: 10px; border-radius: 13px; margin-top: 12px; }
  .stApp .st-key-edu_shell .edu-callout-ico { --tile: 30px; --ico: 15px; --radius: 9px; }
  .stApp .st-key-edu_shell .edu-callout strong { font-size: 12.5px; }
  .stApp .st-key-edu_shell .edu-callout p { font-size: 11.75px; line-height: 1.58; }

  .stApp .st-key-edu_shell .edu-age-card { column-gap: 11px; padding: 12px; border-radius: 13px; }
  .stApp .st-key-edu_shell .edu-age { min-width: 68px; padding: 5px 9px; font-size: 21px; border-radius: 10px; }
  .stApp .st-key-edu_shell .edu-age-body h3 { font-size: 12.5px; margin-bottom: 3px; }
  .stApp .st-key-edu_shell .edu-age-body p { font-size: 11.75px; line-height: 1.55; }

  .stApp .st-key-edu_shell .edu-steps,
  .stApp .st-key-edu_shell .edu-steps--5 { grid-template-columns: 1fr !important; gap: 8px; }
  .stApp .st-key-edu_shell .edu-steps > .edu-step {
    display: grid; grid-template-columns: 30px minmax(0, 1fr); column-gap: 11px; row-gap: 2px; align-items: center;
    padding: 11px 12px; border-radius: 13px;
  }
  .stApp .st-key-edu_shell .edu-step-num { grid-column: 1; grid-row: 1 / 3; margin: 0; width: 30px; height: 30px; border-radius: 9px; font-size: 10.5px; }
  .stApp .st-key-edu_shell .edu-step-title { grid-column: 2; grid-row: 1; margin: 0; font-size: 12.5px; }
  .stApp .st-key-edu_shell p.edu-step-desc { grid-column: 2; grid-row: 2; font-size: 11.5px; line-height: 1.5; }

  .stApp .st-key-edu_shell .edu-note { padding: 11px 12px; gap: 9px; border-radius: 12px; margin-top: 12px; }
  .stApp .st-key-edu_shell .edu-note p { font-size: 11.75px; line-height: 1.6; }
  .stApp .st-key-edu_shell .edu-panel { padding: 13px 12px; border-radius: 14px; margin-top: 12px; }
  .stApp .st-key-edu_shell .edu-panel-head { gap: 10px; margin-bottom: 11px; }
  .stApp .st-key-edu_shell .edu-panel-ico { --tile: 30px; --ico: 15px; --radius: 9px; }
  .stApp .st-key-edu_shell .edu-panel-head h3 { font-size: 13px; }
  .stApp .st-key-edu_shell p.edu-panel-intro { font-size: 11.75px; line-height: 1.55; }
  .stApp .st-key-edu_shell .edu-density-grid { gap: 7px; }
  .stApp .st-key-edu_shell .edu-density { padding: 9px 10px; gap: 9px; border-radius: 11px; }
  .stApp .st-key-edu_shell .edu-density-letter { width: 26px; height: 26px; font-size: 17px; border-radius: 8px; }
  .stApp .st-key-edu_shell .edu-density-body strong { font-size: 12px; }
  .stApp .st-key-edu_shell .edu-density-body span { font-size: 11.5px; }

  .stApp .st-key-edu_shell .edu-tier-grid { gap: 9px; }
  .stApp .st-key-edu_shell .edu-tier-card { padding: 12px 13px 13px; border-radius: 13px; }
  .stApp .st-key-edu_shell .edu-tier-head { gap: 10px; margin-bottom: 8px; }
  .stApp .st-key-edu_shell .edu-tier-ico { --tile: 32px; --ico: 16px; --radius: 9px; }
  .stApp .st-key-edu_shell .edu-tier-head h3 { font-size: 13.5px; }
  .stApp .st-key-edu_shell .edu-tier-card p { font-size: 11.75px; line-height: 1.58; }

  .stApp .st-key-edu_shell .edu-cards-grid,
  .stApp .st-key-edu_shell .edu-cards-grid--2,
  .stApp .st-key-edu_shell .edu-cards-grid--3,
  .stApp .st-key-edu_shell .edu-cards-grid--treat { grid-template-columns: 1fr; gap: 9px; }
  .stApp .st-key-edu_shell .edu-cards-grid--treat > .edu-card:last-child:nth-child(odd) { grid-column: auto; }
  .stApp .st-key-edu_shell .edu-card { padding: 12px 13px 13px; border-radius: 13px; }
  .stApp .st-key-edu_shell .edu-card-head { margin-bottom: 9px; }
  .stApp .st-key-edu_shell .edu-card-title { font-size: 12.5px; margin-bottom: 4px; }
  .stApp .st-key-edu_shell .edu-card-title--caps { font-size: 10.5px; letter-spacing: .07em; }
  .stApp .st-key-edu_shell p.edu-card-desc { font-size: 11.75px; line-height: 1.55; }

  .stApp .st-key-edu_shell .edu-cards-grid--life { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .stApp .st-key-edu_shell .edu-cards-grid--life > .edu-card { padding: 11px 11px 12px; }
  .stApp .st-key-edu_shell .edu-cards-grid--life .edu-card-head { margin-bottom: 8px; }
  .stApp .st-key-edu_shell .edu-card-ico { --tile: 29px; --ico: 15px; --radius: 9px; }
  .stApp .st-key-edu_shell .edu-cards-grid--life .edu-card-num { font-size: 17px; }
  .stApp .st-key-edu_shell .edu-cards-grid--life .edu-card-title { font-size: 12px; }
  .stApp .st-key-edu_shell .edu-cards-grid--life p.edu-card-desc { font-size: 11px; line-height: 1.5; }

  .stApp .st-key-edu_shell .edu-myth-grid { gap: 9px; }
  .stApp .st-key-edu_shell .edu-myth-card { border-radius: 13px; }
  .stApp .st-key-edu_shell .edu-mf { padding: 11px 12px 12px; }
  .stApp .st-key-edu_shell .edu-mf--myth p.edu-mf-text { font-size: 12px; line-height: 1.5; }
  .stApp .st-key-edu_shell .edu-mf--fact p.edu-mf-text { font-size: 11.75px; line-height: 1.58; }
  .stApp .st-key-edu_shell p.edu-disclaimer { font-size: 10.75px; line-height: 1.55; margin-top: 12px; }

  .stApp .st-key-edu_shell #faqs { scroll-margin-top: 86px; }
  .stApp .st-key-edu_shell .st-key-edu_faq { gap: 9px !important; }
  .stApp .st-key-edu_shell .st-key-edu_faq div[data-testid="stHorizontalBlock"] { gap: 8px !important; }
  .stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] { border-radius: 12px !important; }
  .stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] summary { padding: 10px 11px !important; min-height: 40px; }
  .stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpander"] summary p { font-size: 12.25px !important; }
  .stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpanderDetails"] { padding: 0 11px 11px 11px !important; }
  .stApp .st-key-edu_shell .st-key-edu_faq [data-testid="stExpanderDetails"] p.edu-faq-answer { font-size: 12px !important; line-height: 1.6 !important; }
}
</style>
"""

st.markdown(CSS + EDU_CSS, unsafe_allow_html=True)
render_mobile_navbar("/Education")

# Shared fixed desktop header: logo top-left + the page's existing quick links.
edu_header_html = desktop_header_html(
    '<a class="btn btn-outline" href="/" target="_self" style="padding:9px 18px; font-size:12.5px;">Home</a>'
    '<a class="btn btn-primary" href="/Screening" target="_self" style="padding:9px 18px; font-size:12.5px;">Start Screening &rarr;</a>'
)

# ------------------------------------------------------------------ Intro
quick_links = [
    ("symptoms", "Warning Signs", "alert"),
    ("screening", "Screening &amp; Mammograms", "scan"),
    ("risk-factors", "Risk Factors &amp; Myths", "shield"),
    ("diagnosis", "Diagnosis &amp; Staging", "search"),
    ("treatment", "Treatment Options", "medkit"),
    ("lifestyle", "Healthy Lifestyle", "heart"),
    ("faqs", "FAQs", "faq"),
]

index_items_html = "".join(
    f'<a class="edu-index-item" href="#{anchor}">'
    f'{_tile(icon, "edu-index-ico")}'
    f'<span class="edu-index-label">{label}</span>'
    f'<span class="edu-ico edu-index-arrow" aria-hidden="true">{_edu_icon("chevron")}</span></a>'
    for anchor, label, icon in quick_links
)
hero_meta_html = (
    '<div class="edu-hero-meta">'
    f'<span class="edu-meta"><strong>{len(quick_links)}</strong> Topics</span>'
    f'<span class="edu-meta"><strong>{len(SYMPTOMS_ITEMS)}</strong> Warning signs</span>'
    f'<span class="edu-meta"><strong>{len(FAQ_ITEMS)}</strong> FAQs</span>'
    '</div>'
)
hero_html = f"""
<section class="edu-hero">
  <div class="edu-hero-copy">
    <div class="edu-kicker">{_tile("book", "edu-kicker-ico")}Patient Education</div>
    <h1 class="edu-h1">Breast Health<br><em>Education Center.</em></h1>
    <p class="edu-lead">
      Clinical-grade reference information on breast health -- warning signs, screening, risk
      stratification, the diagnostic pathway, staging, and treatment options -- written in plain
      language for patients.
    </p>
    {hero_meta_html}
  </div>
  <nav class="edu-index" aria-label="On this page">
    <div class="edu-index-head">
      <span class="edu-index-title">On this page</span>
      <span class="edu-index-count">{len(quick_links)} topics</span>
    </div>
    <div class="edu-index-list">{index_items_html}</div>
  </nav>
</section>
"""

# ------------------------------------------------------- Warning signs
symptoms_cards_html = "".join(
    f'<div class="edu-sym-card">{_tile(icon, "edu-sym-ico")}'
    f'<strong class="edu-sym-title">{name}</strong>'
    f'<p class="edu-sym-desc">{desc}</p></div>'
    for name, desc, icon in SYMPTOMS_ITEMS
)
symptoms_html = f"""
<section id="symptoms" class="edu-section">
  {_sec_head(
      "01", "alert", "Symptoms", "Know the warning <em>signs.</em>",
      "Breast cancer often has early physical signs. Recognizing them -- and knowing when to seek "
      "screening -- can support earlier diagnosis and better outcomes.",
  )}
  <div class="edu-sym-grid">{symptoms_cards_html}</div>
  <div class="edu-callout">
    {_tile("calendar", "edu-callout-ico")}
    <div>
      <strong>When to see a doctor</strong>
      <p>Make an appointment if you notice any of the signs above, especially if they are new,
      persistent for more than a couple of weeks, or don't go away on their own. None of these signs
      confirm breast cancer by itself -- many have other, non-cancerous causes -- but only a clinical
      evaluation can tell the difference.</p>
    </div>
  </div>
</section>
"""

# ------------------------------------------------- Screening & mammograms
guideline_cards_html = "".join(
    f'<div class="edu-age-card"><div class="edu-age">{age}</div>'
    f'<div class="edu-age-body"><h3>{title}</h3><p>{desc}</p></div></div>'
    for age, title, desc in SCREENING_GUIDELINES
)
screening_steps_html = "".join(_step(num, title, desc) for num, title, desc in SCREENING_STEPS)
density_rows_html = "".join(
    f'<div class="edu-density"><span class="edu-density-letter">{cat.split()[-1]}</span>'
    f'<div class="edu-density-body"><strong>{cat}</strong><span>{desc}</span></div></div>'
    for cat, desc in BREAST_DENSITY_CATEGORIES
)
screening_html = f"""
<section id="screening" class="edu-section">
  {_sec_head(
      "02", "scan", "Screening", "Mammograms &amp; when to <em>screen.</em>",
      "A mammogram is a low-dose X-ray of breast tissue used to detect changes before they can be felt. "
      "General age-based guidance is below -- your own screening schedule should be set with a clinician "
      "based on your personal and family history.",
  )}
  <div class="edu-age-grid">{guideline_cards_html}</div>
  {_subhead("calendar", "What to expect during a mammogram")}
  <div class="edu-steps edu-steps--4">{screening_steps_html}</div>
  <div class="edu-note">
    <span class="edu-ico edu-note-ico" aria-hidden="true">{_edu_icon("info")}</span>
    <p>Newer <strong>3D mammography (tomosynthesis)</strong> captures multiple angles for a clearer
    view, which can help in denser breast tissue. If your result mentions a
    <strong>BI-RADS</strong> category, that's a standardized scale radiologists use to summarize
    findings -- see the FAQ section below for what the numbers mean.</p>
  </div>
  <div class="edu-panel">
    <div class="edu-panel-head">
      {_tile("layers", "edu-panel-ico")}
      <div>
        <h3>Breast density (BI-RADS composition categories)</h3>
        <p class="edu-panel-intro">Your report may note a density category -- denser tissue can lower a
        mammogram's sensitivity, which is why your clinician may recommend supplemental imaging.</p>
      </div>
    </div>
    <div class="edu-density-grid">{density_rows_html}</div>
  </div>
</section>
"""

# ------------------------------------------------ Risk factors & myths
risk_tiers_html = "".join(
    f'<div class="edu-tier-card edu-tier-card--{"avg" if i == 0 else "high"}">'
    f'<div class="edu-tier-head">{_tile("shield" if i == 0 else "shield-alert", "edu-tier-ico")}'
    f'<h3>{title}</h3></div><p>{desc}</p></div>'
    for i, (title, desc) in enumerate(RISK_TIERS)
)
cause_icons = ["dna", "hormone", "scale"]
causes_html = "".join(
    _card(cause_icons[i % len(cause_icons)], num, title, desc, caps=True)
    for i, (num, title, desc) in enumerate(CAUSES_ITEMS)
)
myths_html = "".join(
    '<div class="edu-myth-card">'
    '<div class="edu-mf edu-mf--myth">'
    f'<span class="edu-mf-tag">{_edu_icon("myth")}Myth</span>'
    f'<p class="edu-mf-text">&ldquo;{myth}&rdquo;</p></div>'
    '<div class="edu-mf edu-mf--fact">'
    f'<span class="edu-mf-tag">{_edu_icon("check")}Fact</span>'
    f'<p class="edu-mf-text">{fact}</p></div>'
    '</div>'
    for myth, fact in MISCONCEPTIONS
)
risk_html = f"""
<section id="risk-factors" class="edu-section">
  {_sec_head(
      "03", "shield", "Risk &amp; Myths", "Understand your <em>risk.</em>",
      "There is no single cause of breast cancer -- researchers have instead identified several "
      "risk factors that raise the likelihood of it occurring. A clinician or genetic counselor can "
      "formally classify your individual risk tier.",
  )}
  <div class="edu-tier-grid">{risk_tiers_html}</div>
  {_subhead("layers", "Contributing risk factors")}
  <div class="edu-cards-grid edu-cards-grid--3">{causes_html}</div>
  {_subhead("myth", "Common misconceptions")}
  <div class="edu-myth-grid">{myths_html}</div>
  {_disclaimer(
      "General clinical background, not personalized medical advice. Consult a healthcare "
      "professional for your own risk assessment."
  )}
</section>
"""

# --------------------------------------------------- Diagnosis & staging
diagnostic_steps_html = "".join(_step(num, title, desc) for num, title, desc in DIAGNOSTIC_STEPS)
stages_html = "".join(
    f'<div class="edu-stage-card"><div class="edu-stage-top">'
    f'<span class="edu-stage-num">{num}</span><h3>{name}</h3></div>'
    f'<p>{desc}</p></div>'
    for num, name, desc in CANCER_STAGES
)
subtype_icons = ["hormone", "target", "shield-alert", "layers"]
subtypes_html = "".join(
    _card(subtype_icons[i % len(subtype_icons)], num, title, desc)
    for i, (num, title, desc) in enumerate(CANCER_SUBTYPES)
)
diagnosis_html = f"""
<section id="diagnosis" class="edu-section">
  {_sec_head(
      "04", "search", "Diagnosis", "From finding to <em>diagnosis.</em>",
      "A suspicious screening result goes through a structured diagnostic pathway before any "
      "treatment decision is made.",
  )}
  <div class="edu-steps edu-steps--5">{diagnostic_steps_html}</div>
  {_subhead("stages", "Stages, at a glance")}
  <div class="edu-stage-grid">{stages_html}</div>
  {_subhead("cells", "Common molecular subtypes")}
  <div class="edu-cards-grid edu-cards-grid--2">{subtypes_html}</div>
  {_disclaimer(
      "Staging and subtype are determined by a pathologist and oncology team from biopsy and "
      "imaging results -- this is a general reference, not an interpretation of any individual's results."
  )}
</section>
"""

# ------------------------------------------------------------- Treatment
treatment_icons = ["medkit", "radiation", "droplet", "hormone", "target"]
treatment_cards_html = "".join(
    _card(treatment_icons[i % len(treatment_icons)], num, title, desc)
    for i, (num, title, desc) in enumerate(TREATMENT_OPTIONS)
)
treatment_html = f"""
<section id="treatment" class="edu-section">
  {_sec_head(
      "05", "medkit", "Treatment", "Treatment <em>options.</em>",
      "Most breast cancer treatment combines two or more of the approaches below, tailored by a "
      "multidisciplinary oncology team to the cancer's stage and subtype.",
  )}
  <div class="edu-cards-grid edu-cards-grid--treat">{treatment_cards_html}</div>
</section>
"""

# ------------------------------------------------------------- Lifestyle
lifestyle_icons = ["scale", "pulse", "glass", "nosmoke", "leaf", "eye"]
lifestyle_cards_html = "".join(
    _card(lifestyle_icons[i % len(lifestyle_icons)], num, title, desc)
    for i, (num, title, desc) in enumerate(LIFESTYLE_TIPS)
)
lifestyle_html = f"""
<section id="lifestyle" class="edu-section">
  {_sec_head(
      "06", "heart", "Prevention", "Healthy habits, lower <em>risk.</em>",
      "No habit can guarantee prevention, but these well-established, general lifestyle factors are "
      "consistently associated with lower breast cancer risk.",
  )}
  <div class="edu-cards-grid edu-cards-grid--3 edu-cards-grid--life">{lifestyle_cards_html}</div>
</section>
"""

# ------------------------------------------------------------------ FAQs
faq_head_html = f"""
<div id="faqs" class="edu-faq-anchor"></div>
{_sec_head(
    "07", "faq", "FAQs", "Diagnosis &amp; treatment <em>questions.</em>",
    "Straightforward answers to common questions patients ask after a screening or an abnormal result.",
)}
"""

footer_html = """
    <footer class="site-footer">
      <div class="footer-top">
        <div>
          <div class="footer-logo">OncoSense</div>
          <p class="footer-desc">AI-powered mammogram analysis and breast health education for research
          and learning purposes.</p>
        </div>
        <div class="footer-links">
          <a href="/" target="_self">Home</a>
          <a href="#symptoms">Warning Signs</a>
          <a href="#screening">Screening</a>
          <a href="#diagnosis">Diagnosis</a>
          <a href="#treatment">Treatment</a>
          <a href="#faqs">FAQs</a>
          <a href="/Screening" target="_self">Start Screening</a>
        </div>
      </div>
      <div class="footer-bottom">
        <strong>Educational research demo</strong> &bull; Not for clinical use &bull; Not a substitute
        for professional medical advice, diagnosis, or treatment.
      </div>
    </footer>
    """

# ------------------------------------------------------------------ Render
with st.container(key="edu_shell"):
    st.markdown(edu_header_html, unsafe_allow_html=True)
    st.markdown(hero_html, unsafe_allow_html=True)
    st.markdown(symptoms_html, unsafe_allow_html=True)
    st.markdown(screening_html, unsafe_allow_html=True)
    st.markdown(risk_html, unsafe_allow_html=True)
    st.markdown(diagnosis_html, unsafe_allow_html=True)
    st.markdown(treatment_html, unsafe_allow_html=True)
    st.markdown(lifestyle_html, unsafe_allow_html=True)

    with st.container(key="edu_faq"):
        st.markdown(faq_head_html, unsafe_allow_html=True)
        faq_left, faq_right = st.columns(2)
        # Split in half (not alternating) so the original order is preserved
        # when the two columns stack on narrow screens.
        faq_mid = (len(FAQ_ITEMS) + 1) // 2
        for faq_col, faq_chunk in ((faq_left, FAQ_ITEMS[:faq_mid]), (faq_right, FAQ_ITEMS[faq_mid:])):
            with faq_col:
                for question, answer in faq_chunk:
                    with st.expander(question):
                        st.markdown(f'<p class="edu-faq-answer">{answer}</p>', unsafe_allow_html=True)

st.markdown(footer_html, unsafe_allow_html=True)
render_floating_ai_widget()
