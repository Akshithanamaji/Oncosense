"""OncoSense -- patient screening history.

Every completed analysis on the Screening page (pages/Screening.py) is
logged here. The list stays deliberately compact: each record is a single
row with the patient's name on the left and three icon actions (download
image, download report, delete) on the right. This page is the clinician's
record of past screenings, reachable at /History.
"""
import html as _html
import sys
import time
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_logo_favicon = _ROOT / "assets" / "logo.png"
st.set_page_config(
    page_title="OncoSense -- Patient History",
    page_icon=str(_logo_favicon) if _logo_favicon.exists() else "\U0001FA7B",
    layout="wide",
)

sys.path.insert(0, str(_ROOT))

from oncosense_common import (  # noqa: E402
    CSS,
    REPORTS_DIR,
    clear_login_cookie,
    desktop_header_html,
    delete_screening_history_row,
    get_browser_cookies,
    install_page_router,
    logo_img_tag,
    read_screening_history,
    render_floating_ai_widget,
    restore_login_from_cookies,
)

install_page_router("/History")

HISTORY_PAGE_CSS = """
<style>
/* ------------------------------------------------ Compact history rows */
/* One slim row per screening record: patient name on the left, three icon
   buttons on the right. Nothing else is rendered in the record list. */
.stApp .st-key-history_list {
  display: flex;
  flex-direction: column;
  gap: 8px !important;
  width: 100%;
  max-width: 980px;
  margin: 0 auto;
  /* Extra room below the last row so it can scroll clear of the floating
     AI button on narrow/laptop widths and the hidden mobile footer. */
  padding-bottom: 84px;
}
.stApp [class*="st-key-history_row_"] {
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  justify-content: space-between !important;
  flex-wrap: nowrap !important;
  gap: 10px 12px !important;
  width: 100% !important;
  max-width: 100% !important;
  min-height: 58px;
  margin: 0 !important;
  padding: 8px 10px 8px 16px !important;
  box-sizing: border-box !important;
  background: hsl(var(--surface)) !important;
  border: 1px solid hsl(var(--stroke)) !important;
  border-radius: 12px !important;
  transition: border-color .16s ease, background .16s ease;
}
.stApp [class*="st-key-history_row_"]:hover {
  border-color: rgba(232, 117, 165, .32) !important;
}
.stApp [class*="st-key-history_row_"] > [data-testid="stElementContainer"]:first-child {
  flex: 1 1 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}
.stApp [class*="st-key-history_row_"] > [data-testid="stElementContainer"] .stMarkdown,
.stApp [class*="st-key-history_row_"] > [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"] {
  width: 100%;
  min-width: 0;
  margin: 0 !important;
}
.stApp [class*="st-key-history_row_"] > [data-testid="stLayoutWrapper"] {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-end !important;
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}
.stApp .hist-row-name {
  display: block;
  width: 100%;
  margin: 0;
  color: hsl(var(--text));
  font-size: 14.5px;
  font-weight: 600;
  line-height: 1.35;
  letter-spacing: -.005em;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Three icon actions aligned on the right side of each row */
.stApp [class*="st-key-history_actions_"] {
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  justify-content: flex-end !important;
  flex-wrap: nowrap !important;
  gap: 6px !important;
  flex: 0 0 auto !important;
  width: auto !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
}
.stApp [class*="st-key-history_actions_"] > [data-testid="stElementContainer"],
.stApp [class*="st-key-history_actions_"] > [data-testid="stLayoutWrapper"] {
  width: auto !important;
  flex: 0 0 auto !important;
  margin: 0 !important;
  min-width: 0 !important;
}
.stApp [class*="st-key-history_actions_"] div[data-testid="stButton"] button,
.stApp [class*="st-key-history_actions_"] div[data-testid="stDownloadButton"] button {
  width: 42px !important;
  min-width: 42px !important;
  height: 42px !important;
  min-height: 42px !important;
  padding: 0 !important;
  border-radius: 10px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0 !important;
  background: hsl(var(--stroke) / .35) !important;
  border: 1px solid hsl(var(--stroke)) !important;
  color: hsl(var(--text)) !important;
  box-shadow: none !important;
  filter: none !important;
  transition: background .15s ease, border-color .15s ease, color .15s ease;
}
.stApp [class*="st-key-history_actions_"] div[data-testid="stButton"] button:hover,
.stApp [class*="st-key-history_actions_"] div[data-testid="stDownloadButton"] button:hover {
  background: rgba(232, 117, 165, .14) !important;
  border-color: rgba(232, 117, 165, .55) !important;
  color: #f6c1d6 !important;
  filter: none !important;
}
.stApp [class*="st-key-history_actions_"] [class*="st-key-delete_"] button:hover {
  background: rgba(239, 90, 110, .16) !important;
  border-color: rgba(239, 90, 110, .55) !important;
  color: #ffb3bf !important;
}
.stApp [class*="st-key-history_actions_"] button:focus-visible {
  outline: 2px solid #f0a9c6 !important;
  outline-offset: 2px !important;
}
.stApp [class*="st-key-history_actions_"] button:disabled {
  opacity: .42;
  cursor: not-allowed;
}
/* Icon-only buttons: keep the text label available to assistive tech while
   visually showing only the icon (tooltips come from the help= prop). */
.stApp [class*="st-key-history_actions_"] button p {
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  padding: 0 !important;
  margin: -1px !important;
  overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important;
  clip-path: inset(50%) !important;
  white-space: nowrap !important;
  border: 0 !important;
}
.stApp [class*="st-key-history_actions_"] [data-testid="stIconMaterial"] {
  font-size: 20px !important;
  line-height: 1 !important;
  color: inherit !important;
}

/* Post-delete status notice */
.hist-flash {
  display: flex;
  flex-direction: column;
  gap: 2px;
  width: 100%;
  max-width: 980px;
  margin: 0 auto 10px;
  padding: 10px 14px;
  box-sizing: border-box;
  background: rgba(88, 214, 141, .10);
  border: 1px solid rgba(88, 214, 141, .28);
  border-radius: 10px;
}
.hist-flash strong { color: #8ee5b7; font-size: 12.5px; }
.hist-flash span { color: hsl(var(--muted)); font-size: 11.5px; line-height: 1.5; }

/* Delete confirmation dialog: align Streamlit's light modal shell with the
   OncoSense dark surface so text and buttons stay readable. */
[data-testid="stDialog"] > div {
  background: hsl(var(--surface)) !important;
  border: 1px solid hsl(var(--stroke)) !important;
  box-shadow: 0 24px 64px rgba(0, 0, 0, .55) !important;
  color: hsl(var(--text)) !important;
}
[data-testid="stDialog"] section[role="dialog"] {
  color: hsl(var(--text)) !important;
}
[data-testid="stDialog"] h2,
[data-testid="stDialog"] h2 p {
  color: hsl(var(--text)) !important;
  font-family: inherit;
}
[data-testid="stDialog"] h2 p {
  font-size: 19px !important;
  font-weight: 700 !important;
  letter-spacing: -.01em;
}
[data-testid="stDialog"] [data-testid="stDialogIcon"] {
  color: #f0a9c6 !important;
}
[data-testid="stDialog"] button[aria-label="Close"] {
  color: hsl(var(--text)) !important;
}
[data-testid="stDialog"] button[aria-label="Close"]:hover {
  background: hsl(var(--stroke) / .5) !important;
}
.hist-confirm-copy {
  color: hsl(var(--muted));
  font-size: 13px;
  line-height: 1.6;
  margin: 0 0 4px;
}
.hist-confirm-copy strong { color: hsl(var(--text)); font-weight: 600; }
.hist-confirm-warning {
  margin-top: 10px;
  padding: 12px 14px;
  border: 1px solid rgba(232, 117, 165, .28);
  background: rgba(232, 117, 165, .10);
  border-radius: 12px;
  color: #f6cbdc;
  font-size: 12px;
  line-height: 1.55;
}
.st-key-confirm_delete_cancel button {
  background: transparent !important;
  border: 1px solid hsl(var(--stroke)) !important;
  color: hsl(var(--text)) !important;
  border-radius: 999px !important;
}
.st-key-confirm_delete_ok button {
  background: linear-gradient(90deg, #ff7a95, #d94a72) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 999px !important;
}

@media (max-width: 640px) {
  .stApp .st-key-history_list { gap: 7px !important; }
  .stApp [class*="st-key-history_row_"] {
    gap: 8px !important;
    min-height: 58px;
    padding: 7px 8px 7px 14px !important;
  }
  .stApp .hist-row-name { font-size: 14px; }
  .stApp [class*="st-key-history_actions_"] { gap: 6px !important; }
  .stApp [class*="st-key-history_actions_"] div[data-testid="stButton"] button,
  .stApp [class*="st-key-history_actions_"] div[data-testid="stDownloadButton"] button {
    width: 44px !important;
    min-width: 44px !important;
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
  }
  .stApp [class*="st-key-history_actions_"] [data-testid="stIconMaterial"] {
    font-size: 21px !important;
  }
}

@media (max-width: 360px) {
  .stApp [class*="st-key-history_actions_"] { gap: 5px !important; }
  .stApp .hist-row-name { font-size: 13.5px; }
}
</style>
"""


def _esc(value, fallback: str = "Not recorded") -> str:
    """Escape CSV values before interpolating them into custom HTML."""
    text = str(value).strip() if value is not None else ""
    text = " ".join(text.split())
    return _html.escape(text if text else fallback)


def _safe_file_token(value: str, fallback: str = "unknown") -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (value or "").strip())
    return cleaned.strip("_") or fallback


def _clear_history_delete_target() -> None:
    st.session_state.pop("history_delete_target", None)


@st.dialog(
    "Delete screening record?",
    width="small",
    icon=":material/delete_outline:",
    on_dismiss=_clear_history_delete_target,
)
def _confirm_delete_row_dialog() -> None:
    target = st.session_state.get("history_delete_target") or {}
    orig_idx = target.get("orig_idx")
    if orig_idx is None:
        return
    patient_name = _esc(target.get("patient_name"), "Unnamed patient")
    st.markdown(
        f"""
        <div class="hist-confirm-copy">
          This permanently deletes the screening record for <strong>{patient_name}</strong>.
        </div>
        <div class="hist-confirm-warning">
          The saved report, mammogram image and Grad-CAM heatmap for this record will also
          be removed from this workstation. This action cannot be undone.
        </div>
        """,
        unsafe_allow_html=True,
    )
    cancel_col, delete_col = st.columns(2, gap="small")
    with cancel_col:
        if st.button("Cancel", key="confirm_delete_cancel", width="stretch"):
            _clear_history_delete_target()
            st.rerun()
    with delete_col:
        if st.button(
            "Delete record",
            key="confirm_delete_ok",
            icon=":material/delete_outline:",
            width="stretch",
        ):
            delete_screening_history_row(int(orig_idx))
            _clear_history_delete_target()
            st.session_state["history_flash"] = (
                "Screening record deleted",
                f"Removed the screening record and saved files for {target.get('patient_name') or 'Unnamed patient'}.",
            )
            st.rerun()


st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HISTORY_PAGE_CSS, unsafe_allow_html=True)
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
                  <p>Sign in on the screening workspace to view<br>patient history.</p>
                </div>
                <div class="login-divider"></div>
                <a class="btn btn-primary" href="/Screening" target="_self"
                   style="width:100%; justify-content:center; box-sizing:border-box;">Go to sign in</a>
                """,
                unsafe_allow_html=True,
            )
    st.stop()

# Give the icon-only action buttons clean accessible names without the
# Material Symbols ligature text, and make their downloads resolve to the real
# media endpoint even when this page was opened directly at /History.
st.components.v1.html(
    r"""
    <script>
    (function () {
      var win;
      var doc;
      try {
        win = window.parent;
        doc = win.document;
      } catch (e) {
        return;
      }
      // Streamlit prefixes download URLs with the current page path (e.g.
      // /History/media/...) when the page is opened directly, which the server
      // answers with the app shell instead of the file. Download from the real
      // /media/ endpoint derived from the button's own element data instead.
      function mediaUrlForButton(btn) {
        var fkey = null;
        var keys = Object.keys(btn);
        for (var k = 0; k < keys.length; k++) {
          if (keys[k].indexOf('__reactFiber$') === 0) { fkey = keys[k]; break; }
        }
        var fiber = fkey ? btn[fkey] : null;
        var depth = 0;
        while (fiber && depth < 30) {
          var props = fiber.memoizedProps;
          if (props && typeof props === 'object' && props.element &&
              typeof props.element.url === 'string' &&
              props.element.url.indexOf('/media/') === 0) {
            return props.element.url;
          }
          fiber = fiber.return;
          depth++;
        }
        return null;
      }
      if (!win.__osHistoryDownloadFix) {
        win.__osHistoryDownloadFix = true;
        doc.addEventListener('click', function (e) {
          var btn = e.target && e.target.closest ? e.target.closest('button') : null;
          if (!btn || btn.disabled) return;
          if (!btn.closest('[class*="st-key-history_actions_"]')) return;
          if (!btn.closest('[data-testid="stDownloadButton"]')) return;
          var raw = mediaUrlForButton(btn);
          if (!raw) return;
          e.preventDefault();
          e.stopPropagation();
          if (e.stopImmediatePropagation) e.stopImmediatePropagation();
          var base = win.location.pathname.replace(/\/+$/, '');
          var guard = 0;
          while (/\/History$/i.test(base) && guard < 3) {
            base = base.slice(0, -'/History'.length);
            guard++;
          }
          if (base === '/') base = '';
          var link = doc.createElement('a');
          link.href = win.location.origin + base + raw;
          link.download = '';
          link.style.display = 'none';
          doc.body.appendChild(link);
          link.click();
          link.remove();
        }, true);
      }
      var scheduled = false;
      function labelHistoryButtons() {
        var buttons = doc.querySelectorAll('[class*="st-key-history_actions_"] button');
        buttons.forEach(function (btn) {
          var labelEl = btn.querySelector('[data-testid="stMarkdownContainer"] p');
          if (labelEl) {
            var label = labelEl.textContent.trim();
            if (label) btn.setAttribute('aria-label', label);
          }
          var icon = btn.querySelector('[data-testid="stIconMaterial"]');
          if (icon) icon.setAttribute('aria-hidden', 'true');
        });
        var dialogIcons = doc.querySelectorAll('[data-testid="stDialog"] [data-testid="stIconMaterial"]');
        dialogIcons.forEach(function (icon) {
          icon.setAttribute('aria-hidden', 'true');
        });
      }
      function scheduleLabel() {
        if (scheduled) return;
        scheduled = true;
        win.setTimeout(function () {
          scheduled = false;
          labelHistoryButtons();
        }, 30);
      }
      labelHistoryButtons();
      if (doc.body && !win.__osHistoryAriaObserver) {
        win.__osHistoryAriaObserver = new MutationObserver(scheduleLabel);
        win.__osHistoryAriaObserver.observe(doc.body, { childList: true, subtree: true });
      }
    })();
    </script>
    """,
    height=0,
)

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
        time.sleep(0.6)
        st.rerun()

raw_rows = read_screening_history()
indexed_rows = list(reversed(list(enumerate(raw_rows))))  # (original_index, row), newest first

_flash = st.session_state.pop("history_flash", None)
if _flash:
    _flash_title, _flash_detail = _flash
    st.markdown(
        f'<div class="hist-flash" role="status"><strong>{_esc(_flash_title)}</strong><span>{_esc(_flash_detail)}</span></div>',
        unsafe_allow_html=True,
    )

if not raw_rows:
    st.markdown(
        """
        <div class="notice">
          <strong>No screenings logged yet</strong>
          <span>Analyze a mammogram on the Screening page and it will show up here.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    with st.container(key="history_list"):
        for orig_idx, r in indexed_rows:
            patient_name_raw = (r.get("patient_name") or "").strip()
            patient_name_display = _esc(patient_name_raw, "Unnamed patient")
            timestamp_raw = (r.get("timestamp") or "").strip()
            patient_id_raw = (r.get("patient_id") or "").strip()
            pid_token = _safe_file_token(patient_id_raw)
            ts_safe = _safe_file_token(timestamp_raw.replace(":", "").replace(" ", "_"), "record")

            image_path = (r.get("image_path") or "").strip()
            image_file = (REPORTS_DIR.parent / image_path) if image_path else None
            has_image = bool(image_file and image_file.exists())

            report_path = (r.get("report_path") or "").strip()
            report_file = (REPORTS_DIR.parent / report_path) if report_path else None
            has_report = bool(report_file and report_file.exists())

            with st.container(key=f"history_row_{orig_idx}", border=True):
                st.markdown(
                    f'<div class="hist-row-name" title="{patient_name_display}">{patient_name_display}</div>',
                    unsafe_allow_html=True,
                )
                with st.container(key=f"history_actions_{orig_idx}"):
                    # 1) Download image (PNG)
                    if has_image:
                        try:
                            image_bytes = image_file.read_bytes()
                        except OSError:
                            image_bytes = None
                    else:
                        image_bytes = None
                    if image_bytes is not None:
                        st.download_button(
                            "Download image",
                            data=image_bytes,
                            file_name=f"oncosense_image_{pid_token}_{ts_safe}.png",
                            mime="image/png",
                            key=f"dl_image_{orig_idx}",
                            icon=":material/image:",
                            help="Download image (PNG)",
                            width="content",
                        )
                    else:
                        st.button(
                            "Download image",
                            key=f"dl_image_missing_{orig_idx}",
                            icon=":material/image:",
                            help="Image file is not available for this record",
                            disabled=True,
                            width="content",
                        )

                    # 2) Download report (HTML)
                    if has_report:
                        try:
                            report_bytes = report_file.read_bytes()
                        except OSError:
                            report_bytes = None
                    else:
                        report_bytes = None
                    if report_bytes is not None:
                        st.download_button(
                            "Download report",
                            data=report_bytes,
                            file_name=f"oncosense_report_{pid_token}_{ts_safe}.html",
                            mime="text/html",
                            key=f"dl_report_{orig_idx}",
                            icon=":material/download:",
                            help="Download report (HTML)",
                            width="content",
                        )
                    else:
                        st.button(
                            "Download report",
                            key=f"dl_report_missing_{orig_idx}",
                            icon=":material/download:",
                            help="Report file is not available for this record",
                            disabled=True,
                            width="content",
                        )

                    # 3) Delete (with confirmation dialog)
                    if st.button(
                        "Delete screening record",
                        key=f"delete_{orig_idx}",
                        icon=":material/delete_outline:",
                        help="Delete screening record",
                        width="content",
                    ):
                        st.session_state["history_delete_target"] = {
                            "orig_idx": orig_idx,
                            "patient_name": patient_name_raw or "Unnamed patient",
                        }

_pending_delete = st.session_state.get("history_delete_target") or {}
if _pending_delete.get("orig_idx") is not None:
    _confirm_delete_row_dialog()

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
