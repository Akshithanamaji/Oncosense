const { chromium } = require('playwright');

const BASE_URL = 'http://localhost:8502';
const VIEWPORTS = [
  { name: '360-mobile', width: 360, height: 800 },
  { name: '375-iphone-se', width: 375, height: 812 },
  { name: '390-iphone-14', width: 390, height: 844 },
  { name: '414-iphone-plus', width: 414, height: 896 },
  { name: '430-iphone-max', width: 430, height: 932 },
  { name: '667x375-landscape', width: 667, height: 375 },
  { name: '768-tablet', width: 768, height: 1024 },
  { name: '1024-tablet-land', width: 1024, height: 768 },
  { name: '1440-desktop', width: 1440, height: 900 },
];

async function waitForStreamlit(page, timeoutMs = 25000) {
  await page.waitForSelector('.stApp', { timeout: timeoutMs });
  await page.waitForFunction(() => {
    const bc = document.querySelector('.block-container');
    if (!bc) return false;
    return !!document.querySelector('.hero-section, .section-heading, .st-key-login_card, .research-header, .st-key-patient_info_card, .os-mobile-topbar, footer.site-footer');
  }, { timeout: timeoutMs });
  await page.waitForTimeout(800);
  await page.evaluate(() => {
    const intro = document.getElementById('oncosense-intro');
    if (intro) intro.remove();
  });
}

async function auditPage(page, label) {
  return await page.evaluate((lbl) => {
    const docEl = document.documentElement;
    const sw = docEl.scrollWidth;
    const cw = docEl.clientWidth;
    const iw = window.innerWidth;
    const overflowPx = sw - cw;

    const offenders = [];
    if (overflowPx > 1) {
      const all = document.querySelectorAll('body *');
      for (const el of all) {
        if (el.closest('.table-scroll-wrap') || el.closest('[data-baseweb="tab-list"]')) continue;
        const r = el.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' || style.position === 'fixed') continue;
        if (r.right > cw + 2 || r.left < -2) {
          if (el.classList.contains('awareness-bg-video')) continue;
          offenders.push({
            tag: el.tagName.toLowerCase(),
            cls: (el.className || '').toString().slice(0, 60),
            left: Math.round(r.left),
            right: Math.round(r.right),
            width: Math.round(r.width),
            cw,
          });
          if (offenders.length >= 6) break;
        }
      }
    }

    const vpMeta = document.querySelector('meta[name="viewport"]')?.getAttribute('content') || '';
    const mobileWrap = document.querySelector('.os-mobile-nav-wrap');
    const desktopHdr = document.querySelector('.desktop-only-header');
    const mobileBarVisible = mobileWrap ? window.getComputedStyle(mobileWrap).display !== 'none' : null;
    const desktopHdrVisible = desktopHdr ? window.getComputedStyle(desktopHdr).display !== 'none' : null;

    const chatInput = document.querySelector('div[data-testid="stChatInput"]');
    let chatInputRect = null;
    if (chatInput) {
      const cr = chatInput.getBoundingClientRect();
      chatInputRect = { left: Math.round(cr.left), right: Math.round(cr.right), width: Math.round(cr.width) };
    }

    const loginCard = document.querySelector('.st-key-login_card');
    let loginWidth = null;
    if (loginCard) {
      loginWidth = Math.round(loginCard.getBoundingClientRect().width);
    }

    return {
      label: lbl,
      iw,
      cw,
      sw,
      overflowPx,
      offenders,
      hasViewportCover: vpMeta.includes('viewport-fit=cover'),
      mobileBarVisible,
      desktopHdrVisible,
      chatInputRect,
      loginWidth,
    };
  }, label);
}

(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  });

  const issues = [];
  const logResult = (res) => {
    const ok = res.overflowPx <= 1;
    const status = ok ? 'PASS' : 'FAIL';
    console.log(
      `[${status}] ${res.label} @ ${res.iw}px | sw=${res.sw} cw=${res.cw} overflow=${res.overflowPx}px` +
      (res.mobileBarVisible !== null ? ` | mobileNav=${res.mobileBarVisible}` : '') +
      (res.desktopHdrVisible !== null ? ` desktopHdr=${res.desktopHdrVisible}` : '') +
      (res.loginWidth !== null ? ` loginW=${res.loginWidth}` : '') +
      (res.chatInputRect ? ` chatInput=${JSON.stringify(res.chatInputRect)}` : '')
    );
    if (!ok) {
      console.log('   Offenders:', JSON.stringify(res.offenders));
      issues.push(res);
    }
    if (res.iw <= 1024 && res.mobileBarVisible === false) {
      issues.push({ ...res, err: 'Mobile topbar hidden on <=1024px' });
    }
    if (res.iw > 1024 && res.mobileBarVisible === true) {
      issues.push({ ...res, err: 'Mobile topbar visible on >1024px' });
    }
    if (res.loginWidth !== null && res.loginWidth < 300 && res.iw >= 360) {
      issues.push({ ...res, err: `Login card squeezed to ${res.loginWidth}px` });
    }
    if (res.chatInputRect && (res.chatInputRect.width < 200 || res.chatInputRect.right > res.iw + 2)) {
      issues.push({ ...res, err: `stChatInput clipped/bad bounds: ${JSON.stringify(res.chatInputRect)}` });
    }
  };

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    const publicRoutes = ['/', '/Education', '/AI_Assistant', '/Research', '/Patient_Login', '/Screening'];
    for (const route of publicRoutes) {
      await page.goto(`${BASE_URL}${route}`, { waitUntil: 'domcontentloaded' });
      await waitForStreamlit(page);
      for (const vp of VIEWPORTS) {
        await page.setViewportSize({ width: vp.width, height: vp.height });
        await page.waitForTimeout(250);
        const res = await auditPage(page, `${route} (${vp.name})`);
        logResult(res);
      }
    }

    // Test hamburger menu open + close at 360x800
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto(`${BASE_URL}/`, { waitUntil: 'domcontentloaded' });
    await waitForStreamlit(page);
    await page.click('.os-nav-toggle-label');
    await page.waitForTimeout(300);
    const drawerVisible = await page.evaluate(() => {
      const d = document.querySelector('.os-mobile-drawer');
      return d ? parseFloat(window.getComputedStyle(d).opacity) > 0.5 : false;
    });
    console.log(`[INTERACTION] Hamburger drawer opened on 360px: ${drawerVisible}`);
    if (!drawerVisible) issues.push({ label: 'Hamburger drawer failed to open on 360px' });

    await page.click('.os-nav-toggle-label');
    await page.waitForTimeout(300);

    // Test floating AI widget open + header row at 360x800
    await page.click('.st-key-floating_ai_fab button');
    await page.waitForTimeout(1000);
    const aiPanelCheck = await page.evaluate(() => {
      const panel = document.querySelector('.st-key-floating_ai_panel');
      const hdr = document.querySelector('.st-key-floating_ai_header');
      if (!panel || !hdr) return { open: false };
      const pr = panel.getBoundingClientRect();
      const hr = hdr.getBoundingClientRect();
      return {
        open: true,
        panelLeft: Math.round(pr.left),
        panelRight: Math.round(pr.right),
        panelWidth: Math.round(pr.width),
        headerHeight: Math.round(hr.height),
        iw: window.innerWidth,
      };
    });
    console.log('[INTERACTION] Floating AI panel @ 360px:', JSON.stringify(aiPanelCheck));
    if (!aiPanelCheck.open || aiPanelCheck.panelRight > 362 || aiPanelCheck.panelLeft < -2 || aiPanelCheck.headerHeight > 85) {
      issues.push({ label: 'Floating AI panel issue at 360px', details: aiPanelCheck });
    }

    // Test Research tabs across mobile & tablet
    for (const vp of [{ width: 360, height: 800 }, { width: 768, height: 1024 }]) {
      await page.setViewportSize(vp);
      await page.goto(`${BASE_URL}/Research`, { waitUntil: 'domcontentloaded' });
      await waitForStreamlit(page);
      const tabs = page.locator('button[role="tab"]');
      const count = await tabs.count();
      for (let i = 0; i < count; i++) {
        await tabs.nth(i).click();
        await page.waitForTimeout(400);
        const res = await auditPage(page, `/Research tab-${i} (${vp.width}px)`);
        logResult(res);
      }
    }

    // Sign in as Doctor on /Screening and test Screening, History, Appointments
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`${BASE_URL}/Screening`, { waitUntil: 'domcontentloaded' });
    await waitForStreamlit(page);
    await page.fill('input[placeholder="Dr. Jane Smith"]', 'Dr. Resp Test');
    await page.fill('input[placeholder="jane.smith@hospital.org"]', 'resp@hospital.org');
    await page.fill('input[type="password"]', 'test1234');
    await page.click('div[data-testid="stFormSubmitButton"] button');
    await page.waitForSelector('.st-key-patient_info_card', { timeout: 30000 });
    await page.waitForTimeout(1000);

    for (const vp of [{ width: 360, height: 800 }, { width: 430, height: 932 }, { width: 768, height: 1024 }, { width: 1024, height: 768 }, { width: 1440, height: 900 }]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(350);
      logResult(await auditPage(page, `/Screening-auth (${vp.width}px)`));
    }

    // Upload a mammogram image and verify upload preview + AI results + Grad-CAM + Report
    await page.setViewportSize({ width: 390, height: 844 });
    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles('outputs/images/2026-10-14_094524_p-0001_mammogram_image.png');
    await page.waitForSelector('.upload-preview-grid', { timeout: 25000 });
    await page.waitForTimeout(500);
    logResult(await auditPage(page, '/Screening-preview (390px)'));

    await page.click('.st-key-analyze_btn button');
    await page.waitForSelector('.result-grid', { timeout: 30000 });
    await page.waitForTimeout(800);
    for (const vp of [{ width: 360, height: 800 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(350);
      logResult(await auditPage(page, `/Screening-results (${vp.width}px)`));
    }

    // Visit /History and /Appointments while authenticated as Doctor
    for (const route of ['/History', '/Appointments']) {
      await page.goto(`${BASE_URL}${route}`, { waitUntil: 'domcontentloaded' });
      await waitForStreamlit(page);
      for (const vp of [{ width: 360, height: 800 }, { width: 768, height: 1024 }, { width: 1024, height: 768 }, { width: 1440, height: 900 }]) {
        await page.setViewportSize(vp);
        await page.waitForTimeout(350);
        logResult(await auditPage(page, `${route}-auth (${vp.width}px)`));
      }
    }

    // Register temporary Patient and test /Patient_Dashboard
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${BASE_URL}/Patient_Login`, { waitUntil: 'domcontentloaded' });
    await waitForStreamlit(page);
    await page.locator('button[role="tab"]', { hasText: 'Register' }).click();
    await page.waitForTimeout(300);
    const uniqueEmail = `resp_${Date.now()}@example.com`;
    await page.fill('input[placeholder="Jane Doe"]', 'Resp Tester');
    const regEmails = page.locator('input[placeholder="jane.doe@example.com"]');
    await regEmails.nth(1).fill(uniqueEmail);
    const pwInputs = page.locator('input[type="password"]');
    await pwInputs.nth(1).fill('Password123!');
    await pwInputs.nth(2).fill('Password123!');
    await page.locator('div[data-testid="stFormSubmitButton"] button').nth(1).click();
    await page.waitForSelector('.st-key-mobile_portal_nav', { timeout: 25000 });
    await page.waitForTimeout(800);

    const sections = ['Screening Reports', 'Appointments', 'Medical History', 'AI Assistant', 'Notifications', 'Education', 'Profile Settings'];
    for (const sec of sections) {
      await page.setViewportSize({ width: 360, height: 800 });
      await page.waitForTimeout(250);
      const slug = sec.replace(/ /g, '_');
      await page.click(`.st-key-mnavbtn_${slug} button`);
      await page.waitForTimeout(700);
      logResult(await auditPage(page, `/Patient_Dashboard [${sec}] (360px)`));

      await page.setViewportSize({ width: 768, height: 1024 });
      await page.waitForTimeout(250);
      logResult(await auditPage(page, `/Patient_Dashboard [${sec}] (768px)`));
    }

    await page.setViewportSize({ width: 360, height: 800 });
    await page.waitForTimeout(300);
    const sidebarBtnVisible = await page.evaluate(() => {
      const btn = document.querySelector('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button');
      if (!btn) return false;
      const r = btn.getBoundingClientRect();
      return r.width > 0 && r.height > 0;
    });
    console.log(`[INTERACTION] Collapsible sidebar toggle visible on 360px: ${sidebarBtnVisible}`);
    if (!sidebarBtnVisible) issues.push({ label: 'Sidebar expand button not visible on 360px' });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.waitForTimeout(300);
    const mobilePortalHiddenDesktop = await page.evaluate(() => {
      const el = document.querySelector('.st-key-mobile_portal_nav');
      return el ? window.getComputedStyle(el).display === 'none' : true;
    });
    console.log(`[DESKTOP] mobile_portal_nav hidden at 1440px: ${mobilePortalHiddenDesktop}`);
    if (!mobilePortalHiddenDesktop) issues.push({ label: 'mobile_portal_nav visible on desktop 1440px' });

    console.log(`\n=== SUMMARY: ${issues.length} issue(s) found ===`);
    if (issues.length > 0) {
      console.log(JSON.stringify(issues, null, 2));
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
})();

