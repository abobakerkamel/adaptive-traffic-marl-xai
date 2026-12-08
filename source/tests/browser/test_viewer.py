"""End-to-end viewer checks on the FIXTURE bundle (synthetic; UI behaviour only). Skipped when Playwright/Chromium is unavailable."""
import subprocess, sys
from pathlib import Path
import pytest
pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "fixture_viewer.html"

@pytest.fixture(scope="module")
def page():
    subprocess.run([sys.executable, str(ROOT / "tests" / "fixtures" / "make_fixture.py"), str(OUT)], check=True, capture_output=True)
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:
            pytest.skip(f"chromium unavailable: {e}")
        pg = b.new_page(viewport={"width": 1440, "height": 900}); pg.errors = []
        pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(OUT.as_uri()); pg.wait_for_timeout(1000)
        yield pg
        b.close()

def T(pg): return pg.evaluate("window.__viewer.S.t")

def test_fixture_is_labelled(page):
    assert page.inner_text("#status") == "FIXTURE" and "NOT a SUMO" in page.inner_text("#banner")

def test_play_moves_clock_and_pause_holds(page):
    page.evaluate("window.__viewer.setT(100)"); t0 = T(page)
    page.click("#play"); page.wait_for_timeout(1200); page.click("#play"); t1 = T(page)
    assert t1 > t0 + .5; page.wait_for_timeout(400); assert T(page) == t1

def test_scrub_while_paused_redraws_and_end_holds(page):
    page.evaluate("document.querySelector('#scrub').value=150;document.querySelector('#scrub').dispatchEvent(new Event('input'))")
    assert T(page) == 150 and "t=150s" in page.inner_text("#paneA .tag")
    page.evaluate("window.__viewer.setT(99999)"); assert T(page) == 300

def test_decision_navigation_and_keyboard(page):
    page.evaluate("window.__viewer.setT(100)"); page.click("#nextd"); assert T(page) == 105
    page.click("#prevd"); assert T(page) == 100
    page.evaluate("document.activeElement.blur()"); page.keyboard.press("ArrowRight"); assert T(page) == 101
    page.keyboard.press("Space"); assert page.evaluate("window.__viewer.S.playing"); page.keyboard.press("Space")

def test_select_junction_and_xai_panels(page):
    page.evaluate("window.__viewer.S.selPane='A'; window.__viewer.setT(150)")
    pos = page.evaluate("(()=>{const p=window.__viewer.panes.A;const j=p.hit.jn.find(x=>x.id=='J_SE');const r=p.cv.getBoundingClientRect();return [r.left+j.p[0]/p.dpr+25,r.top+j.p[1]/p.dpr+30]})()")
    page.mouse.click(*pos); assert page.evaluate("window.__viewer.S.selJ") == "J_SE"
    txt = page.inner_text("#insp"); assert "Rule-based explanation" in txt and "Evidence" in txt

def test_learned_run_shows_scores_counterfactual_and_support(page):
    page.select_option("#selA", index=1)
    seen = False
    for t in range(40, 300, 5):
        page.evaluate(f"window.__viewer.setT({t})"); txt = page.inner_text("#insp")
        if "Counterfactual policy query" in txt and "Training support" in txt and "Q-value" in txt:
            seen = True; break
    assert seen, "no flip-with-support counterfactual panel found in fixture"
    page.select_option("#selA", index=0)

def test_compare_requires_matching_run_and_syncs(page):
    page.check("#cmp"); assert page.evaluate("window.__viewer.S.compare")
    page.evaluate("window.__viewer.setT(120)"); assert "t=120s" in page.inner_text("#paneB .tag") and "t=120s" in page.inner_text("#paneA .tag")
    page.uncheck("#cmp")

def test_views_quality_and_no_console_errors(page):
    for v in ("top", "iso"): page.select_option("#view", v)
    for q in ("high", "low"): page.select_option("#qual", q)
    for tod in ("day", "dusk", "night"): page.select_option("#tod", tod)
    assert page.errors == []

def test_mobile_no_horizontal_overflow(page):
    page.set_viewport_size({"width": 390, "height": 844}); page.wait_for_timeout(300)
    assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
    page.set_viewport_size({"width": 1440, "height": 900})

def test_scenario_picker_filters_runs(page):
    scs = page.eval_on_selector_all("#scn option:not([disabled])", "els=>els.map(e=>e.value)")
    assert scs and page.input_value("#scn") == page.evaluate("window.__viewer.S.runs[window.__viewer.S.a].meta.scenario")
    for sc in scs:
        page.select_option("#scn", sc); page.wait_for_timeout(150)
        run_scn = page.evaluate("window.__viewer.S.runs[window.__viewer.S.a].meta.scenario")
        assert run_scn == sc
        n = page.eval_on_selector_all("#selA option", "els=>els.length")
        assert n == page.evaluate(f"window.__viewer.S.runs.filter(r=>r.meta.scenario==='{sc}').length")


def test_visual_modes_follow_xai_and_camera_have_no_errors(page):
    n0 = len(page.errors)
    for q in ("low", "med", "high"):
        page.select_option("#qual", q)
        for tod in ("day", "dusk", "night"):
            page.select_option("#tod", tod)
            for v in ("iso", "high", "low", "top"):
                page.select_option("#view", v); page.evaluate("window.__viewer.setT(150)")
    page.select_option("#view", "iso"); page.select_option("#qual", "high")
    page.click("#xai"); page.click("#xai"); page.click("#ovl"); page.click("#ovl")
    page.click('[data-cam="fl"]'); assert page.evaluate("window.__viewer.S.follow") and page.evaluate("window.__viewer.S.selVeh") is not None
    page.evaluate("window.__viewer.setT(180)"); page.click('[data-cam="fl"]'); assert not page.evaluate("window.__viewer.S.follow")
    page.click('[data-cam="zi"]'); page.wait_for_timeout(400); page.click('[data-cam="rs"]'); page.wait_for_timeout(400)
    page.select_option("#qual", "med"); page.select_option("#tod", "night")
    assert page.errors[n0:] == []


def test_scrubbing_backwards_after_many_frames_does_not_crash(page):
    n0 = len(page.errors)
    for tt in range(100, 125): page.evaluate(f"window.__viewer.setT({tt})")
    for tt in (110, 60, 130, 20, 200): page.evaluate(f"window.__viewer.setT({tt})")
    assert page.errors[n0:] == []


def test_scenario_list_shows_every_project_scenario_and_disables_unrecorded(page):
    opts = page.eval_on_selector_all("#scn option", "els=>els.map(e=>({v:e.value,d:e.disabled,t:e.textContent}))")
    assert [o["v"] for o in opts][:5] == ["light", "balanced", "rush", "surge", "mixed"]
    recorded = set(page.evaluate("[...new Set(window.__viewer.S.runs.map(r=>r.meta.scenario))]"))
    for o in opts:
        assert o["d"] == (o["v"] not in recorded)
        if o["d"]: assert "not recorded" in o["t"]

def test_zoom_goes_far_beyond_old_limit_and_is_clamped(page):
    page.evaluate("window.__viewer.S.cam.zt=1.45; window.__viewer.S.cam.anim=true")
    for _ in range(14): page.click('[data-cam="zi"]')
    page.wait_for_timeout(900)
    z = page.evaluate("window.__viewer.S.cam.zoom"); assert 6 < z <= 16.001
    for q in ("low", "high"): page.select_option("#qual", q); page.evaluate("window.__viewer.setT(150)")
    page.keyboard.press("+"); page.wait_for_timeout(500)
    assert page.evaluate("window.__viewer.S.cam.zt") <= 16.001
    for _ in range(40): page.keyboard.press("-")
    page.wait_for_timeout(900); assert page.evaluate("window.__viewer.S.cam.zoom") >= .39
    page.click('[data-cam="rs"]'); page.select_option("#qual", "med"); page.wait_for_timeout(500)
    assert page.errors == []
