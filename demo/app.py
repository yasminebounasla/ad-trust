"""
Démo interactive - Ad Trust

"""

import sys
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import gradio as gr
from analyze import load_model, analyze

model = load_model("model_v2.pth")


def _level_class(trust_level: str) -> str:
    return {
        "Trustworthy": "level-good",
        "Caution advised": "level-warn",
        "High risk": "level-bad",
    }.get(trust_level, "level-warn")


def run_analysis(image):
    if image is None:
        return "Upload an image to see the analysis."

    temp_path = "temp_upload.png"
    image.save(temp_path)

    result = analyze(temp_path, model)

    origin_label = "AI-generated" if result["is_ai_generated"] else "Authentic"
    confidence_text = f"{result['confidence']:.0%} confidence"
    disclosure_text = "Disclosure found" if result["disclosure_found"] else "No disclosure found"

    if result["claims_detected"]:
        claims_lines = "\n".join(
            f'<div class="evidence-row"><span class="evidence-tag">{c["type"]}</span>'
            f'<span class="evidence-text">"{c["matched_text"]}"</span></div>'
            for c in result["claims_detected"]
        )
    else:
        claims_lines = '<div class="evidence-empty">No manipulative claims detected.</div>'

    level_class = _level_class(result["trust_level"])

    summary = f"""
<div class="report">

  <div class="report-score">
    <span class="score-number">{result['trust_score']}</span>
    <div class="score-meta">
      <span class="score-label">Trust score</span>
      <span class="verdict {level_class}">{result['trust_level']}</span>
    </div>
  </div>

  <div class="report-section">
    <div class="section-title">Image origin</div>
    <div class="section-body">{origin_label} — {confidence_text}</div>
  </div>

  <div class="report-section">
    <div class="section-title">FTC disclosure</div>
    <div class="section-body">{disclosure_text}</div>
  </div>

  <div class="report-section">
    <div class="section-title">Ad copy claims</div>
    <div class="section-body">{claims_lines}</div>
  </div>

</div>
"""
    return summary


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --paper: #16181d;
    --panel: #1d2027;
    --ink: #e8e8e3;
    --ink-soft: #9a9ca3;
    --line: #2e313a;
    --accent: #3fa383;
    --warn: #c99a4a;
    --bad: #c15c5c;
}

* { font-family: 'IBM Plex Sans', -apple-system, sans-serif !important; }

html, body, gradio-app, .gradio-container, .app, footer, #root, .main {
    background: var(--paper) !important;
}

body {
    margin: 0 !important;
}

.gradio-container {
    max-width: 780px !important;
    margin: auto !important;
    color: var(--ink) !important;
}

#header {
    padding: 40px 4px 20px 4px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 28px;
}

#header h1 {
    font-family: 'Source Serif 4', serif !important;
    font-size: 1.7rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
    margin-bottom: 6px !important;
}

#header p {
    color: var(--ink-soft) !important;
    font-size: 0.92rem !important;
    line-height: 1.55;
    max-width: 520px;
}

#upload-card {
    background: var(--panel) !important;
    border: 1px solid var(--line) !important;
    border-radius: 4px !important;
    padding: 24px !important;
}

#result-card {
    background: transparent !important;
    border: none !important;
    padding: 4px !important;
}

#analyze-btn {
    background: var(--accent) !important;
    color: #16181d !important;
    border: none !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    border-radius: 3px !important;
    padding: 10px !important;
    margin-top: 14px !important;
    transition: background 0.15s ease;
}

#analyze-btn:hover {
    background: #57b895 !important;
}

.report-score {
    display: flex;
    align-items: baseline;
    gap: 18px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 4px;
}

.score-number {
    font-family: 'Source Serif 4', serif;
    font-size: 3.2rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1;
}

.score-meta {
    display: flex;
    flex-direction: column;
    gap: 5px;
}

.score-label {
    color: var(--ink-soft);
    font-size: 0.82rem;
}

.verdict {
    font-size: 0.82rem;
    font-weight: 500;
    padding-left: 9px;
    border-left: 2px solid var(--ink-soft);
    width: fit-content;
}

.level-good { color: var(--accent); border-left-color: var(--accent); }
.level-warn { color: var(--warn); border-left-color: var(--warn); }
.level-bad  { color: var(--bad); border-left-color: var(--bad); }

.report-section {
    padding: 16px 0;
    border-bottom: 1px solid var(--line);
}

.report-section:last-child { border-bottom: none; }

.section-title {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--ink-soft);
    margin-bottom: 6px;
}

.section-body {
    font-size: 0.94rem;
    color: var(--ink);
}

.evidence-row {
    display: flex;
    gap: 10px;
    align-items: baseline;
    padding: 3px 0;
    flex-wrap: wrap;
}

.evidence-tag {
    font-size: 0.78rem;
    color: var(--warn);
    white-space: nowrap;
}

.evidence-text {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.82rem;
    color: var(--ink-soft);
}

.evidence-empty {
    font-size: 0.9rem;
    color: var(--ink-soft);
    font-style: italic;
}

footer { display: none !important; }
"""

theme = gr.themes.Base(primary_hue="green").set(
    body_background_fill="#16181d",
    background_fill_primary="#16181d",
    background_fill_secondary="#1d2027",
    border_color_primary="#2e313a",
)

with gr.Blocks(css=CUSTOM_CSS, theme=theme) as demo:
    with gr.Column(elem_id="header"):
        gr.Markdown(
            """
            # Ad Trust
            Upload an advertising image to check whether it was AI-generated,
            whether that use is disclosed under FTC guidelines, and whether
            the ad copy contains manipulative claims.
            """
        )

    with gr.Row():
        with gr.Column(scale=1, elem_id="upload-card"):
            image_input = gr.Image(type="pil", label="Advertisement image")
            analyze_btn = gr.Button("Analyze", elem_id="analyze-btn")
        with gr.Column(scale=1, elem_id="result-card"):
            output = gr.Markdown("Results will appear here after analysis.")

    analyze_btn.click(fn=run_analysis, inputs=image_input, outputs=output)
    image_input.change(fn=run_analysis, inputs=image_input, outputs=output)

if __name__ == "__main__":
    demo.launch(share=False, show_api=False)