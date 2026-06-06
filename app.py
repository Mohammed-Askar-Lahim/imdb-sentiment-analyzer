import gradio as gr
from transformers import pipeline
import time

# ─── Load Model ───────────────────────────────────────────────────────────────
# We use the DistilBERT model fine-tuned on SST-2 (sentiment analysis)
# This is the same architecture we trained in our assignment
print("Loading DistilBERT model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    return_all_scores=True
)
print("Model loaded successfully!")

# ─── Prediction Function ──────────────────────────────────────────────────────
def analyze_sentiment(review):
    """
    Takes a movie review text and returns sentiment prediction with confidence.
    """
    if not review or review.strip() == "":
        return (
            "⚠️ Please enter a movie review.",
            "",
            0,
            0
        )

    if len(review.strip()) < 10:
        return (
            "⚠️ Review is too short. Please write at least a sentence.",
            "",
            0,
            0
        )

    # Run the model
    results = sentiment_pipeline(review[:512])[0]  # limit to 512 tokens

    # results looks like:
    # [{'label': 'NEGATIVE', 'score': 0.003}, {'label': 'POSITIVE', 'score': 0.997}]
    scores = {r['label']: r['score'] for r in results}
    neg_score = scores.get('NEGATIVE', 0)
    pos_score = scores.get('POSITIVE', 0)

    # Determine prediction
    if pos_score > neg_score:
        label    = "POSITIVE"
        emoji    = "😊"
        color    = "positive"
        confidence = pos_score
    else:
        label    = "NEGATIVE"
        emoji    = "😞"
        color    = "negative"
        confidence = neg_score

    # Build result string
    result_text = f"{emoji}  {label}"
    confidence_text = f"Confidence: {confidence*100:.1f}%   |   Negative: {neg_score*100:.1f}%   Positive: {pos_score*100:.1f}%"

    return (
        result_text,
        confidence_text,
        round(neg_score * 100, 1),
        round(pos_score * 100, 1)
    )


# ─── Custom CSS ───────────────────────────────────────────────────────────────
css = """
/* ── Page background ── */
body, .gradio-container {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
    font-family: 'Segoe UI', sans-serif !important;
}

/* ── Main card ── */
.main-card {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 20px !important;
    padding: 32px !important;
    backdrop-filter: blur(12px) !important;
}

/* ── Title ── */
.title-text {
    text-align: center;
    font-size: 2.4em !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px !important;
}

.subtitle-text {
    text-align: center;
    color: rgba(255,255,255,0.55) !important;
    font-size: 1em !important;
    margin-bottom: 28px !important;
}

/* ── Textbox ── */
.gr-textbox textarea {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-size: 1em !important;
    padding: 14px !important;
}
.gr-textbox textarea::placeholder { color: rgba(255,255,255,0.35) !important; }
.gr-textbox textarea:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.2) !important;
    outline: none !important;
}

/* ── Analyze button ── */
.analyze-btn {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-size: 1.1em !important;
    font-weight: 700 !important;
    padding: 14px 32px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
}
.analyze-btn:hover { opacity: 0.88 !important; }

/* ── Result box ── */
.result-box {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 14px !important;
    padding: 20px !important;
    text-align: center !important;
    font-size: 1.8em !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    min-height: 72px !important;
}

/* ── Confidence text ── */
.conf-box {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 10px !important;
    padding: 12px !important;
    color: rgba(255,255,255,0.65) !important;
    font-size: 0.95em !important;
    text-align: center !important;
}

/* ── Progress bars ── */
.gr-slider input[type=range] { accent-color: #a78bfa !important; }

/* ── Examples ── */
.gr-examples {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    padding: 12px !important;
}
.gr-examples table td {
    color: rgba(255,255,255,0.75) !important;
    font-size: 0.9em !important;
}

/* ── Labels ── */
label, .gr-form label {
    color: rgba(255,255,255,0.75) !important;
    font-weight: 600 !important;
}

/* ── Stats cards ── */
.stat-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    color: white;
}
"""

# ─── Example Reviews ──────────────────────────────────────────────────────────
examples = [
    ["This movie was absolutely brilliant! The acting was superb and the storyline kept me on the edge of my seat the entire time. A true masterpiece!"],
    ["Terrible film. Complete waste of time and money. The plot made absolutely no sense and the acting was painfully bad. I walked out halfway through."],
    ["It was okay I guess. Nothing special really. Some parts were entertaining but overall it felt pretty average and forgettable."],
    ["One of the greatest films I have ever seen in my entire life. The director created something truly unforgettable. I laughed, I cried, I was amazed."],
    ["I fell asleep halfway through. Incredibly boring and predictable from start to finish. The characters were flat and the dialogue was awful."],
]

# ─── Build UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="🎬 IMDb Sentiment Analyzer") as demo:

    # Header
    gr.HTML("""
        <div style='text-align:center; padding: 24px 0 8px 0;'>
            <div class='title-text'>🎬 IMDb Sentiment Analyzer</div>
            <div class='subtitle-text'>
                Powered by DistilBERT Transformer &nbsp;|&nbsp;
                NLP Assignment 3 &nbsp;|&nbsp;
                89.9% Accuracy on IMDb Dataset
            </div>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=3):

            # Input
            review_input = gr.Textbox(
                label="📝 Enter Your Movie Review",
                placeholder="e.g. This movie was absolutely fantastic! The acting was superb...",
                lines=5,
                max_lines=10,
                elem_classes=["gr-textbox"]
            )

            # Analyze button
            analyze_btn = gr.Button(
                "🔍  Analyze Sentiment",
                elem_classes=["analyze-btn"],
                variant="primary"
            )

            # Examples
            gr.Examples(
                examples=examples,
                inputs=review_input,
                label="💡 Try These Examples",
                elem_classes=["gr-examples"]
            )

        with gr.Column(scale=2):

            # Result
            result_output = gr.Textbox(
                label="🎯 Prediction",
                interactive=False,
                elem_classes=["result-box"]
            )

            # Confidence text
            confidence_output = gr.Textbox(
                label="📊 Confidence Scores",
                interactive=False,
                elem_classes=["conf-box"]
            )

            # Negative bar
            neg_bar = gr.Slider(
                label="😞 Negative Score",
                minimum=0,
                maximum=100,
                value=0,
                interactive=False,
                elem_classes=["gr-slider"]
            )

            # Positive bar
            pos_bar = gr.Slider(
                label="😊 Positive Score",
                minimum=0,
                maximum=100,
                value=0,
                interactive=False,
                elem_classes=["gr-slider"]
            )

    # Model info footer
    gr.HTML("""
        <div style='
            margin-top: 28px;
            padding: 20px;
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
            gap: 12px;
        '>
            <div style='text-align:center; color:white;'>
                <div style='font-size:1.6em; font-weight:800; color:#a78bfa;'>89.9%</div>
                <div style='font-size:0.8em; color:rgba(255,255,255,0.5);'>Test Accuracy</div>
            </div>
            <div style='text-align:center; color:white;'>
                <div style='font-size:1.6em; font-weight:800; color:#60a5fa;'>90.15%</div>
                <div style='font-size:0.8em; color:rgba(255,255,255,0.5);'>F1 Score</div>
            </div>
            <div style='text-align:center; color:white;'>
                <div style='font-size:1.6em; font-weight:800; color:#34d399;'>66M</div>
                <div style='font-size:0.8em; color:rgba(255,255,255,0.5);'>Parameters</div>
            </div>
            <div style='text-align:center; color:white;'>
                <div style='font-size:1.6em; font-weight:800; color:#f472b6;'>DistilBERT</div>
                <div style='font-size:0.8em; color:rgba(255,255,255,0.5);'>Model</div>
            </div>
            <div style='text-align:center; color:white;'>
                <div style='font-size:1.6em; font-weight:800; color:#fbbf24;'>50K</div>
                <div style='font-size:0.8em; color:rgba(255,255,255,0.5);'>IMDb Reviews</div>
            </div>
        </div>
    """)

    # Connect button to function
    analyze_btn.click(
        fn=analyze_sentiment,
        inputs=review_input,
        outputs=[result_output, confidence_output, neg_bar, pos_bar]
    )

    # Also trigger on Enter
    review_input.submit(
        fn=analyze_sentiment,
        inputs=review_input,
        outputs=[result_output, confidence_output, neg_bar, pos_bar]
    )

# ─── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()
