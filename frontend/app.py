import sys
import os
import gradio as gr

# -----------------------------------
# Add project root to PYTHONPATH
# -----------------------------------
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from backend.final_hospital_pipeline import run_full_analysis


# -----------------------------------
# MAIN CALLBACK
# -----------------------------------
def analyze_mri(file):
    if file is None:
        return (
            "❌ No MRI file uploaded",
            "N/A",
            None,
            "Please upload a liver MRI (.nii or .nii.gz) file.",
            "Waiting for input"
        )

    try:
        nii_path = file.name

        diagnosis, stage, gradcam, explanation, logs = run_full_analysis(nii_path)

        return (
            diagnosis,
            stage,
            gradcam,
            explanation,
            logs
        )

    except Exception as e:
        return (
            "❌ Processing Error",
            "N/A",
            None,
            "An internal error occurred during MRI analysis.",
            str(e)
        )


# -----------------------------------
# GRADIO UI
# -----------------------------------
with gr.Blocks() as app:

    gr.Markdown("""
    <div class="title">🩺 Liver Cirrhosis AI Diagnostic System</div>
    <div class="subtitle">
    MRI-Based Detection, Staging and Explainable Artificial Intelligence
    </div>
    <hr>
    """)

    gr.Markdown("### 📤 Upload 3D Liver MRI Scan")

    file_input = gr.File(
        label="Accepted format: .nii / .nii.gz",
        file_types=[".nii", ".nii.gz"]
    )

    analyze_btn = gr.Button("🔍 Run AI Analysis", variant="primary")

    with gr.Row():
        diagnosis_out = gr.Textbox(
            label="🧠 Diagnosis Result",
            interactive=False
        )

        stage_out = gr.Textbox(
            label="📊 Cirrhosis Stage",
            interactive=False
        )

    gradcam_out = gr.Image(
        label="🔥 Explainable AI Heatmap (Grad-CAM)",
        interactive=False
    )

    explanation_out = gr.Textbox(
        label="📄 AI Interpretation Summary",
        lines=6,
        interactive=False
    )

    status_out = gr.Textbox(
        label="⚙ System Processing Logs",
        lines=4,
        interactive=False
    )

    gr.Markdown("""
    ---
    ⚠ **Research Disclaimer**

    • MRI-only analysis  
    • No patient or clinical metadata used  
    • Intended for academic and research purposes only  
    """)

    analyze_btn.click(
        analyze_mri,
        inputs=file_input,
        outputs=[
            diagnosis_out,
            stage_out,
            gradcam_out,
            explanation_out,
            status_out
        ]
    )

# -----------------------------------
# LAUNCH
# -----------------------------------
app.launch(
    theme=gr.themes.Soft(),
    css="""
        .title {font-size:32px; font-weight:700;}
        .subtitle {font-size:18px; color:#6b7280;}
    """,
    share=True
)
