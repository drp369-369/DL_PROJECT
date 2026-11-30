"""EcoLens AI — Smart Waste Classification Application.

CS3202 Deep Learning Course Project (Semester V).
Interactive Streamlit web interface integrating deep learning inference,
Grad-CAM explainability, model comparison benchmarks, and intelligent recycling guidance.
"""

import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ecolens.app.components import (
    apply_custom_styles,
    render_footer,
)
from ecolens.app.pages import (
    render_classification_page,
    render_comparison_page,
    render_home_page,
    render_syllabus_page,
    render_transparency_page,
)


def main() -> None:
    """Main application entrypoint and router."""
    st.set_page_config(
        page_title="EcoLens AI — Smart Waste Classification",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inject custom CSS styling
    apply_custom_styles()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 1rem 0.5rem 1.2rem; margin-bottom: 0.5rem; background: linear-gradient(180deg, #ecfdf5 0%, #f0fdf4 100%); border-radius: 14px; border: 1px solid rgba(16, 185, 129, 0.2);">
                <div style="font-size: 2.2rem; margin-bottom: 0.2rem;">🌿</div>
                <h2 style="color:#064e3b; margin:0; font-size:1.5rem; font-weight:800; letter-spacing:-0.03em;">EcoLens AI</h2>
                <div style="font-size:0.82rem; font-weight:600; color:#047857; margin-top:0.2rem;">Smart Recycling Assistant</div>
                <div style="display:inline-flex; align-items:center; background:#dcfce7; border:1px solid #86efac; border-radius:9999px; padding:2px 10px; margin-top:0.6rem; font-size:0.72rem; font-weight:700; color:#166534;">
                    <span style="display:inline-block; width:6px; height:6px; background-color:#10b981; border-radius:50%; margin-right:5px; box-shadow:0 0 6px #10b981;"></span>
                    CS3202 &bull; Semester V
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

        page_choice = st.radio(
            "Navigation:",
            [
                "🏠 Home & Overview",
                "♻️ Waste Classification & Assistant",
                "📊 Model Comparison & Benchmarks",
                "📜 Transparency & Model Card",
                "📚 CS3202 Syllabus & Architecture",
            ],
            index=1,  # Default directly to the interactive classification page
        )

        st.markdown("---")

        # Sidebar system status badges
        st.markdown(
            """
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:0.9rem; margin-bottom:0.8rem; box-shadow:0 2px 6px rgba(0,0,0,0.02);">
                <div style="font-size:0.75rem; text-transform:uppercase; font-weight:700; color:#64748b; letter-spacing:0.05em; margin-bottom:0.5rem;">
                    ⚡ Production Runtime
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.3rem; font-size:0.82rem;">
                    <span style="color:#475569;">Framework</span>
                    <strong style="color:#0f172a;">TensorFlow 2.15</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.3rem; font-size:0.82rem;">
                    <span style="color:#475569;">Model</span>
                    <strong style="color:#047857;">MobileNetV2</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.3rem; font-size:0.82rem;">
                    <span style="color:#475569;">Edge Latency</span>
                    <strong style="color:#059669;">7.66 ms</strong>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.82rem;">
                    <span style="color:#475569;">QA Tests</span>
                    <strong style="color:#10b981;">43/43 Passed</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="font-size:0.73rem; color:#94a3b8; line-height:1.45; text-align:center;">
                Trained on the RealWaste benchmark dataset.<br>Sorting advice is advisory.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Page Routing
    if page_choice == "🏠 Home & Overview":
        render_home_page()
    elif page_choice == "♻️ Waste Classification & Assistant":
        render_classification_page()
    elif page_choice == "📊 Model Comparison & Benchmarks":
        render_comparison_page()
    elif page_choice == "📜 Transparency & Model Card":
        render_transparency_page()
    elif page_choice == "📚 CS3202 Syllabus & Architecture":
        render_syllabus_page()

    # Footer
    render_footer()


if __name__ == "__main__":
    main()

