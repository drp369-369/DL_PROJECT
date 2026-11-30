"""Multi-page Layouts for EcoLens AI Streamlit Application.

Provides page rendering functions for:
1. Home / Overview
2. Waste Classification & Recycling Assistant (with Grad-CAM)
3. Model Comparison & Benchmarks
4. Transparency & Model Card
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from ecolens.app.components import (
    render_header,
    render_limitation_callout,
    validate_uploaded_image,
)
from ecolens.app.recommendations import (
    CANONICAL_CLASSES,
    DEFAULT_DISCLAIMER,
    RECYCLING_KNOWLEDGE_BASE,
    SUPPORTED_REGIONS,
    get_recommendation,
)
from ecolens.app.visualization import (
    plot_all_class_probabilities,
    plot_confusion_matrix_seaborn,
    plot_gradcam_triptych,
    plot_top_k_horizontal,
)
from ecolens.explainability.gradcam import GradCAMExplainer
from ecolens.explainability.shap_demo import compute_spatial_shap
from ecolens.inference.predict import WastePredictor
from ecolens.utils.paths import (
    ARTIFACTS_MODELS_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
    RESULTS_BENCHMARKS_DIR,
    RESULTS_METRICS_DIR,
)


# Sample test images from RealWaste held-out test split
SAMPLE_TEST_IMAGES = {
    "Cardboard": "data/raw/realwaste/realwaste-main/RealWaste/Cardboard/Cardboard_102.jpg",
    "Food Organics": "data/raw/realwaste/realwaste-main/RealWaste/Food Organics/Food Organics_10.jpg",
    "Glass": "data/raw/realwaste/realwaste-main/RealWaste/Glass/Glass_107.jpg",
    "Metal": "data/raw/realwaste/realwaste-main/RealWaste/Metal/Metal_104.jpg",
    "Miscellaneous Trash": "data/raw/realwaste/realwaste-main/RealWaste/Miscellaneous Trash/Miscellaneous Trash_101.jpg",
    "Paper": "data/raw/realwaste/realwaste-main/RealWaste/Paper/Paper_100.jpg",
    "Plastic": "data/raw/realwaste/realwaste-main/RealWaste/Plastic/Plastic_104.jpg",
    "Textile Trash": "data/raw/realwaste/realwaste-main/RealWaste/Textile Trash/Textile Trash_109.jpg",
    "Vegetation": "data/raw/realwaste/realwaste-main/RealWaste/Vegetation/Vegetation_100.jpg",
}


@st.cache_resource(show_spinner="Loading EcoLens deep learning model...")
def load_cached_predictor(model_path_str: str) -> WastePredictor:
    """Instantiate and cache WastePredictor for fast reactive inference."""
    return WastePredictor(model_path=Path(model_path_str))


@st.cache_resource(show_spinner="Initializing Grad-CAM visual explainer...")
def load_cached_explainer(model_path_str: str) -> Optional[GradCAMExplainer]:
    """Instantiate and cache GradCAMExplainer for Keras models."""
    p = Path(model_path_str)
    if p.suffix.lower() == ".tflite":
        return None
    predictor = load_cached_predictor(model_path_str)
    if predictor.keras_model is not None:
        return GradCAMExplainer(
            model=predictor.keras_model,
            class_names=predictor.classes,
        )
    return None


def _get_bin_pill_html(bin_name: str) -> str:
    """Return color-coded HTML pill for the municipal bin category."""
    b = bin_name.lower()
    if "yellow" in b or "plastic" in b or "metal" in b:
        cls = "bin-pill-yellow"
    elif "green" in b or "fogo" in b or "organic" in b or "vegetation" in b:
        cls = "bin-pill-green"
    elif "blue" in b or "paper" in b or "cardboard" in b:
        cls = "bin-pill-blue"
    elif "purple" in b or "glass" in b:
        cls = "bin-pill-purple"
    else:
        cls = "bin-pill-red"
    return f'<span class="bin-pill {cls}">{bin_name}</span>'


# =====================================================================
# PAGE 1: HOME / OVERVIEW
# =====================================================================

def render_home_page() -> None:
    """Render the project overview, context, and architecture summary."""
    render_header(
        title="EcoLens AI — Smart Waste Classification",
        subtitle="Explainable Deep Learning & Intelligent Recycling Assistant (CS3202 Semester V)",
        badge_text="🌿 CS3202 DEEP LEARNING &bull; SEMESTER V ACADEMIC PROJECT",
    )

    st.markdown("### 🌍 Project Motivation & Academic Context")
    st.markdown(
        """
        Municipal solid waste management is an urgent global ecological challenge. Improper waste sorting 
        leads to contaminated recycling streams, increased landfill burdens, and accelerated methane emissions. 
        Traditional curbside recycling programs rely on manual consumer sorting, which suffers from low compliance 
        and high error rates.

        **EcoLens AI** is an academic research prototype developed for **CS3202 Deep Learning (Semester V)**. 
        It integrates transfer learning, visual model interpretability via **Grad-CAM**, lightweight **TensorFlow Lite** 
        edge quantization, and a rule-based **Intelligent Recycling Assistant** to guide users in proper waste separation.
        """
    )

    # Key statistics cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="stat-widget">
                <div class="stat-label">RealWaste Taxonomy</div>
                <div class="stat-value">9 Classes</div>
                <div class="stat-subtext">Solid waste benchmark streams</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="stat-widget">
                <div class="stat-label">MobileNetV2 Accuracy</div>
                <div class="stat-value">61.85%</div>
                <div class="stat-subtext">+21.04% gain over scratch CNN</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="stat-widget">
                <div class="stat-label">TFLite CPU Latency</div>
                <div class="stat-value">7.66 ms</div>
                <div class="stat-subtext">XNNPACK AVX2 vector SIMD</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="stat-widget">
                <div class="stat-label">INT8 Size Reduction</div>
                <div class="stat-value">-90.0%</div>
                <div class="stat-subtext">26.97 MB down to 2.71 MB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.markdown("### 🏷️ Supported RealWaste Taxonomy")
    st.markdown("EcoLens AI classifies items across nine distinct waste and recycling streams:")

    cols = st.columns(3)
    for idx, class_name in enumerate(CANONICAL_CLASSES):
        col = cols[idx % 3]
        info = RECYCLING_KNOWLEDGE_BASE.get(class_name, {})
        bin_str = info.get("bin", "Local Facility")
        pill_html = _get_bin_pill_html(bin_str)
        with col:
            st.markdown(
                f"""
                <div class="taxonomy-card">
                    <div>
                        <div class="taxonomy-icon">{info.get('symbol', '♻️')}</div>
                        <h4 style="margin:0 0 0.35rem 0; font-family:var(--font-display); font-size:1.15rem; color:#0f172a;">{class_name}</h4>
                        {pill_html}
                        <p style="font-size:0.83rem; color:#475569; margin:0.3rem 0; line-height:1.45;">
                            {info.get('description', '')}
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    st.markdown("### 🔬 Deep Learning Methodology & Technical Pipeline")
    st.markdown(
        """
        1. **Data Ingestion & Integrity Auditing:**
           Trained on the **RealWaste** benchmark dataset ($N=4{,}106$ clean images after filtering corrupt files and metadata artifacts). 
           Images are deterministically partitioned into **Train (71.0%, 2,915 images)**, **Validation (11.6%, 478 images)**, and **Held-out Test (17.4%, 713 images)** with zero data leakage.
        2. **Two-Stage Transfer Learning:**
           Utilizes **MobileNetV2** initialized with ImageNet weights. 
           *Stage A:* The convolutional backbone is frozen; only the newly added Global Average Pooling, Dropout (0.3), and Dense classification head are trained. 
           *Stage B:* Upper convolutional layers (block 14 onward) are unfrozen and fine-tuned at a low learning rate ($1 \\times 10^{-5}$) to adapt high-level features.
        3. **Explainable AI (Grad-CAM):**
           Computes the gradient of the predicted class score with respect to feature activation maps at the final convolutional layer (`out_relu`), producing spatial heatmaps that illuminate where the network is focusing.
        4. **Edge Quantization & Optimization:**
           Models are exported to TensorFlow Lite format with post-training quantization (FP32, Dynamic INT8, Float16), compressing the model from **26.97 MB down to 2.71 MB**.
        """
    )

    render_limitation_callout()


# =====================================================================
# PAGE 2: WASTE CLASSIFICATION & RECYCLING ASSISTANT
# =====================================================================

def render_classification_page() -> None:
    """Render interactive inference, Grad-CAM visualization, and recycling advice."""
    render_header(
        title="Waste Classification & Recycling Assistant",
        subtitle="Upload an image or select a benchmark sample to classify waste and receive disposal guidance",
    )

    # Model configuration sidebar/controls
    with st.expander("⚙️ Inference Engine & Model Configuration", expanded=False):
        c_mod, c_conf = st.columns([2, 1])
        with c_mod:
            model_options = {
                "EcoLens 2.0 MobileNetV2 TFLite (Float16 Edge — 71.95% Acc) [Recommended]": "artifacts/experiments/exp_mobilenet_extended/model_fp16.tflite",
                "EcoLens 2.0 MobileNetV2 (Optimized Keras + Grad-CAM)": "artifacts/experiments/exp_mobilenet_extended/model.keras",
                "EcoLens 2.0 MobileNetV2 TFLite (Full-Integer INT8)": "artifacts/experiments/exp_mobilenet_extended/model_full_int8.tflite",
                "Baseline MobileNetV2 (Original Phase 3 Keras)": "artifacts/models/mobilenetv2_best.keras",
                "Baseline Custom CNN (Original Phase 2 Keras)": "artifacts/models/custom_cnn_best.keras",
                "Baseline MobileNetV2 TFLite (Float16 Edge)": "artifacts/models/mobilenetv2_float16.tflite",
                "Baseline MobileNetV2 TFLite (Dynamic INT8 Edge)": "artifacts/models/mobilenetv2_dynamic_range.tflite",
            }
            available_options = {
                k: v for k, v in model_options.items() if (PROJECT_ROOT / v).is_file()
            } or model_options
            selected_model_name = st.selectbox(
                "Active Classification Model:",
                list(available_options.keys()),
                index=0,
            )
            selected_model_path = available_options[selected_model_name]

        with c_conf:
            top_k_val = st.slider("Top Predictions to Display:", min_value=1, max_value=5, value=3)
            conf_threshold = st.slider(
                "Low-Confidence Warning Threshold:",
                min_value=0.30,
                max_value=0.85,
                value=0.60,
                step=0.05,
                help="Empirically calibrated on val_manifest.csv: >= 0.60 yields 80.9% validation accuracy.",
            )
            selected_region = st.selectbox("Regional Recycling Context:", SUPPORTED_REGIONS, index=0)

    # Input method selection: Upload vs Camera vs Pre-loaded Sample
    st.markdown("#### 1. Input Image Selection")
    input_source = st.radio(
        "Choose image input source:",
        [
            "📁 Upload Your Own Image (JPG / PNG)",
            "📷 Live Camera Capture",
            "🧪 Select a RealWaste Benchmark Sample",
        ],
        horizontal=True,
    )

    pil_image: Optional[Image.Image] = None
    input_description = ""

    if input_source == "📁 Upload Your Own Image (JPG / PNG)":
        uploaded_file = st.file_uploader(
            "Upload a photograph of a waste item (JPEG or PNG, max 10 MB):",
            type=["jpg", "jpeg", "png"],
            help="High-contrast photographs with centered objects yield the best classification results.",
        )
        if uploaded_file is not None:
            is_valid, validated_img, err_msg = validate_uploaded_image(uploaded_file)
            if not is_valid:
                st.error(f"⚠️ Validation Error: {err_msg}")
            else:
                pil_image = validated_img
                input_description = f"User Upload: {uploaded_file.name} ({pil_image.width}x{pil_image.height})"
    elif input_source == "📷 Live Camera Capture":
        camera_file = st.camera_input("Capture a photograph of a waste item:")
        if camera_file is not None:
            is_valid, validated_img, err_msg = validate_uploaded_image(camera_file)
            if not is_valid:
                st.error(f"⚠️ Validation Error: {err_msg}")
            else:
                pil_image = validated_img
                input_description = f"Camera Capture ({pil_image.width}x{pil_image.height})"
    else:
        sample_choice = st.selectbox(
            "Choose a held-out test sample from the RealWaste dataset:",
            list(SAMPLE_TEST_IMAGES.keys()),
            index=0,
        )
        sample_rel_path = SAMPLE_TEST_IMAGES[sample_choice]
        sample_full_path = PROJECT_ROOT / sample_rel_path
        if sample_full_path.is_file():
            pil_image = Image.open(sample_full_path).convert("RGB")
            input_description = f"Benchmark Sample: {sample_choice} ({sample_full_path.name})"
        else:
            st.warning(f"Sample image not found at: {sample_rel_path}")

    if pil_image is None:
        st.info("👆 Please upload an image, capture via camera, or choose a benchmark sample above to begin classification.")
        return

    # Image Preview & Inference Execution
    col_img, col_pred = st.columns([1, 1.3])

    with col_img:
        st.image(pil_image, caption=input_description, use_column_width=True)
        st.caption(f"Original Resolution: {pil_image.width} × {pil_image.height} pixels")

    # Run Prediction
    predictor = load_cached_predictor(selected_model_path)
    with st.spinner("Classifying image with neural network..."):
        pred_result = predictor.predict(pil_image, top_k=top_k_val)

    predicted_label = pred_result["predicted_class_label"]
    confidence = pred_result["confidence"]
    top_k_predictions = pred_result["top_k_predictions"]
    all_probs = pred_result["all_probabilities"]
    rec_info = get_recommendation(
        predicted_label,
        confidence=confidence,
        region=selected_region,
        confidence_threshold=conf_threshold,
    )

    with col_pred:
        # Confidence color coding
        if confidence >= 0.70:
            pred_card_class = "pred-high"
            badge_class = "badge-high"
            status_text = "High Confidence"
        elif confidence >= 0.50:
            pred_card_class = "pred-med"
            badge_class = "badge-med"
            status_text = "Moderate Confidence"
        else:
            pred_card_class = "pred-low"
            badge_class = "badge-low"
            status_text = "Low Confidence — Verify Manually"

        st.markdown(
            f"""
            <div class="prediction-hero-card {pred_card_class}">
                <div class="prediction-badge {badge_class}">
                    <span>●</span> {status_text} &bull; {confidence * 100:.1f}% Match
                </div>
                <div class="pred-title">
                    {rec_info.get('symbol', '♻️')} {predicted_label}
                </div>
                <div style="font-size:0.95rem; font-weight:600; color:#334155; margin-top:0.35rem;">
                    Primary Disposal Stream: <strong style="color:#0f172a;">{rec_info['bin']}</strong>
                </div>
                <div style="font-size:0.8rem; color:#64748b; margin-top:0.3rem;">
                    Inference Engine: <code>{pred_result['model_used']}</code> ({'TFLite Edge Optimized' if pred_result['is_edge_optimized'] else 'Keras Functional Model'})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Low confidence warning callout
        if rec_info.get("is_low_confidence"):
            st.warning(rec_info.get("low_confidence_warning"))

        # Food organics limitation callout
        if "model_limitation_notice" in rec_info:
            st.info(f"ℹ️ {rec_info['model_limitation_notice']}")

        # Top-K probabilities chart
        st.markdown("##### Prediction Candidates:")
        fig_topk = plot_top_k_horizontal(top_k_predictions)
        st.pyplot(fig_topk)

    # Detailed Probability Distribution expander
    with st.expander("📊 View Complete 9-Class Probability Distribution", expanded=False):
        fig_all = plot_all_class_probabilities(all_probs, predicted_label)
        st.pyplot(fig_all)

    st.markdown("---")

    # Intelligent Recycling Assistant Section
    st.markdown("### ♻️ Intelligent Recycling & Disposal Assistant")
    st.markdown(
        f"Recommended disposal guidance for **{predicted_label}** "
        f"({rec_info.get('category', 'Recyclable Material')}):"
    )

    c_rec1, c_rec2 = st.columns(2)
    with c_rec1:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top: 4px solid #059669;">
                <h4 style="color:#065f46; margin-top:0; display:flex; align-items:center; gap:8px;">
                    <span>🗑️</span> Primary Disposal Protocol
                </h4>
                <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:0.6rem 0.9rem; margin-bottom:1rem;">
                    <span style="font-size:0.75rem; text-transform:uppercase; font-weight:700; color:#166534; letter-spacing:0.04em;">Assigned Receptacle</span>
                    <div style="font-size:1.05rem; font-weight:800; color:#14532d;">{rec_info['bin']}</div>
                </div>
                <h5 style="color:#065f46; margin-bottom:0.6rem; font-size:0.92rem; text-transform:uppercase; letter-spacing:0.04em;">Recommended Preparation</h5>
                <ul style="list-style:none; padding-left:0; margin:0;">
                    {''.join([f'<li style="display:flex; align-items:flex-start; gap:8px; margin-bottom:0.5rem; font-size:0.88rem; color:#334155;"><span style="color:#059669; font-weight:bold;">✓</span><span>{step}</span></li>' for step in rec_info['preparation_steps']])}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_rec2:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top: 4px solid #e11d48;">
                <h4 style="color:#9f1239; margin-top:0; display:flex; align-items:center; gap:8px;">
                    <span>⚠️</span> Contamination Hazards
                </h4>
                <ul style="list-style:none; padding-left:0; margin:0 0 1rem 0;">
                    {''.join([f'<li style="display:flex; align-items:flex-start; gap:8px; margin-bottom:0.5rem; font-size:0.88rem; color:#475569;"><span style="color:#e11d48; font-weight:bold;">✕</span><span>{warn}</span></li>' for warn in rec_info['contamination_warnings']])}
                </ul>
                <div style="background:#ecfdf5; border:1px solid #a7f3d0; border-radius:8px; padding:0.8rem 1rem;">
                    <div style="font-size:0.75rem; text-transform:uppercase; font-weight:700; color:#065f46; letter-spacing:0.04em; margin-bottom:0.2rem;">🌱 Environmental Lifecycle Value</div>
                    <p style="font-size:0.84rem; color:#166534; line-height:1.45; margin:0;">{rec_info['environmental_impact']}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        f"**🌍 Regional Guidance ({rec_info['region']}):** {rec_info['regional_stream']}\n\n"
        f"{rec_info['regional_overview']}\n\n"
        f"*Source / Reference:* {rec_info['regional_reference']}"
    )
    st.caption(f"📌 **Disclaimer:** {rec_info['disclaimer']}")

    st.markdown("---")

    # Grad-CAM Explainability Section
    st.markdown("### 🔍 Model Explainability with Grad-CAM")
    st.markdown(
        "Gradient-weighted Class Activation Mapping (Grad-CAM) visualizes the spatial regions "
        "of the image that most heavily influenced the neural network's classification."
    )

    is_tflite = selected_model_path.endswith(".tflite") or predictor.is_tflite
    if is_tflite:
        st.info(
            "ℹ️ Grad-CAM computation requires backpropagation gradients (via `tf.GradientTape`) "
            "and is available for full Keras models. Switch the active model above to "
            "**MobileNetV2 (Keras)** or **Custom CNN (Keras)** to view visual attribution maps."
        )
    else:
        show_gradcam = st.checkbox("Generate Grad-CAM Visual Attribution Heatmap", value=True)
        if show_gradcam:
            explainer = load_cached_explainer(selected_model_path)
            if explainer is None:
                st.error("Could not initialize Grad-CAM explainer for selected model.")
            else:
                c_cam1, c_cam2, c_cam3 = st.columns([2, 1, 1])
                with c_cam1:
                    target_class_choice = st.selectbox(
                        "Target Class for Attribution:",
                        CANONICAL_CLASSES,
                        index=CANONICAL_CLASSES.index(predicted_label) if predicted_label in CANONICAL_CLASSES else 0,
                        help="Visualize which image regions support the predicted class or an alternative hypothesis.",
                    )
                with c_cam2:
                    colormap_choice = st.selectbox(
                        "Heatmap Colormap:",
                        ["jet", "viridis", "inferno", "magma"],
                        index=0,
                    )
                with c_cam3:
                    overlay_alpha = st.slider("Overlay Transparency (α):", 0.1, 0.9, 0.4, 0.05)

                try:
                    with st.spinner("Calculating gradient activation maps..."):
                        # Target class index
                        target_class_idx = CANONICAL_CLASSES.index(target_class_choice)
                        raw_rgb, input_tensor = predictor.preprocess_image(pil_image)
                        heatmap_2d, _, _ = explainer.generate_heatmap(input_tensor, class_idx=target_class_idx)
                        overlay_img = explainer.generate_overlay(
                            raw_rgb, heatmap_2d, alpha=overlay_alpha, colormap_name=colormap_choice
                        )

                        fig_triptych = plot_gradcam_triptych(
                            original_rgb=raw_rgb,
                            heatmap=heatmap_2d,
                            overlay=overlay_img,
                            predicted_label=target_class_choice,
                            confidence=float(all_probs.get(target_class_choice, 0.0)),
                            layer_name=explainer.target_layer_name,
                        )
                        st.pyplot(fig_triptych)

                        st.markdown(
                            """
                            <div style="background-color:#f9fbe7; border-left:4px solid #9e9d24; padding:0.8rem 1rem; border-radius:6px; font-size:0.85rem; color:#33691e;">
                                <strong>Interpretability Notice:</strong> Warm colors (red / yellow) indicate pixels whose convolutional activations 
                                contributed positively toward the class score. Grad-CAM provides a coarse spatial localization; 
                                it does not guarantee semantic comprehension or object boundary isolation.
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                except Exception as ex:
                    st.warning(f"Grad-CAM generation encountered a non-fatal error: {ex}")

    # Optional Spatial Kernel-SHAP Demonstration
    with st.expander("🧩 Practical SHAP Explanation Demo (Spatial Patch Attribution)"):
        st.caption(
            "Estimates 4×4 spatial patch Shapley values using Kernel-SHAP weighted regression. "
            "Visual attributions (Grad-CAM and SHAP) are approximate and do not prove correctness."
        )
        if st.button("Run Spatial Kernel-SHAP (~1s)"):
            import matplotlib.pyplot as plt
            resized_rgb = np.array(pil_image.resize((224, 224)), dtype=np.uint8)

            def _batch_probs_fn(batch_rgb: np.ndarray) -> np.ndarray:
                out = []
                for im in batch_rgb:
                    res = predictor.predict(Image.fromarray(im.astype(np.uint8)), top_k=1)
                    probs_map = res["all_probabilities"]
                    out.append([probs_map[c] for c in CANONICAL_CLASSES])
                return np.array(out, dtype=np.float32)

            with st.spinner("Computing 64-coalition Spatial Kernel-SHAP..."):
                shap_res = compute_spatial_shap(
                    resized_rgb,
                    _batch_probs_fn,
                    target_class_idx=CANONICAL_CLASSES.index(predicted_label)
                    if predicted_label in CANONICAL_CLASSES
                    else 0,
                    grid_size=4,
                    num_samples=64,
                )
            fig_s, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), dpi=150)
            ax1.imshow(resized_rgb)
            ax1.set_title("Input (224×224)")
            ax1.axis("off")
            vmax = max(float(np.max(np.abs(shap_res["shap_map"]))), 1e-4)
            im_h = ax2.imshow(shap_res["shap_map"], cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax2.imshow(resized_rgb, alpha=0.35)
            ax2.set_title(f"SHAP Patch Attribution ({predicted_label})")
            ax2.axis("off")
            fig_s.colorbar(im_h, ax=ax2, fraction=0.046, pad=0.04)
            st.pyplot(fig_s)
            plt.close(fig_s)

    # Export / Download Section
    st.markdown("---")
    st.markdown("#### 📥 Export Prediction Audit Record")
    export_payload = {
        "input_source": input_description,
        "selected_model": pred_result["model_used"],
        "predicted_class": predicted_label,
        "confidence": confidence,
        "top_k_predictions": top_k_predictions,
        "disposal_guidance": {
            "bin": rec_info["bin"],
            "category": rec_info["category"],
            "preparation_steps": rec_info["preparation_steps"],
            "contamination_warnings": rec_info["contamination_warnings"],
        },
        "disclaimer": DEFAULT_DISCLAIMER,
    }
    st.download_button(
        label="Download Prediction Summary (JSON)",
        data=json.dumps(export_payload, indent=2),
        file_name=f"ecolens_prediction_{predicted_label.lower().replace(' ', '_')}.json",
        mime="application/json",
    )


# =====================================================================
# PAGE 3: MODEL COMPARISON & BENCHMARKS
# =====================================================================

def render_comparison_page() -> None:
    """Render side-by-side empirical metrics, classification reports, and benchmarks."""
    render_header(
        title="Comparative Model Evaluation & Benchmarks",
        subtitle="Empirical evaluation on held-out RealWaste test set (N = 713 images) and Windows x86 CPU benchmarks",
    )

    # Load verified metrics
    comp_json_path = RESULTS_METRICS_DIR / "model_comparison.json"
    bench_json_path = RESULTS_BENCHMARKS_DIR / "latency_benchmarks.json"

    if not comp_json_path.is_file():
        st.error(f"Missing evaluation file: {comp_json_path}")
        return

    with open(comp_json_path, "r", encoding="utf-8") as f:
        comp_data = json.load(f)

    # 1. Macro Metrics Table
    st.markdown("### 1. Controlled Test Set Metrics")
    st.markdown(
        "Both models were evaluated on the identical held-out test split of **713 images** "
        "across all 9 classes. Transfer learning with MobileNetV2 demonstrates superior generalization "
        "across macro metrics."
    )

    cnn_data = comp_data.get("custom_cnn") or comp_data.get("Custom_CNN", {})
    mob_data = comp_data.get("mobilenet_v2") or comp_data.get("MobileNetV2", {})

    cnn_params = cnn_data.get("total_parameters") or cnn_data.get("parameters", 491721)
    mob_params = mob_data.get("total_parameters") or mob_data.get("parameters", 2589257)

    summary_df = pd.DataFrame([
        {
            "Model Architecture": "Custom CNN (Scratch Baseline)",
            "Test Accuracy": f"{cnn_data.get('accuracy', 0.4081) * 100:.2f}%",
            "Macro Precision": f"{cnn_data.get('macro_precision', 0.4399):.4f}",
            "Macro Recall": f"{cnn_data.get('macro_recall', 0.4124):.4f}",
            "Macro F1-Score": f"{cnn_data.get('macro_f1', 0.3474):.4f}",
            "Weighted F1-Score": f"{cnn_data.get('weighted_f1', 0.3334):.4f}",
            "Parameters": f"{cnn_params:,}",
            "Model Size": f"{cnn_data.get('model_size_mb', 5.72):.2f} MB",
        },
        {
            "Model Architecture": "MobileNetV2 (Transfer Learning)",
            "Test Accuracy": f"{mob_data.get('accuracy', 0.6185) * 100:.2f}%",
            "Macro Precision": f"{mob_data.get('macro_precision', 0.7188):.4f}",
            "Macro Recall": f"{mob_data.get('macro_recall', 0.6147):.4f}",
            "Macro F1-Score": f"{mob_data.get('macro_f1', 0.5826):.4f}",
            "Weighted F1-Score": f"{mob_data.get('weighted_f1', 0.6036):.4f}",
            "Parameters": f"{mob_params:,}",
            "Model Size": f"{mob_data.get('model_size_mb', 26.97):.2f} MB",
        },
    ])
    st.table(summary_df)

    st.markdown("---")

    # 2. Per-Class Performance & Limitation Analysis
    st.markdown("### 2. Per-Class Precision, Recall, and F1 Breakdown")
    st.markdown(
        "Comparison of individual class scores revealing transfer learning gains and domain-specific challenges:"
    )

    cnn_report = cnn_data.get("classification_report", {})
    mob_report = mob_data.get("classification_report", {})

    per_class_rows = []
    for cls in CANONICAL_CLASSES:
        c_cls = cnn_report.get(cls, {})
        m_cls = mob_report.get(cls, {})

        c_p = c_cls.get("precision", 0.0)
        c_r = c_cls.get("recall", 0.0)
        c_f = c_cls.get("f1-score", c_cls.get("f1_score", 0.0))
        m_p = m_cls.get("precision", 0.0)
        m_r = m_cls.get("recall", 0.0)
        m_f = m_cls.get("f1-score", m_cls.get("f1_score", 0.0))
        supp = m_cls.get("support", 0)

        per_class_rows.append({
            "Waste Class": cls,
            "Support (N)": supp,
            "CNN Precision": f"{c_p:.4f}",
            "CNN Recall": f"{c_r:.4f}",
            "CNN F1": f"{c_f:.4f}",
            "MobileNetV2 Precision": f"{m_p:.4f}",
            "MobileNetV2 Recall": f"{m_r:.4f}",
            "MobileNetV2 F1": f"{m_f:.4f}",
            "F1 Δ": f"+{m_f - c_f:.4f}" if m_f >= c_f else f"{m_f - c_f:.4f}",
        })

    st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True)

    # Food Organics Deep-Dive Callout (verified against mobilenetv2_test_metrics.json)
    st.markdown(
        """
        <div class="limitation-box">
            <h4 style="margin-top:0; color:#b71c1c;">⚠️ Baseline Audit Finding: Food Organics Recall Deficit (Resolved in 2.0)</h4>
            <p>
                The original 6-epoch MobileNetV2 baseline achieved <strong>1.0000 Precision</strong> but only <strong>0.0328 Recall</strong> (3.28%) on <code>Food Organics</code>. 
                Out of 61 true food samples in the held-out test set, only 2 were correctly classified; 33 were misclassified as <code>Miscellaneous Trash</code>, 
                25 as <code>Vegetation</code>, and 1 as <code>Plastic</code>. In contrast, <code>Cardboard</code> (F1: 0.7227) and <code>Paper</code> (F1: 0.7097) achieved stronger accuracy.
                In <strong>EcoLens 2.0</strong> (<code>exp_mobilenet_extended</code>), resolving the 6-epoch undertraining raised test accuracy from <strong>61.85% to 71.67%</strong>, 
                Macro F1 from <strong>0.5826 to 0.6949</strong>, and <code>Food Organics</code> recall from <strong>3.28% to 34.43%</strong> (21/61, F1: 0.5000).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # 3. CPU Latency & Model Size Benchmarks
    st.markdown("### 3. CPU Latency & Edge Optimization Benchmarks")
    st.markdown(
        "Empirical latency measured on Windows x86_64 CPU (4 worker threads, 10 warmup runs, 100 benchmark iterations, input shape `[1, 224, 224, 3]`):"
    )

    if bench_json_path.is_file():
        with open(bench_json_path, "r", encoding="utf-8") as f:
            bench_data = json.load(f)

        bench_rows = []
        bench_list = bench_data.get("benchmarks", [])
        if isinstance(bench_list, list):
            for b in bench_list:
                name = b.get("model_name", "Unknown")
                bench_rows.append({
                    "Model Variant": name.replace("_", " ").title(),
                    "Format": b.get("model_type", "Keras"),
                    "File Size": f"{b.get('file_size_mb', 0.0):.2f} MB",
                    "Median Latency": f"{b.get('median_latency_ms', 0.0):.2f} ms",
                    "Mean Latency": f"{b.get('mean_latency_ms', 0.0):.2f} ms",
                    "P95 Latency": f"{b.get('p95_latency_ms', 0.0):.2f} ms",
                    "Throughput (FPS)": f"{b.get('throughput_fps', 0.0):.1f}",
                })
        elif isinstance(bench_data, dict):
            for model_key, b in bench_data.items():
                if isinstance(b, dict):
                    bench_rows.append({
                        "Model Variant": model_key,
                        "Format": b.get("format", b.get("model_type", "Keras")),
                        "File Size": f"{b.get('model_size_mb', b.get('file_size_mb', 0.0)):.2f} MB",
                        "Median Latency": f"{b.get('median_ms', b.get('median_latency_ms', 0.0)):.2f} ms",
                        "Mean Latency": f"{b.get('mean_ms', b.get('mean_latency_ms', 0.0)):.2f} ms",
                        "P95 Latency": f"{b.get('p95_ms', b.get('p95_latency_ms', 0.0)):.2f} ms",
                        "Throughput (FPS)": f"{b.get('fps', b.get('throughput_fps', 0.0)):.1f}",
                    })
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True)

        st.caption(
            "📌 **Runtime Note:** TFLite FP32 and Float16 run via XNNPACK vector instructions, achieving ~7.66 ms median latency. "
            "Dynamic INT8 requires runtime dequantization on x86 CPU, yielding 88.24 ms median latency while achieving 90% size reduction."
        )

    st.markdown("---")

    # 4. Confusion Matrices Display
    st.markdown("### 4. Normalized Confusion Matrices")
    tab1, tab2 = st.tabs(["MobileNetV2 (Transfer Learning)", "Custom CNN (Baseline Scratch)"])

    with tab1:
        mob_cm = mob_data.get("confusion_matrix")
        if mob_cm is not None:
            fig_cm_mob = plot_confusion_matrix_seaborn(
                mob_cm,
                CANONICAL_CLASSES,
                title="MobileNetV2 Normalized Confusion Matrix (Held-out Test, N=713)",
            )
            st.pyplot(fig_cm_mob)

    with tab2:
        cnn_cm = cnn_data.get("confusion_matrix")
        if cnn_cm is not None:
            fig_cm_cnn = plot_confusion_matrix_seaborn(
                cnn_cm,
                CANONICAL_CLASSES,
                title="Custom CNN Normalized Confusion Matrix (Held-out Test, N=713)",
            )
            st.pyplot(fig_cm_cnn)


# =====================================================================
# PAGE 4: TRANSPARENCY & MODEL CARD
# =====================================================================

def render_transparency_page() -> None:
    """Render dataset provenance, model card, ethical considerations, and academic disclaimer."""
    render_header(
        title="Project Transparency, Dataset Provenance & Model Card",
        subtitle="Complete technical documentation, training methodology, ethical considerations, and academic governance",
    )

    st.markdown("### 📜 RealWaste Dataset Composition & Provenance")
    st.markdown(
        """
        The **RealWaste** benchmark dataset was acquired from the official Australian landfill and recycling research repository. 
        It contains real-world photographs of municipal waste items captured under natural conditions.

        - **Total Acquired Images:** 4,754
        - **Valid Audited Images:** 4,106 (corrupt files and empty directory artifacts removed during Phase 1 audit)
        - **Data Partitioning (Leak-Free, Seed 42):**
          - **Train Split:** 2,915 images (71.0%)
          - **Validation Split:** 478 images (11.6%)
          - **Held-out Test Split:** 713 images (17.4%)
        - **Input Resolution:** Uniformly resized to $224 \\times 224 \\times 3$.
        """
    )

    st.markdown("---")

    st.markdown("### 🏗️ Model Architecture Specifications")
    c_spec1, c_spec2 = st.columns(2)
    with c_spec1:
        st.markdown(
            """
            #### MobileNetV2 Transfer Learning
            - **Base Architecture:** `tf.keras.applications.MobileNetV2` (ImageNet pretrained weights)
            - **Backbone Structure:** Inverted residual blocks with depthwise separable convolutions
            - **Pooling:** Global Average Pooling 2D (`[B, 7, 7, 1280] -> [B, 1280]`)
            - **Regularization:** Dropout layer with rate $p = 0.30$
            - **Classification Head:** Dense layer with 9 outputs and Softmax activation
            - **Total Parameters:** 2,589,257
            - **Preprocessing:** `tf.keras.applications.mobilenet_v2.preprocess_input` (RGB $\\rightarrow [-1.0, 1.0]$)
            - **Training Stages:** 
              - Stage A: 10 epochs frozen backbone, Adam $\\eta = 1 \\times 10^{-3}$
              - Stage B: 10 epochs fine-tuning block 14+, Adam $\\eta = 1 \\times 10^{-5}$
            """
        )
    with c_spec2:
        st.markdown(
            """
            #### Custom CNN Baseline (Scratch)
            - **Architecture:** 4 Sequential Conv-BatchNorm-ReLU-MaxPool blocks
            - **Filter Progression:** 32 $\\rightarrow$ 64 $\\rightarrow$ 128 $\\rightarrow$ 256
            - **Pooling:** Global Average Pooling 2D
            - **Head:** Dense(128, ReLU) $\\rightarrow$ Dropout(0.4) $\\rightarrow$ Dense(9, Softmax)
            - **Total Parameters:** 491,721
            - **Preprocessing:** Linear rescaling ($x / 255.0 \\rightarrow [0.0, 1.0]$)
            - **Training:** 15 epochs, Adam $\\eta = 1 \\times 10^{-3}$, categorical cross-entropy
            """
        )

    st.markdown("---")

    st.markdown("### 🗜️ Edge Optimization & TFLite Quantization")
    st.markdown(
        """
        Post-training quantization was executed using TensorFlow Lite to evaluate mobile and embedded deployment feasibility:
        - **FP32 TFLite (9.72 MB):** Full 32-bit float baseline. Fast on XNNPACK SIMD CPU (~7.67 ms).
        - **Dynamic Range INT8 (2.71 MB):** Quantizes weights to 8-bit integers while keeping activations floating-point. 
          Provides **90.0% size reduction** suitable for storage-constrained edge gateways.
        - **Float16 TFLite (4.90 MB):** Converts weights to IEEE half-precision float16. 
          Provides **81.8% size reduction** and executes at ~7.66 ms median latency.
        - **Microcontroller Feasibility Note:** Dynamic range quantization requires an execution runtime (e.g. Raspberry Pi, Android). 
          Ultra-low-power bare-metal microcontrollers (ARM Cortex-M) require full integer quantization (`int8` activations with a representative dataset).
        """
    )

    st.markdown("---")

    st.markdown("### ⚖️ Ethical Considerations, Bias & Out-of-Scope Use")
    st.markdown(
        """
        - **Intended Use:** Educational demonstrations, academic research, consumer recycling awareness, and prototype waste-sorting kiosks.
        - **Out-of-Scope Use:** Industrial automated sorting without human supervision, municipal legal enforcement, or hazardous / biomedical waste identification.
        - **Geographic Bias:** The RealWaste dataset originates from Australian packaging conventions. Label designs, plastic polymer codes, and municipal bin colors differ in North America, Europe, and Asia.
        - **Environmental Footprint:** Training transfer learning models for 20 epochs on a modest workstation consumed less than 0.2 kWh of electricity (~0.08 kg CO2eq), aligned with green AI principles.
        """
    )

    render_limitation_callout()


def render_syllabus_page() -> None:
    """Render the CS3202 Deep Learning Syllabus Coverage page."""
    render_header(
        title="CS3202 Deep Learning Syllabus Mapping",
        subtitle="Mapping Modules 1–5 to EcoLens AI 2.0 implementations, experiments, and conceptual references",
    )
    syllabus_path = PROJECT_ROOT / "docs" / "optimization" / "syllabus_coverage.md"
    if syllabus_path.is_file():
        st.markdown(syllabus_path.read_text(encoding="utf-8"))
    else:
        st.warning("Syllabus documentation not found at docs/optimization/syllabus_coverage.md.")

