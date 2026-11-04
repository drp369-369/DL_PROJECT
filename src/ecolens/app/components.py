"""Reusable UI Components and Utilities for EcoLens AI Streamlit Application.

Provides elevated CSS styling injection, hero headers, sidebar branding,
defensive image input validation, warning callouts, and layout helpers.
"""

import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image, UnidentifiedImageError
import streamlit as st


# Maximum allowed upload size: 10 Megabytes
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/jpg"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def apply_custom_styles() -> None:
    """Inject elevated, modern, world-class CSS styling for EcoLens AI."""
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">

        <style>
        /* ------------------------------------------------------------------
           CSS Reset & Root Design Tokens
        ------------------------------------------------------------------ */
        :root {
            --font-display: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-body: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;

            /* Environmental Luxury Palette */
            --emerald-900: #064e3b;
            --emerald-800: #065f46;
            --emerald-700: #047857;
            --emerald-600: #059669;
            --emerald-500: #10b981;
            --emerald-400: #34d399;
            --emerald-100: #d1fae5;
            --emerald-50:  #ecfdf5;

            /* Slate & Neutrals */
            --slate-900: #0f172a;
            --slate-800: #1e293b;
            --slate-700: #334155;
            --slate-600: #475569;
            --slate-400: #94a3b8;
            --slate-200: #e2e8f0;
            --slate-100: #f1f5f9;
            --slate-50:  #f8fafc;

            /* Status & Accents */
            --amber-600: #d97706;
            --amber-50:  #fffbeb;
            --rose-600:  #e11d48;
            --rose-50:   #fff1f2;
            --blue-600:  #2563eb;
            --blue-50:   #eff6ff;
        }

        html, body, [class*="css"] {
            font-family: var(--font-body);
            -webkit-font-smoothing: antialiased;
        }

        h1, h2, h3, h4, .font-display {
            font-family: var(--font-display) !important;
            letter-spacing: -0.025em;
        }

        /* ------------------------------------------------------------------
           Hero Header Component
        ------------------------------------------------------------------ */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background: radial-gradient(135% 100% at 5% 10%, #064e3b 0%, #065f46 45%, #047857 100%);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 18px;
            padding: 2.2rem 2.4rem;
            margin-bottom: 2rem;
            box-shadow: 0 20px 40px -15px rgba(6, 78, 59, 0.4), 0 0 0 1px rgba(16, 185, 129, 0.2);
            color: #ffffff;
            transition: all 0.3s ease;
        }

        .hero-banner::after {
            content: "";
            position: absolute;
            top: -50%;
            right: -10%;
            width: 380px;
            height: 380px;
            background: radial-gradient(circle, rgba(52, 211, 153, 0.22) 0%, rgba(6, 78, 59, 0) 70%);
            border-radius: 50%;
            pointer-events: none;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            backdrop-filter: blur(12px);
            padding: 4px 14px;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #d1fae5;
            margin-bottom: 0.8rem;
        }

        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            color: #ffffff !important;
            margin: 0;
            line-height: 1.15;
            letter-spacing: -0.03em;
        }

        .hero-subtitle {
            font-size: 1.05rem;
            color: #d1fae5 !important;
            margin-top: 0.6rem;
            margin-bottom: 0;
            line-height: 1.5;
            max-width: 820px;
            opacity: 0.95;
        }

        /* ------------------------------------------------------------------
           Modern Glassmorphic Stat Widgets
        ------------------------------------------------------------------ */
        .stat-widget {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, rgba(240, 253, 244, 0.7) 100%);
            border: 1px solid rgba(16, 185, 129, 0.2);
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 4px 16px -4px rgba(15, 23, 42, 0.05);
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
            position: relative;
            overflow: hidden;
        }

        .stat-widget:hover {
            transform: translateY(-4px);
            border-color: rgba(16, 185, 129, 0.45);
            box-shadow: 0 12px 24px -8px rgba(16, 185, 129, 0.22);
        }

        .stat-widget::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            bottom: 0;
            width: 4px;
            background: linear-gradient(180deg, var(--emerald-500) 0%, var(--emerald-700) 100%);
            border-radius: 14px 0 0 14px;
        }

        .stat-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--slate-600);
            margin-bottom: 0.35rem;
        }

        .stat-value {
            font-family: var(--font-display);
            font-size: 1.85rem;
            font-weight: 800;
            background: linear-gradient(135deg, var(--emerald-900) 0%, var(--emerald-600) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.1;
        }

        .stat-subtext {
            font-size: 0.78rem;
            color: var(--slate-600);
            margin-top: 0.3rem;
        }

        /* ------------------------------------------------------------------
           Cards & Glass Containers
        ------------------------------------------------------------------ */
        .glass-card {
            background: #ffffff;
            border: 1px solid var(--slate-200);
            border-radius: 14px;
            padding: 1.4rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px -3px rgba(15, 23, 42, 0.04);
            transition: all 0.25s ease;
        }

        .glass-card:hover {
            border-color: rgba(16, 185, 129, 0.3);
            box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.08);
        }

        .taxonomy-card {
            background: #ffffff;
            border: 1px solid var(--slate-200);
            border-radius: 14px;
            padding: 1.2rem;
            margin-bottom: 1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: all 0.25s ease;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
        }

        .taxonomy-card:hover {
            transform: translateY(-4px);
            border-color: var(--emerald-400);
            box-shadow: 0 10px 20px -6px rgba(16, 185, 129, 0.18);
        }

        .taxonomy-icon {
            font-size: 2rem;
            margin-bottom: 0.5rem;
            display: inline-block;
        }

        .bin-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 9999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.6rem;
        }

        .bin-pill-yellow {
            background-color: #fef9c3;
            color: #854d0e;
            border: 1px solid #fde047;
        }
        .bin-pill-green {
            background-color: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
        }
        .bin-pill-blue {
            background-color: #dbeafe;
            color: #1e40af;
            border: 1px solid #93c5fd;
        }
        .bin-pill-red {
            background-color: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
        }
        .bin-pill-purple {
            background-color: #f3e8ff;
            color: #6b21a8;
            border: 1px solid #d8b4fe;
        }

        /* ------------------------------------------------------------------
           Hero Prediction Card
        ------------------------------------------------------------------ */
        .prediction-hero-card {
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.06);
            border: 2px solid;
            transition: all 0.3s ease;
        }

        .pred-high {
            background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
            border-color: var(--emerald-500);
        }

        .pred-med {
            background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
            border-color: var(--amber-600);
        }

        .pred-low {
            background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
            border-color: var(--rose-600);
        }

        .prediction-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.74rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.5rem;
        }

        .badge-high {
            background-color: #d1fae5;
            color: var(--emerald-900);
            border: 1px solid var(--emerald-400);
        }
        .badge-med {
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
        }
        .badge-low {
            background-color: #ffe4e6;
            color: #9f1239;
            border: 1px solid #fda4af;
        }

        .pred-title {
            font-family: var(--font-display);
            font-size: 2.4rem;
            font-weight: 800;
            margin: 0.2rem 0;
            letter-spacing: -0.03em;
            line-height: 1.1;
        }

        /* ------------------------------------------------------------------
           Limitation Callouts & Warnings
        ------------------------------------------------------------------ */
        .limitation-box {
            background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
            border-left: 5px solid var(--amber-600);
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin: 1.2rem 0;
            color: #78350f;
            box-shadow: 0 4px 12px rgba(217, 119, 6, 0.08);
            font-size: 0.92rem;
            line-height: 1.5;
        }

        /* ------------------------------------------------------------------
           Custom UI Elements & Streamlit Tweaks
        ------------------------------------------------------------------ */
        /* Make file uploader look sleek */
        [data-testid="stFileUploadDropzone"] {
            border: 2px dashed rgba(16, 185, 129, 0.35) !important;
            border-radius: 14px !important;
            background-color: #fafbfc !important;
            transition: all 0.25s ease !important;
        }
        [data-testid="stFileUploadDropzone"]:hover {
            border-color: var(--emerald-600) !important;
            background-color: #ecfdf5 !important;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0 !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 8px 18px !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: rgba(16, 185, 129, 0.1) !important;
            color: var(--emerald-700) !important;
            border-bottom: 2px solid var(--emerald-600) !important;
        }

        /* Footer */
        .footer-container {
            margin-top: 3.5rem;
            padding: 1.8rem 0;
            border-top: 1px solid var(--slate-200);
            text-align: center;
            color: var(--slate-600);
            font-size: 0.85rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(
    title: str = "EcoLens AI — Smart Waste Classification",
    subtitle: str = "Explainable Deep Learning & Intelligent Recycling Assistant (CS3202 Semester V)",
    badge_text: str = "🌿 CS3202 DEEP LEARNING &bull; SEMESTER V ACADEMIC PROJECT",
) -> None:
    """Render the elevated hero header with glowing gradient backdrop."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge_text}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def validate_uploaded_image(
    uploaded_file: Any,
) -> Tuple[bool, Optional[Image.Image], Optional[str]]:
    """Validate uploaded file size, format, and structure.

    Args:
        uploaded_file: Streamlit UploadedFile object or None.

    Returns:
        Tuple of (is_valid, PIL_image_or_none, error_message_or_none).
    """
    if uploaded_file is None:
        return False, None, "No file uploaded."

    # Verify file extension
    file_ext = Path(uploaded_file.name).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        return (
            False,
            None,
            f"Unsupported file format '{file_ext}'. Allowed formats: JPG, JPEG, PNG.",
        )

    # Verify file size
    if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
        size_mb = uploaded_file.size / (1024 * 1024)
        return (
            False,
            None,
            f"File size ({size_mb:.2f} MB) exceeds maximum permissible threshold of 10 MB.",
        )

    # Verify image integrity and dimensions
    try:
        file_bytes = uploaded_file.getvalue()
        if len(file_bytes) == 0:
            return False, None, "Uploaded file is empty (0 bytes)."

        img = Image.open(io.BytesIO(file_bytes))
        img.verify()  # Fast structural verification

        # Reopen for actual RGB decoding (verify invalidates descriptor)
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        w, h = img.size

        if w < 10 or h < 10:
            return (
                False,
                None,
                f"Image resolution ({w}x{h}) is too small. Minimum required dimension is 10x10 pixels.",
            )

        if w > 8000 or h > 8000:
            return (
                False,
                None,
                f"Image resolution ({w}x{h}) exceeds maximum permitted dimension of 8000x8000 pixels.",
            )

        return True, img, None

    except (UnidentifiedImageError, OSError, ValueError) as err:
        return (
            False,
            None,
            f"Corrupt or unreadable image file: {err}. Please provide a valid JPEG or PNG photograph.",
        )


def render_limitation_callout(
    message: Optional[str] = None,
) -> None:
    """Display modern academic/deployment limitation callout."""
    default_msg = (
        "<strong>Academic Prototype Notice:</strong> EcoLens AI is an educational research prototype "
        "trained on the RealWaste benchmark. MobileNetV2 achieves <strong>61.85% test accuracy</strong> with a known low recall "
        "(3.28%) on <code>Food Organics</code> due to organic/vegetative packaging overlap. Always verify critical sorting decisions manually."
    )
    st.markdown(
        f"""
        <div class="limitation-box">
            <span style="font-size:1.1rem; margin-right:6px;">⚠️</span>{message or default_msg}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render elevated footer with academic provenance."""
    st.markdown(
        """
        <div class="footer-container">
            <strong style="color:#065f46; font-size:0.95rem;">EcoLens AI</strong> &bull; Explainable Smart Waste Classification & Intelligent Recycling Assistant<br>
            <span style="font-size:0.8rem; color:#64748b;">
                CS3202 Deep Learning Course Project (Semester V) &bull; Built with TensorFlow 2.15, Streamlit & RealWaste Benchmark
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
