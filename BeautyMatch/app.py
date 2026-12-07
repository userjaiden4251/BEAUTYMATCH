
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import io

from PIL import Image
from pathlib import Path

from face_model import predict_face_shape
from skin_model import analyze_skin_profile
from recommender import recommend_products

# --------------------------------------------------
# APP SETUP
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PRODUCT_PATH = BASE_DIR / "makeup_products.csv"

st.set_page_config(
    page_title="BeautyMatch AI",
    page_icon="💄",
    layout="wide"
)

st.title("💄 BeautyMatch AI")
st.subheader("Your personalized AI makeup assistant")

st.write(
    "Upload a selfie to analyze your face shape and skin profile, "
    "then discover makeup recommendations tailored to you."
)

# --------------------------------------------------
# LOAD PRODUCT DATA
# --------------------------------------------------

@st.cache_data
def load_products():
    return pd.read_csv(PRODUCT_PATH)

products = load_products()

# --------------------------------------------------
# IMAGE UPLOAD AND ANALYSIS
# --------------------------------------------------

st.header("1. Upload Your Selfie")

uploaded_image = st.file_uploader(
    "Upload a clear, front-facing photo",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:

    image_bytes = uploaded_image.getvalue()
    image_key = hashlib.md5(image_bytes).hexdigest()

    # Analyze only when a new photo is uploaded
    if st.session_state.get("analysis_key") != image_key:

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image_array = np.array(image)

        with st.spinner("Analyzing your photo..."):

            try:
                face_shape = predict_face_shape(image_array)
                face_error = None
            except Exception as e:
                face_shape = None
                face_error = str(e)

            try:
                skin_profile = analyze_skin_profile(image_array)
                skin_error = None
            except Exception as e:
                skin_profile = None
                skin_error = str(e)

        st.session_state["analysis_key"] = image_key
        st.session_state["face_shape"] = face_shape
        st.session_state["skin_profile"] = skin_profile
        st.session_state["face_error"] = face_error
        st.session_state["skin_error"] = skin_error

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    st.image(
        image,
        caption="Your uploaded selfie",
        width=350
    )

    face_shape = st.session_state.get("face_shape")
    skin_profile = st.session_state.get("skin_profile")

    # --------------------------------------------------
    # FACE AND SKIN RESULTS
    # --------------------------------------------------

    st.header("2. Your Beauty Profile")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Face Shape")

        if face_shape:
            st.success(face_shape)
        else:
            st.warning("Could not identify a face shape.")

            if st.session_state.get("face_error"):
                st.caption(st.session_state["face_error"])

    with col2:
        st.subheader("Skin Profile")

        if skin_profile:
            st.success("Skin analysis complete")
            st.write(
                "**Estimated skin tone:**",
                skin_profile["skin_tone"]
            )
            st.write(
                "**Estimated undertone:**",
                skin_profile["undertone"]
            )
            st.write(
                "**Estimated color (RGB):**",
                skin_profile["rgb"]
            )
        else:
            st.warning("Could not estimate your skin profile.")

            if st.session_state.get("skin_error"):
                st.caption(st.session_state["skin_error"])

    # --------------------------------------------------
    # USER PREFERENCES
    # --------------------------------------------------

    st.header("3. Your Makeup Preferences")

    col1, col2 = st.columns(2)

    with col1:
        category = st.selectbox(
            "Product Category",
            [
                "All",
                "Foundation",
                "Concealer",
                "Blush",
                "Lipstick",
                "Lip Gloss",
                "Mascara"
            ]
        )

        finish = st.selectbox(
            "Preferred Finish",
            [
                "Any",
                "Matte",
                "Dewy",
                "Natural",
                "Satin",
                "Velvet",
                "Shimmer",
                "Metallic",
                "Radiant",
                "Glossy"
            ]
        )

    with col2:
        coverage = st.selectbox(
            "Preferred Coverage",
            [
                "Any",
                "Sheer",
                "Light",
                "Medium",
                "Full",
                "Buildable"
            ]
        )

        max_price = st.slider(
            "Maximum Price ($)",
            min_value=5,
            max_value=150,
            value=50,
            step=5
        )

    # --------------------------------------------------
    # PERSONALIZED RECOMMENDATIONS
    # --------------------------------------------------

    st.header("4. Your Personalized Recommendations")

    if skin_profile:

        recommendations = recommend_products(
            products=products,
            skin_profile=skin_profile,
            category=category,
            finish=finish,
            coverage=coverage,
            max_price=max_price,
            top_n=5
        )

        if recommendations.empty:

            st.warning(
                "No products matched these preferences. "
                "Try increasing your budget or changing your filters."
            )

        else:

            st.write(
                f"Here are your top {len(recommendations)} recommendations."
            )

            st.caption(
                "Match scores are prototype ranking scores, not "
                "probabilities or guarantees of a perfect shade match."
            )

            for rank, (_, product) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                st.divider()

                st.subheader(
                    f"{rank}. {product['product_name']}"
                )

                st.write(
                    f"**Brand:** {product['brand']}"
                )

                st.write(
                    f"**Shade:** {product['shade_name']}"
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Price",
                        f"${product['price_usd']:.2f}"
                    )

                with col2:
                    st.metric(
                        "Rating",
                        f"{product['rating']}/5"
                    )

                with col3:
                    st.metric(
                        "Match Score",
                        f"{product['match_score']:.1f}/100"
                    )

                description = product.get("description")

                if pd.notna(description):
                    st.write(description)

                source_url = product.get("source_url")

                if pd.notna(source_url) and str(source_url).startswith("http"):
                    st.markdown(
                        f"[View Product]({source_url})"
                    )

    else:
        st.info(
            "Personalized product recommendations require a successful "
            "skin profile analysis. Please upload another clear photo."
        )

    # --------------------------------------------------
    # DISCLAIMER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "BeautyMatch AI is a prototype. Skin tone and undertone estimates "
        "can be affected by lighting, camera settings, and makeup. "
        "Product information and shade compatibility depend on the "
        "underlying dataset and should be independently verified."
    )

else:

    st.info(
        "Upload a selfie above to get started with your personalized "
        "BeautyMatch experience."
    )
