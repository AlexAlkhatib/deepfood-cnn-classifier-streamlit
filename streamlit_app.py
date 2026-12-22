# ============================================================
# 🍽️ DEEP FOOD - APPLICATION STREAMLIT
# Classification d'images alimentaires avec EfficientNetV2B0
# Modèle pré-entraîné sur ImageNet (1 000 classes)
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deep Food",
    page_icon="🍽️",
    layout="wide"
)

IMG_SIZE = 224


# ============================================================
# 2. CHARGEMENT DU MODÈLE PRÉ-ENTRAÎNÉ
# ============================================================

@st.cache_resource
def load_model():

    # EfficientNetV2B0 pré-entraîné sur ImageNet.
    # Le prétraitement des pixels est intégré au modèle :
    # les images restent dans l'intervalle 0-255.
    model = tf.keras.applications.EfficientNetV2B0(
        include_top=True,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    return model


# ============================================================
# 3. PRÉTRAITEMENT DES IMAGES UTILISATEUR
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # EfficientNetV2 utilise ici son prétraitement intégré.
    # Les pixels restent donc dans l'intervalle 0-255.

    return image_array


# ============================================================
# 4. PRÉDICTION
# ============================================================

def predict_food(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # Traduction des indices en noms de classes ImageNet
    decoded = tf.keras.applications.efficientnet_v2.decode_predictions(
        predictions,
        top=5
    )[0]

    predicted_class = decoded[0][1]
    confidence = float(decoded[0][2]) * 100

    top_results = pd.DataFrame({
        "Aliment": [
            name for _, name, _ in decoded
        ],
        "Probabilité (%)": [
            float(prob) * 100
            for _, _, prob in decoded
        ]
    })

    return predicted_class, confidence, top_results


# ============================================================
# 5. TITRE ET INTRODUCTION
# ============================================================

st.title("🍽️ Deep Food")

st.subheader(
    "Reconnaissance intelligente des plats"
)

st.write(
    "Deep Food utilise le Deep Learning pour identifier "
    "les aliments présents dans une image grâce à "
    "EfficientNetV2B0 pré-entraîné sur ImageNet."
)


# ============================================================
# 6. MENU LATÉRAL
# ============================================================

st.sidebar.title("🍽️ Deep Food")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Reconnaissance d'un plat",
        "À propos du projet"
    ]
)


# ============================================================
# 7. CHARGEMENT DU MODÈLE
# ============================================================

if "deep_food_model" not in st.session_state:

    with st.spinner(
        "Chargement du modèle EfficientNetV2B0..."
    ):

        try:
            model = load_model()

            st.session_state.deep_food_model = model

        except Exception as e:
            st.error(
                f"Impossible de charger le modèle : {e}"
            )
            st.stop()

model = st.session_state.deep_food_model


# ============================================================
# 8. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans Deep Food ! 👋")

    st.write("""
    Deep Food est une application de classification d'images
    alimentaires basée sur le Deep Learning.

    Elle utilise **EfficientNetV2B0**, un réseau de neurones
    pré-entraîné sur **ImageNet**, qui contient 1 000 classes
    dont de nombreux plats : pizza, hamburger, glace, hot-dog,
    gâteau au chocolat, etc.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Classes", "1 000")
    col2.metric("Architecture", "EfficientNetV2B0")
    col3.metric("État du modèle", "Prêt")

    st.success(
        "Le modèle est prêt ! Tu peux maintenant importer "
        "une photo pour reconnaître un plat."
    )

    st.subheader("Exemples de classes")

    st.write(
        "Pizza, cheeseburger, hot-dog, ice cream, "
        "chocolate cake, bagel, pretzel, guacamole, "
        "french fries, spaghetti..."
    )


# ============================================================
# 9. PAGE RECONNAISSANCE
# ============================================================

elif page == "Reconnaissance d'un plat":

    st.header("🔍 Identifier un plat")

    uploaded_image = st.file_uploader(
        "Importer une image alimentaire",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        try:
            image = Image.open(
                uploaded_image
            ).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Image importée")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:
                st.subheader("Résultat de la prédiction")

                if st.button(
                    "🍽️ Identifier le plat",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyse de l'image..."
                    ):

                        predicted_class, confidence, top_results = (
                            predict_food(
                                model,
                                image
                            )
                        )

                    st.success(
                        f"Plat identifié : {predicted_class}"
                    )

                    st.metric(
                        "Confiance du modèle",
                        f"{confidence:.2f} %"
                    )

                    st.progress(
                        min(confidence / 100, 1.0)
                    )

                    st.subheader(
                        "Top 5 des prédictions"
                    )

                    st.dataframe(
                        top_results,
                        use_container_width=True,
                        hide_index=True
                    )

                    fig, ax = plt.subplots(
                        figsize=(8, 4)
                    )

                    ax.barh(
                        top_results["Aliment"][::-1],
                        top_results["Probabilité (%)"][::-1]
                    )

                    ax.set_xlabel("Probabilité (%)")
                    ax.set_title(
                        "Les 5 classes les plus probables"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

        except Exception as e:
            st.error(
                f"Erreur lors du traitement de l'image : {e}"
            )


# ============================================================
# 10. PAGE À PROPOS
# ============================================================

elif page == "À propos du projet":

    st.header("📚 À propos de Deep Food")

    st.write("""
    Ce projet utilise le dataset **ImageNet**, qui contient
    1 000 classes d'objets, dont de nombreux aliments.

    Le modèle utilisé est **EfficientNetV2B0**.

    Le processus comprend plusieurs étapes :

    1. Chargement d'EfficientNetV2B0 pré-entraîné sur ImageNet.
    2. Redimensionnement de l'image à 224 × 224 pixels.
    3. Prétraitement intégré au modèle.
    4. Prédiction des probabilités pour les 1 000 classes.
    5. Affichage des 5 classes les plus probables.
    """)

    st.subheader("Informations sur le modèle")

    st.write("Nombre de classes : 1 000")
    st.write("Architecture : EfficientNetV2B0")
    st.write("Dataset : ImageNet")
    st.write("Taille des images : 224 × 224 pixels")
    st.write("Type de tâche : classification multiclasse")

    st.info(
        "Les prédictions sont des estimations du modèle. "
        "Une confiance élevée ne garantit pas que le plat "
        "a été correctement identifié."
    )
