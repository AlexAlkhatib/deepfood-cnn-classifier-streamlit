# ============================================================
# 🍽️ DEEP FOOD - APPLICATION STREAMLIT
# Classification d'images alimentaires avec EfficientNetV2B0
# Entraînement automatique avec Food-101
# ============================================================

import streamlit as st
import tensorflow as tf
import tensorflow_datasets as tfds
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
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


# ============================================================
# 2. PRÉPARATION DU DATASET FOOD-101
# ============================================================

@st.cache_resource
def load_food_dataset():

    # Chargement d'un sous-ensemble de Food-101
    (train_ds, val_ds), info = tfds.load(
        "food101",
        split=[
            "train[:10%]",
            "validation[:10%]"
        ],
        as_supervised=True,
        with_info=True
    )

    class_names = info.features["label"].names

    def preprocess(image, label):

        image = tf.image.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )

        image = tf.cast(image, tf.float32)

        return image, label

    train_ds = (
        train_ds
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        val_ds
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, class_names


# ============================================================
# 3. CRÉATION ET ENTRAÎNEMENT DU MODÈLE
# ============================================================

@st.cache_resource
def train_model(epochs):

    train_ds, val_ds, class_names = load_food_dataset()

    st.write("### Architecture EfficientNetV2B0")

    # Chargement du réseau pré-entraîné sur ImageNet
    base_model = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_preprocessing=True
    )

    # Première étape : extraction de caractéristiques
    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = base_model(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        len(class_names),
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Arrêt anticipé si la validation ne progresse plus
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        )
    ]

    # Première phase d'entraînement
    initial_epochs = max(1, epochs - 1)

    history_initial = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epochs,
        callbacks=callbacks,
        verbose=1
    )

    # ========================================================
    # 4. FINE-TUNING
    # ========================================================

    base_model.trainable = True

    # On ne déverrouille que les dernières couches
    fine_tune_at = max(0, len(base_model.layers) - 30)

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Les BatchNormalization restent gelées
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.00001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=1,
        callbacks=callbacks,
        verbose=1
    )

    return model, class_names, history_initial, history_fine


# ============================================================
# 5. PRÉTRAITEMENT DES IMAGES UTILISATEUR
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
# 6. PRÉDICTION
# ============================================================

def predict_food(model, image, class_names):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index]
    ) * 100

    top_indices = np.argsort(
        predictions
    )[-5:][::-1]

    top_results = pd.DataFrame({
        "Aliment": [
            class_names[i] for i in top_indices
        ],
        "Probabilité (%)": [
            float(predictions[i]) * 100
            for i in top_indices
        ]
    })

    return predicted_class, confidence, top_results


# ============================================================
# 7. TITRE ET INTRODUCTION
# ============================================================

st.title("🍽️ Deep Food")

st.subheader(
    "Reconnaissance intelligente des plats"
)

st.write(
    "Deep Food utilise le Deep Learning pour identifier "
    "les aliments présents dans une image grâce à "
    "EfficientNetV2B0 et au dataset Food-101."
)


# ============================================================
# 8. MENU LATÉRAL
# ============================================================

st.sidebar.title("🍽️ Deep Food")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Reconnaissance d'un plat",
        "Entraînement du modèle",
        "À propos du projet"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("⚙️ Paramètres")

epochs = st.sidebar.slider(
    "Nombre d'époques initiales",
    min_value=1,
    max_value=5,
    value=2
)

# ============================================================
# 9. CHARGEMENT ET ENTRAÎNEMENT AUTOMATIQUES
# ============================================================

if "deep_food_model" not in st.session_state:

    with st.spinner(
        "Chargement de Food-101 et entraînement du modèle..."
    ):

        try:
            model, class_names, history_initial, history_fine = (
                train_model(epochs)
            )

            st.session_state.deep_food_model = model
            st.session_state.deep_food_classes = class_names
            st.session_state.deep_food_history_initial = history_initial.history
            st.session_state.deep_food_history_fine = history_fine.history

        except Exception as e:
            st.error(
                f"Impossible de charger ou d'entraîner le modèle : {e}"
            )
            st.stop()

model = st.session_state.deep_food_model
class_names = st.session_state.deep_food_classes


# ============================================================
# 10. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans Deep Food ! 👋")

    st.write("""
    Deep Food est une application de classification d'images
    alimentaires basée sur le Deep Learning.

    Elle utilise **EfficientNetV2B0**, un réseau de neurones
    pré-entraîné sur ImageNet, puis adapté à la classification
    des 101 catégories du dataset Food-101.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Catégories", "101")
    col2.metric("Architecture", "EfficientNetV2B0")
    col3.metric("État du modèle", "Entraîné")

    st.success(
        "Le modèle est prêt ! Tu peux maintenant importer "
        "une photo pour reconnaître un plat."
    )

    st.subheader("Exemples de catégories")

    st.write(
        "Pizza, hamburger, sushi, glace, frites, steak, "
        "gâteau au chocolat, gaufres..."
    )


# ============================================================
# 11. PAGE RECONNAISSANCE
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
                                image,
                                class_names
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
# 12. PAGE ENTRAÎNEMENT
# ============================================================

elif page == "Entraînement du modèle":

    st.header("🧠 Entraînement d'EfficientNetV2B0")

    st.success(
        "Le modèle a été entraîné automatiquement au lancement "
        "de l'application."
    )

    initial_history = (
        st.session_state.deep_food_history_initial
    )

    fine_history = (
        st.session_state.deep_food_history_fine
    )

    train_accuracy = initial_history.get("accuracy", [])
    val_accuracy = initial_history.get("val_accuracy", [])

    train_loss = initial_history.get("loss", [])
    val_loss = initial_history.get("val_loss", [])

    st.subheader("Évolution de l'accuracy")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(train_accuracy, label="Entraînement")
    ax.plot(val_accuracy, label="Validation")

    ax.set_xlabel("Époque")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy pendant l'entraînement")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Évolution de la loss")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(train_loss, label="Entraînement")
    ax.plot(val_loss, label="Validation")

    ax.set_xlabel("Époque")
    ax.set_ylabel("Loss")
    ax.set_title("Loss pendant l'entraînement")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    if fine_history:
        st.subheader("Résultats du fine-tuning")

        col1, col2 = st.columns(2)

        col1.metric(
            "Accuracy validation",
            f"{fine_history['val_accuracy'][-1] * 100:.2f} %"
        )

        col2.metric(
            "Loss validation",
            f"{fine_history['val_loss'][-1]:.4f}"
        )


# ============================================================
# 13. PAGE À PROPOS
# ============================================================

elif page == "À propos du projet":

    st.header("📚 À propos de Deep Food")

    st.write("""
    Ce projet utilise le dataset **Food-101**, qui contient
    101 catégories alimentaires.

    Le modèle utilisé est **EfficientNetV2B0**.

    Le processus comprend plusieurs étapes :

    1. Chargement du dataset Food-101.
    2. Préparation et redimensionnement des images.
    3. Chargement d'EfficientNetV2B0 pré-entraîné sur ImageNet.
    4. Extraction des caractéristiques.
    5. Fine-tuning des dernières couches.
    6. Prédiction de la catégorie alimentaire.
    """)

    st.subheader("Informations sur le modèle")

    st.write(f"Nombre de classes : {len(class_names)}")
    st.write("Architecture : EfficientNetV2B0")
    st.write("Dataset : Food-101")
    st.write("Taille des images : 224 × 224 pixels")
    st.write("Type de tâche : classification multiclasse")

    st.info(
        "Les prédictions sont des estimations du modèle. "
        "Une confiance élevée ne garantit pas que le plat "
        "a été correctement identifié."
    )