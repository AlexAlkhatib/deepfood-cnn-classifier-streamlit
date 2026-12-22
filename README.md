# 🍽️ Deep Food — Classification d'images alimentaires

Application Streamlit qui identifie un plat sur une photo. Elle utilise **EfficientNetV2B0** pré-entraîné sur ImageNet, puis adapté au dataset **Food-101** (101 catégories, sous-ensemble de 10 % pour l'entraînement et 10 % pour la validation).

## Lancement local

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://deepfood-cnn-classifier.streamlit.app

## Déploiement sur Streamlit Community Cloud

1. Pousser `streamlit_app.py` et `requirements.txt` dans le dépôt.
2. Cliquer sur **Reboot** dans Streamlit Cloud.

Attention : le téléchargement de Food-101 (plusieurs Go) et l'entraînement sur processeur prennent beaucoup de temps. Le démarrage peut être long ou dépasser les limites de la ressource gratuite.
