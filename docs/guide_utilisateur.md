# Guide utilisateur

1. Lancez `uv run streamlit run app.py` et ouvrez l’adresse affichée.
2. **Accueil** affiche le statut des modèles et les métriques finales disponibles.
3. **Direct** permet de choisir un modèle et le lissage, puis d’activer la caméra avec **START**. Autorisez le navigateur à utiliser la caméra. Sur le même Mac, ouvrez l’application via localhost.
4. **Image** accepte PNG et JPEG. Après analyse, le résultat présente les landmarks, les probabilités et un téléchargement PNG.
5. **Vidéo** accepte MP4, MOV, AVI, MKV et WebM selon la capacité de décodage de PyAV. L’export MP4 contient les annotations et la piste vidéo. Le débit est basé sur la fréquence moyenne de l’entrée.
6. **Performances** lit les mesures des notebooks. Consultez le test complet pour juger l’ensemble du pipeline.
7. **Historique** filtre les prédictions, exporte en CSV et demande confirmation avant suppression. La page vidéo résume une entrée par geste observé.
8. **Collecte webcam** enregistre une capture à la demande avec son geste et les conditions choisies. Elle stocke les points et les résultats en local. Une capture manquée est conservée comme tentative pour mesurer la couverture.
