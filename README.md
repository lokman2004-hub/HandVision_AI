# HandVision AI

HandVision AI reconnaît dix gestes de la main à partir d’une image, d’une vidéo ou d’une webcam. Il teste si des points anatomiques extraits par MediaPipe suffisent à généraliser à des personnes absentes de l’entraînement. L’application et les expériences tournent sur CPU sous macOS Apple Silicon.

## Installation

Avec [UV](https://docs.astral.sh/uv/) et Python 3.11.15, depuis le dossier du projet

```bash
uv sync --locked
uv run python -m ipykernel install --user --name handvision --display-name "Python (HandVision)"
```

Placez les dossiers `00` à `09` dans `data/raw/leapGestRecog/`. Si le modèle MediaPipe manque, récupérez-le à l’emplacement attendu.

```bash
mkdir -p models
curl --fail --location --output models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Expériences reproductibles

Ouvrez les notebooks dans l’ordre avec le noyau **Python (HandVision)**.

| Notebook | Résultat |
|---|---|
| `01_data_exploration.ipynb` | Index, effectifs et aperçu des images |
| `02_preprocessing.ipynb` | Comparaison des prétraitements sur les sujets d’entraînement |
| `03_feature_extraction.ipynb` | Pilote, points bruts et normalisés, échecs et couverture |
| `04_training_svm.ipynb` | SVM, calibration et validation |
| `05_training_rf.ipynb` | Random Forest, calibration, validation et importance |
| `06_model_evaluation.ipynb` | Sélection sur validation et évaluation finale sur test |

Les commandes suivantes reprennent les mêmes fonctions après les notebooks 01 et 02. Une interruption de l’extraction se reprend avec la même commande. Chaque lot validé est conservé dans `data/processed/extraction.sqlite3`. Lancez un seul processus d’extraction à la fois.

```bash
uv run --locked python main.py extract --workers 3
uv run --locked python main.py train svm
uv run --locked python main.py train random_forest
uv run --locked python main.py evaluate
```

## Application et démonstration

```bash
uv run streamlit run app.py
uv run pytest -q
```

Ouvrez l’adresse locale indiquée par Streamlit. Après génération des modèles, importez une image Leap Motion dans **Image**, par exemple `data/raw/leapGestRecog/09/01_palm/frame_09_01_0001.png`, vérifiez les landmarks et téléchargez l’annotation. Chargez ensuite un court MP4 dans **Vidéo**. Comparez les résultats sur images détectées et sur le test complet dans **Performances**, puis exportez la session depuis **Historique**. Pour la webcam, utilisez **Direct** sur localhost et autorisez la caméra dans le navigateur. **Collecte webcam** permet de constituer volontairement un jeu RGB distinct.

## Architecture

- `src/` contient les composants réutilisés pour OpenCV, MediaPipe Tasks, scikit-learn et la persistance SQLite.
- `notebooks/` contient le protocole expérimental et les visualisations.
- `app.py` et `pages/` utilisent Streamlit, Plotly, PyAV et Streamlit-WebRTC.
- `data/processed/`, `models/` et `reports/` reçoivent les caractéristiques, les modèles et les mesures produites localement.
- `data/custom/` contient les sessions RGB et l’historique local.

## Résultats expérimentaux

Le notebook 02 a mesuré 34,8 % de détection standard, 25,6 % avec CLAHE et 8,0 % avec égalisation d’histogramme sur 500 images. Sur le pilote complémentaire de 560 images d’entraînement, le recadrage et les rotations de secours au seuil MediaPipe 0,10 ont atteint 80,5 % de détection globale, dont 60,7 % pour `04_fist_moved`.

Sur les 20 000 images, cette première chaîne a fourni 15 685 vecteurs (78,43 %). Les deux fenêtres carrées de secours ont porté la couverture à 19 660 vecteurs (98,30 %), dont 1 905 sur 2 000 pour le participant 07. Ces taux comptent les sorties numériques de MediaPipe. La [planche de validation](reports/figures/validation_rescued_landmarks.png) montre aussi des points mal localisés sur le poignet pour certains gestes.

Le SVM a été sélectionné sur le F1 macro de validation du système complet. Les deux modèles ont ensuite été évalués sur les 4 000 images des participants 08 et 09.

| Modèle | F1 macro système en validation | Accuracy système sur test | F1 macro système sur test | Latence du classifieur sur test, par échantillon dans un lot |
|---|---:|---:|---:|---:|
| SVM RBF | 62,70 % | 68,58 % | 67,68 % | 0,244 ms |
| Random Forest | 60,95 % | 60,63 % | 62,21 % | 0,006 ms |

Le test inclut trois échecs de détection communs aux deux modèles, ainsi que 15 rejets du SVM et 379 du Random Forest. Sur les seules images détectées, avant application du seuil, les accuracies sont de 68,73 % pour le SVM et 63,25 % pour le Random Forest. Les détails sont dans [model_comparison.csv](reports/metrics/model_comparison.csv) et [test_predictions.csv](reports/metrics/test_predictions.csv). L’extraction en trois sessions a cumulé environ 8 min 04 s de traitement actif, hors pilotes et exports.

## Limites et perspectives

Leap Motion utilise le proche infrarouge. La webcam RGB doit être évaluée séparément sous plusieurs éclairages, distances et arrière-plans. La position absolue dépend du cadrage. Un classifieur alimenté par une seule image dispose de la forme et de la position instantanées pour distinguer les classes déplacées. Il ne mesure pas la trajectoire du geste. La validation utilise un seul participant. Les seuils calibrés sur gestes connus demandent une validation indépendante sur des gestes inconnus.

## Source des données et licence

Les images proviennent de la [Hand Gesture Recognition Database, GTI-UPM, acquise avec Leap Motion](https://www.kaggle.com/datasets/gti-upm/leapgestrecog). Le corpus comprend 20 000 images infrarouges de 10 participants et 10 classes. Les données sont sous [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Documentation du détecteur et modèle de Google AI Edge disponibles dans le [guide Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python).

## Documentation

- [Documentation technique](docs/technique.md)
- [Architecture](docs/architecture.md)
- [Guide utilisateur](docs/guide_utilisateur.md)
- [Pipeline de machine learning et protocole RGB](docs/pipeline_ml.md)
