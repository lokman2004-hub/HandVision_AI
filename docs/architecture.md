# Architecture

```mermaid
flowchart LR
  A[Image, vidéo ou webcam] --> B[OpenCV et cadrage]
  B --> C[MediaPipe Tasks CPU]
  C --> D[21 points XYZ]
  D --> E[Représentation sélectionnée]
  E --> F[SVM ou Random Forest calibré]
  F --> G[Confiance et décision]
  G --> H[Streamlit et historique local]
  I[Leap Motion par participant] --> B
  I --> J[Validation puis test]
  J --> K[Modèles, métadonnées et rapports]
  K --> E
  K --> H
```

Le code sous `src/` est partagé entre les notebooks et les pages. La classification voit le même ordre de coordonnées et la même transformation géométrique pour un modèle donné. Les métadonnées portent aussi l’empreinte du détecteur. Le serveur charge et met en cache les modèles et les détecteurs. Les appels MediaPipe sont sérialisés par instance.

Le checkpoint SQLite associe chaque chemin relatif à une tentative, son empreinte et ses vecteurs. L’application écrit dans deux bases distinctes, l’une pour l’historique, l’autre pour les collectes RGB. Les vidéos sont traitées dans un répertoire temporaire et les résultats expérimentaux viennent exclusivement de Leap Motion.
