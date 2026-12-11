# Pipeline de machine learning

## Protocole Leap Motion

Les participants 00–06 constituent l’entraînement, 07 la validation et 08–09 le test. L’audit contrôle la disjonction et la présence de doublons exacts à partir des empreintes SHA-256 des fichiers. Les méthodes qui apprennent une statistique, comme StandardScaler ou la calibration, utilisent les groupes d’entraînement. Les configurations sont comparées par F1 macro dans trois plis groupés.

Le seuil expérimental maximise l’accuracy conditionnelle des gestes acceptés en validation avec au moins 80 % de couverture parmi les images détectées. Le meilleur F1 macro sur le système de validation complet guide le choix du modèle. Une différence d’un point ou moins permet de retenir le classifieur plus rapide. Le système est évalué sur toutes les images de test en comptant les erreurs de détection et les rejets. Un second bilan sur les images détectées isole la classification.

Les classes `03_fist`, `04_fist_moved`, `01_palm` et `08_palm_moved` servent à comparer l’effet du centrage et de la taille. Les caractéristiques absolues peuvent capter le cadre de prise de vue. Le test par participant réduit le risque de surestimation sur Leap Motion et n’établit pas la robustesse avec une webcam.

## Diagnostic MediaPipe

Sur le pilote d’entraînement, les rotations de secours au seuil 0,10 améliorent la couverture, mais le recadrage initial laisse une seule détection de poing sur les 200 du participant 07. Deux fenêtres carrées à angles intermédiaires, évaluées sur les échecs du pilote d’entraînement, sont appliquées en seconde passe au seuil MediaPipe 0,035. Le profil large complète le profil plus serré. Lancez `uv run python -m src.detection_study` pour reproduire la comparaison sur l’entraînement après extraction.

Les coordonnées d’un échec du premier passage sont acceptées si MediaPipe retourne une géométrie finie et non dégénérée. Ce contrôle numérique ne vérifie pas leur précision anatomique. Dans les exemples de secours en validation, le poing est localisé mais certains pouces et paumes déplacées ont des points sur le poignet ou près du bout des doigts. Cette limite justifie le bilan de classification système et une annotation manuelle de points si l’on veut mesurer la qualité du détecteur.

## Évaluation volontaire RGB

Démarrer une série pour un participant volontaire. Pour chaque geste, recueillir plusieurs captures consécutives sous une condition donnée et enregistrer aussi les tentatives où MediaPipe échoue. Varier un facteur à la fois parmi lumière, arrière-plan, distance, latéralité et orientation. Répéter avec plusieurs personnes et inclure des gestes absents des dix classes via **Inconnu**. Ne pas joindre ces captures au corpus Leap Motion.

L’écran présente la couverture opérationnelle, l’accuracy sur gestes connus avec échecs inclus, les rejets des gestes inconnus détectés et la fraction de transitions modifiant la prédiction sur une même série, comparée au vote des cinq dernières captures acceptées. Cette dernière mesure se base sur les captures discrètes. L’observation en direct complète le protocole pour des mouvements continus.
