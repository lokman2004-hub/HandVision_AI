# Documentation technique

## Entrées et sorties

OpenCV décode les images en BGR huit bits. Le détecteur convertit les couleurs, peut recadrer le premier plan dans les images à fond sombre et essaie des rotations successives selon les paramètres choisis. Les points retournent dans le repère de l’image entière. MediaPipe fournit X et Y en unités de largeur et hauteur respectivement, et Z à l’échelle de X. Après recentrage sur le poignet, la normalisation convertit donc Y à l’échelle de X, puis divise les coordonnées par la longueur moyenne entre le poignet et quatre articulations de la paume.

Les CSV bruts et normalisés incluent les métadonnées, puis 63 coordonnées. La représentation combinée ajoute X et Y du poignet ainsi qu’une mesure de la taille de la paume, pour un total de 66 variables. La latéralité gauche inverse l’axe X des coordonnées centrées.

## Reprise et vérification

L’extraction valide jusqu’à 100 lignes par transaction. Les tentatives validées sont réutilisées au redémarrage et les CSV finaux sont produits une fois toutes les lignes parcourues. Conservez le fichier de paramètres et le checkpoint ensemble. Pour une nouvelle comparaison de détecteurs, archivez ensemble ces deux fichiers et relancez l’extraction numérotée 03. L’index historique à chemins absolus est traduit à la lecture en chemins relatifs du dépôt.

L’inférence retourne les probabilités calibrées, le geste, la latence de bout en bout, l’image annotée et le nombre de mains détectées. Quand plusieurs mains sont présentes, les points sont dessinés et la main valide qui occupe le plus de surface fournit le geste. Le lissage du direct vote sur les cinq dernières prédictions acceptées et se réinitialise après un rejet ou une absence de main.

Les fichiers Joblib sont des artefacts exécutables lors du chargement. Utilisez les artefacts générés localement par les notebooks.
