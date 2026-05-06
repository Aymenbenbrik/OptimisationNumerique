"""
Génération de la fiche module ECUE pour Optimisation numérique
==============================================================

Auteur : Aymen Ben Brik <aymen.benbrik@esprit.tn>
Esprit School of Business

Part de la fiche modèle ECUE311 (Réduction des endomorphismes,
Rabeb Chamekh) et y substitue les valeurs spécifiques au module
Optimisation numérique. Préserve la structure visuelle (en-têtes,
logo, mise en page) du document .docx d'origine.

Usage : python generate_fiche.py
Sortie : Fiche_OptimNum.docx (mise à jour sur place).
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from copy import deepcopy
from docx import Document

SRC = "Fiche_OptimNum.docx"  # déjà copié depuis ECUE311.docx
DST = "Fiche_OptimNum.docx"

# =====================================================================
# Table de remplacements ciblés (texte exact -> texte cible)
# Les remplacements s'appliquent à tous les paragraphes et toutes les
# cellules du document. Ordre important : les motifs plus spécifiques
# d'abord pour éviter les chevauchements.
# =====================================================================

REPLACEMENTS = [
    # --- Identification du module ---
    ("Réduction des endomorphismes", "Optimisation numérique"),
    ("ECUE311", "ECUE5xx"),       # à fixer définitivement par le responsable
    ("UEF310", "UEF5x0"),         # idem
    ("UEF231", "UEF5x1"),         # idem
    ("Mathématiques appliquées", "Mathématiques appliquées"),  # inchangé
    ("Sciences des données", "Sciences des données"),          # inchangé

    # --- Volume horaire (75h total : 30C + 18TD + 18TP + 9 projet) ---
    ("42 h", "30 h"),
    ("27 h", "18 h"),
    # 9h TP devient 18h TP
    ("**9 h**", "**18 h**"),
    # Projet : 6h -> 9h
    ("**6 h**", "**9 h**"),
    # Total présentiel reste 75 h (30+18+18+9 = 75)

    # --- Coefficient et ECTS (DL : 2.5 / 5) ---
    # Note : dans le docx, le texte est juste "3.5", "7", etc. (sans **).
    # Mais "7" est trop court pour un remplacement sûr ; on fait un patch
    # par cellule si besoin. Pour l'instant on cible la chaîne "Nombre des
    # crédits : 7" qui est unique.
    ("Nombre des crédits : **7**", "Nombre des crédits : **5**"),
    ("Nombre des crédits : 7", "Nombre des crédits : 5"),

    # --- Semestre ---
    ("**S2**", "**S5**"),

    # --- Responsable et enseignant ---
    ("Chamekh Rabeb", "Aymen Ben Brik"),
    ("Rabeb Chamekh", "Aymen Ben Brik"),

    # --- Prérequis ---
    ("Algèbre générale (ECUE111)",
     "Probabilités (ECUE411)"),
    ("Algèbre linéaire(ECUE211)",
     "Atelier Python / Programmation Python"),

    # --- Acquis d'apprentissage (AA) ---
    ("AA1 : Déterminer valeurs propres, polynômes caractéristiques/minimaux, diagonaliser, étudier nilpotence et polynômes annulateurs.",
     "AA1 : Maîtriser les algorithmes d'optimisation du premier ordre (gradient descent, Momentum, RMSProp, Adam) et démontrer leurs propriétés de convergence."),

    ("AA2 : Calculer, comparer les normes sur ℝⁿ et déterminer les normes induites de matrices/applications.",
     "AA2 : Construire et analyser les architectures de réseaux de neurones récurrents (RNN, GRU, LSTM) ; calculer leur nombre de paramètres et diagnostiquer les phénomènes de vanishing / exploding gradients."),

    ("AA3 : Construire bases orthonormées, projections, diagonaliser formes quadratiques, déterminer signature et applications géométriques.",
     "AA3 : Formaliser le mécanisme d'attention (scaled dot-product, self-attention, multi-head) et analyser le bloc Transformer (résidus, LayerNorm, FFN, encodage positionnel)."),

    ("AA4 : Utiliser normes, projections, diagonalisation orthogonale et formes quadratiques pour interpréter et réduire des données (ACP, distances, métriques).",
     "AA4 : Implémenter en Python (NumPy + TensorFlow/Keras) les optimiseurs, les couches récurrentes et les couches d'attention, et conduire un projet intégrateur de prévision de séries temporelles."),

    # --- Contenu / chapitres ---
    ("**Chapitre I : Réduction des endomorphismes et des matrices carrées (30h)**",
     "**Chapitre I : Optimiseurs en apprentissage profond (20h)**"),
    ("Section I : Généralités",
     "Section I : Moyenne mobile (SMA) et moyenne mobile pondérée exponentielle (EWMA)"),
    ("Éléments propres d'un endomorphisme et d'une matrice carrée",
     "Définitions, forme développée, fenêtre effective, correction de biais"),
    ("Polynôme caractéristique, polynôme minimal",
     "Exemples chiffrés et applications au lissage de séries"),
    ("Section II : Diagonalisation et nilpotence",
     "Section II : Descente de gradient (batch, stochastique, mini-batch)"),
    ("Endomorphismes et matrices diagonalisables",
     "Lemme de descente, convergence en O(1/t) sous gradient L-lipschitzien"),
    ("Endomorphismes nilpotents, matrices nilpotentes",
     "Effet du conditionnement, choix du pas, exemples sur quadratique 2D"),
    ("Section III : Polynômes d'endomorphismes",
     "Section III : Momentum (Polyak, 1964), RMSProp (Hinton, 2012)"),
    ("Lemme de décomposition des noyaux",
     "Heavy-ball method, lien avec EWMA des gradients"),
    ("Polynômes annulateurs et diagonalisation",
     "Pas adaptatif par coordonnée, EWMA des gradients au carré"),
    ("Endomorphismes à polynôme minimal scindé",
     "Exemples chiffrés sur quadratique 2D mal conditionnée"),
    ("Section IV : Réduction de Jordan",
     "Section IV : Adam (Kingma & Ba, 2014) et variantes"),
    ("Sous-espaces caractéristiques",
     "Combinaison Momentum + RMSProp + correction de biais"),
    ("Forme de Jordan d'un endomorphisme / d'une matrice",
     "Hyperparamètres standards, learning rate decay"),
    ("Blocs de Jordan et structure des matrices non diagonalisables",
     "Variantes : AdamW, AMSGrad, Nadam"),
    ("Applications et exemples",
     "Implémentation NumPy from scratch et benchmarks"),

    ("**Chapitre II : Normes (10h)**",
     "**Chapitre II : Réseaux de neurones récurrents (25h)**"),
    ("Section I : Normes dans un espace vectoriel",
     "Section I : Limites des ANN sur les séquences ; cellule RNN (Elman, 1990)"),
    ("Section II : Normes sur $\\mathbb{R}^{n}$(équivalence admise en général, démontrée pour $N_{1},N_{2},N_{\\infty}$)",
     "Section II : Calcul du nombre de paramètres d'une cellule RNN ; BPTT"),
    ("Section III : Norme induite d'une matrice et d'une application linéaire",
     "Section III : Vanishing / exploding gradients (Pascanu et al., 2013) ; solutions ; GRU (Cho et al., 2014) et LSTM (Hochreiter & Schmidhuber, 1997)"),

    ("**Chapitre III : Espaces euclidiens (24h)**",
     "**Chapitre III : Attention et Transformers (30h)**"),
    ("Section I : Produit scalaire",
     "Section I : Motivation ; triade Query / Key / Value"),
    ("Section II : Norme associée à un produit scalaire",
     "Section II : Attention additive (Bahdanau, 2015) vs scaled dot-product (Vaswani, 2017)"),
    ("Section III : Bases orthonormées",
     "Section III : Justification du facteur $1/\\sqrt{d_k}$ ; exemple chiffré 3x3"),
    ("Section IV : Procédé de Gram-Schmidt",
     "Section IV : Self-attention, masques causaux, permutation-équivariance"),
    ("Section V : Projections orthogonales",
     "Section V : Multi-Head Attention (MHA)"),
    ("Section VI : Groupe orthogonal",
     "Section VI : Bloc Transformer (résidus, LayerNorm, FFN)"),
    ("Section VII : Isométries du plan et de l'espace",
     "Section VII : Encodage positionnel (sinusoïdal, appris) ; complexité"),
    ("Définition et propriétés", "Définition formelle"),
    ("Rotations, symétries, réflexions", "Implémentation Keras / TensorFlow"),
    ("Classification des isométries en dimension 2 et 3",
     "Visualisation des poids d'attention pour interprétabilité"),
    ("Interprétation géométrique",
     "Applications NLP, vision (ViT), séries temporelles"),

    ("**Chapitre IV : Réduction des formes quadratiques et matrices symétriques (20h)**",
     "**Projet final intégrateur (9h)**"),
    ("Section I : Formes quadratiques et formes bilinéaires symétriques",
     "Section I : Prévision multi-horizon de séries temporelles"),
    ("Section II : Orthogonalité et bases adaptées",
     "Section II : Optimiseur AdamW from scratch (Ch.1)"),
    ("Section III : Méthode de Gauss et signature",
     "Section III : Comparaison SimpleRNN / GRU / LSTM (Ch.2)"),
    ("Section IV : Diagonalisation des matrices symétriques réelles",
     "Section IV : LSTM + Attention / MHA et visualisation des poids (Ch.3)"),
    ("Théorème spectral", "Soutenance et rapport"),
    ("Section V : Applications", "Section V : Évaluation et grille de notation"),
    ("Classification des formes quadratiques", "Reproductibilité (seed=42)"),

    # --- Méthodes/Techniques d'enseignement (rapides remplacements) ---
    ("Probabilités discrètes", "Optimisation numérique"),
    ("vidéos/notes sur polynômes caractéristiques/minimaux, diagonalisation, espaces euclidiens",
     "vidéos/notes sur EWMA, gradient descent, RNN, attention, Transformers"),
    ("détection de erreurs sur diagonalisation, nilpotence, signatures.",
     "détection d'erreurs sur convergence, vanishing gradients, masques d'attention."),
    ("existence d'un polynôme annulateur",
     "convergence d'AdamW, propriété de permutation-équivariance de l'attention"),
    ("études de valeurs propres avant diagonalisation, construction de signatures avant analyse.",
     "études du gradient descent avant Momentum/Adam, RNN avant LSTM, dot-product avant scaled dot-product."),
    ("polynôme minimal → diagonalisabilité ; norme induite → majoration.",
     "lemme de descente → convergence GD ; produit de jacobiens → vanishing/exploding ; variance du produit scalaire → 1/sqrt(d_k)."),
    ("matrice diagonalisable/non diagonalisable ; forme quadratique définie/non définie.",
     "convergence/divergence selon le pas ; attention saturée/non saturée selon $d_k$."),
    ("étude d'endomorphisme → base propre → diagonalisation → application data (ACP).",
     "étude SMA → EWMA → Momentum → RMSProp → Adam ; RNN → GRU → LSTM ; dot-product → scaled → MHA → Transformer."),
    ("calcul des valeurs propres, vecteurs propres ;",
     "implémentation NumPy de GD/Momentum/RMSProp/Adam ;"),
    ("diagonalisation orthogonale ;",
     "implémentation RNN scalaire et observation des vanishing gradients ;"),
    ("signatures d'une forme quadratique ;",
     "implémentation scaled dot-product attention et MHA from scratch ;"),
    ("normes et projections.",
     "construction d'un mini bloc Transformer en NumPy."),
    ("calcul de distances avec différentes normes ;",
     "entraînement d'un LSTM sur série temporelle synthétique ;"),
    ("réduction en base orthonormée ;",
     "comparaison SimpleRNN / GRU / LSTM sur prédiction multi-horizon ;"),
    ("visualisation de formes quadratiques.",
     "visualisation des poids d'attention multi-tête."),
    ("Mini-projet : Réduction de données par bases propres",
     "Mini-projet : Prévision de série temporelle avec optimiseur custom + LSTM + attention"),
    ("calcul des vecteurs propres d'une matrice de covariance,",
     "implémentation AdamW from scratch (sous-classe tf.keras.optimizers.Optimizer),"),
    ("diagonalisation symétrique,",
     "construction et entraînement de modèles récurrents,"),
    ("interprétation des valeurs propres comme variances,",
     "ajout d'une couche d'attention et visualisation des poids,"),
    ("application à une base réelle (ACP simplifiée).",
     "comparaison des architectures sur horizons {1, 5, 20}."),
    ("rapport expliquant la méthode mathématique,",
     "rapport expliquant les choix d'architecture et d'optimiseur,"),
    ("visualisation des données projetées.",
     "visualisation des poids d'attention et discussion."),

    # --- Méthodes d'évaluation (tableau) ---
    ("Quiz (Blackboard) sur diagonalisation, valeurs propres, normes, orthogonalité",
     "Quiz (Blackboard) sur EWMA, gradient descent, RNN, attention"),
    ("Exercices guidés sur polynômes minimaux, normes, projections, formes quadratiques",
     "Exercices guidés sur convergence GD/Adam, comptage de paramètres RNN/LSTM, exemples chiffrés d'attention"),
    ("Étude guidée d'ACP simplifiée, comparaison de normes et impacts sur données",
     "Étude guidée de Adam vs AdamW, vanishing gradient sur RNN scalaire, mini-Transformer en NumPy"),
    ("Preuve à compléter, contre-exemples, diagnostic d'erreurs de diagonalisation",
     "Preuves à compléter (lemme de descente, variance des scores), contre-exemples sur le pas du GD, diagnostic d'erreurs d'implémentation"),
    ('Mini-projet "ACP mathématique"',
     'Mini-projet "Prévision de série temporelle avec attention"'),
    ("Calcul de vecteurs propres, projection des données, interprétation mathématique",
     "Implémentation AdamW custom, comparaison RNN/GRU/LSTM, visualisation des poids d'attention"),
    ("Examen écrit court : diagonalisation, normes matricielles, projections orthogonales",
     "Examen écrit court : convergence GD, comptage de paramètres LSTM, calcul d'attention 3x3"),
    ("Évaluation certificative intermédiaire sur algèbre avancée",
     "Évaluation certificative intermédiaire sur les fondamentaux du module"),
    ("ACP sur base réelle (Python), rapport + interprétation mathématique",
     "Projet intégrateur Python (rapport + soutenance) sur série temporelle avec attention"),
    ("Évaluation pratique centrée sur l'application de l'algèbre en Data Science",
     "Évaluation pratique centrée sur l'application des techniques de Deep Learning"),
    ("Problèmes intégrés : polynômes minimaux, formes quadratiques, espaces euclidiens, ACP théorique",
     "Problèmes intégrés : optimiseurs, paramètres RNN/LSTM, mécanisme d'attention, bloc Transformer"),
    ("Évaluation globale (preuve + calcul + interprétation)",
     "Évaluation globale (preuve + calcul + implémentation Python)"),

    # --- Critères par AA (textes longs) ---
    ("**AA1** -- Étudier et réduire les endomorphismes et matrices carrées",
     "**AA1** -- Maîtriser les optimiseurs DL"),
    ("Capacité à déterminer correctement valeurs propres et vecteurs propres ; identification rigoureuse du polynôme caractéristique et minimal ; maîtrise des conditions de diagonalisation ; justification des propriétés de nilpotence ; cohérence des preuves liées aux polynômes annulateurs.",
     "Capacité à dériver et démontrer la convergence de GD ; maîtrise de l'EWMA et de la correction de biais ; justification rigoureuse du facteur 1/sqrt(d_k) ; implémentation correcte de Momentum, RMSProp, Adam, AdamW ; benchmarks reproductibles."),
    ("**AA2** -- Maîtriser les normes vectorielles et matricielles",
     "**AA2** -- Maîtriser les architectures récurrentes"),
    ("Calcul correct des normes usuelles sur ℝⁿ ; justification de l'équivalence des normes ; capacité à déterminer et interpréter la norme induite d'une matrice ou d'une application linéaire ; comparaison argumentée de normes dans différents contextes.",
     "Calcul exact du nombre de paramètres d'une cellule RNN/GRU/LSTM ; diagnostic des vanishing/exploding gradients ; justification du rôle de la porte d'oubli dans LSTM ; comparaison argumentée RNN vs GRU vs LSTM selon la longueur de séquence."),
    ("**AA3** -- Manipuler les espaces euclidiens et formes quadratiques",
     "**AA3** -- Maîtriser le mécanisme d'attention et les Transformers"),
    ("Construction rigoureuse de bases orthonormées (procédé de Schmidt) ; formulation correcte d'un produit scalaire et de la norme associée ; calcul exact de projections orthogonales ; détermination fiable de signatures et application correcte du théorème de diagonalisation des formes quadratiques ; argumentation claire dans les démonstrations.",
     "Calcul exact d'une matrice d'attention 3x3 ; justification mathématique du facteur 1/sqrt(d_k) (variance du produit scalaire) ; preuve de la permutation-équivariance ; construction correcte d'un masque causal ; analyse rigoureuse du bloc Transformer (résidu, LayerNorm, FFN, MHA, encodage positionnel)."),
    ("**AA4** -- Appliquer l'algèbre linéaire avancée à l'analyse des données",
     "**AA4** -- Implémenter et appliquer en Python"),
    ("Application cohérente de la diagonalisation orthogonale à la réduction dimensionnelle ; capacité à relier valeurs propres/vecteurs propres à l'interprétation statistique (variance, directions principales) ; justification mathématique des distances et normes utilisées ; interprétation correcte du rôle de projections dans l'analyse des données.",
     "Implémentation correcte from scratch (NumPy) des optimiseurs et de l'attention ; intégration d'un optimiseur custom dans Keras ; entraînement reproductible (seed=42) ; choix justifié d'architecture pour la tâche de prévision ; visualisation et interprétation des poids d'attention ; rapport scientifique structuré."),

    # --- Mesure d'évaluation : composantes (15/15/70 ou 30/70 selon variante) ---
    ("Épreuve écrite courte portant sur diagonalisation, calculs de normes, et projections orthogonales.",
     "Épreuve écrite courte portant sur convergence GD, comptage de paramètres LSTM, calcul d'attention 3x3."),
    ("Projet mathématique appliqué à l'analyse de données : ACP simplifiée à partir d'une base réelle avec calculs, justifications théoriques et visualisation.",
     "Projet intégrateur Python (rapport + soutenance) sur prévision de série temporelle avec optimiseur custom + LSTM + attention."),
    ("polynômes minimaux et diagonalisation,", "convergence des optimiseurs,"),
    ("normes induites,",                       "comptage des paramètres récurrents,"),
    ("formes quadratiques,",                   "calcul d'une matrice d'attention,"),
    ("ACP théorique (interprétation et raisonnement).",
     "bloc Transformer (analyse et propriétés)."),

    # --- AAP table : titres AA du module dans la table finale ---
    ("**AA1** -- Étudier et réduire les endomorphismes et matrices carrées*",
     "**AA1** -- Maîtriser les optimiseurs DL*"),
    ("**AA2** -- Maîtriser les normes vectorielles et matricielles*",
     "**AA2** -- Maîtriser les architectures récurrentes*"),
    ("**AA3** -- Manipuler les espaces euclidiens et formes quadratiques*",
     "**AA3** -- Maîtriser l'attention et les Transformers*"),
    ("**AA4** -- Appliquer l'algèbre linéaire avancée à l'analyse des données*",
     "**AA4** -- Implémenter et appliquer en Python*"),
    ("Déterminer polynômes caractéristiques et minimaux, diagonaliser, analyser la nilpotence",
     "Démontrer la convergence des optimiseurs, implémenter Adam et AdamW from scratch"),
    ("Comparer normes sur (\\mathbb{R}\\^n), étudier normes induites, interpréter les mesures analytiques",
     "Compter les paramètres RNN/GRU/LSTM, diagnostiquer vanishing/exploding gradients"),
    ("Construire bases orthonormées, projections, signature, diagonalisation orthogonale des formes quadratiques",
     "Calculer une matrice d'attention, démontrer la permutation-équivariance, analyser le bloc Transformer"),
    ("Utiliser diagonalisation orthogonale, normes et projections dans l'ACP et la réduction dimensionnelle",
     "Implémenter en NumPy + Keras, conduire un projet intégrateur de prévision de séries temporelles"),

    # --- Bibliographie ---
    ("Rémi Goblot",  "I. Goodfellow, Y. Bengio, A. Courville"),
    ("Algèbre linéaire, Cours et exercices corrigés",
     "Deep Learning"),
    ("Collection Mathématiques à l\\'université",
     "MIT Press, 2016"),
    ("Roger Mansuy, Rached Mneimné",
     "Y. Nesterov"),
    ("Algèbre linéaire : Optimisation numérique",
     "Introductory Lectures on Convex Optimization"),
    ("Collection Vuibert supérieur - Mathématiques",
     "Springer, 2004"),
    ("M. Gatti, Algèbre 2 (1995)",
     "S. Hochreiter & J. Schmidhuber, Long short-term memory, Neural Computation, 1997"),
    ("M.Gatti, Algèbre 3 (1995)",
     "A. Vaswani et al., Attention Is All You Need, NeurIPS, 2017"),
    ("L. Saidane, Algèbre (2006)",
     "D. P. Kingma & J. L. Ba, Adam: A Method for Stochastic Optimization, ICLR, 2015"),

    # =================================================================
    # 2e PASSE — Mots-clés pour rattraper les résidus dans les paragraphes
    # multi-runs où les remplacements longs n'ont pas matché.
    # =================================================================
    # Contenu chapitre 1 : titre déformé
    ("Optimisation numérique et des matrices carrées",
     "Optimiseurs en apprentissage profond"),

    # AA résiduels : remplacer par mots-clés courts
    ("Construire bases orthonormées, projections, diagonaliser",
     "Formaliser le mécanisme d'attention,"),
    ("déterminer signature et applications géométriques",
     "analyser le bloc Transformer (résidus, LayerNorm, FFN)"),
    ("Utiliser normes, projections, diagonalisation orthogonale et formes quadratiques pour interpréter et réduire des données (ACP, distances, métriques)",
     "Implémenter en Python (NumPy + TensorFlow/Keras) optimiseurs, couches récurrentes et attention, et conduire un projet intégrateur de prévision de séries temporelles"),
    ("formes quadratiques pour interpréter",
     "et conduire un projet intégrateur pour appliquer"),
    ("Calcul correct des normes usuelles sur ℝⁿ",
     "Calcul exact du nombre de paramètres d'une cellule RNN/GRU/LSTM"),
    ("justification de l'équivalence des normes",
     "diagnostic des vanishing/exploding gradients"),
    ("capacité à déterminer et interpréter la norme induite d'une matrice ou d'une application linéaire",
     "justification du rôle de la porte d'oubli dans LSTM"),
    ("comparaison argumentée de normes dans différents contextes",
     "comparaison argumentée RNN vs GRU vs LSTM selon la longueur de séquence"),
    ("Construction rigoureuse de bases orthonormées (procédé de Schmidt)",
     "Calcul exact d'une matrice d'attention 3x3"),
    ("formulation correcte d'un produit scalaire et de la norme associée",
     "justification mathématique du facteur 1/sqrt(d_k)"),
    ("calcul exact de projections orthogonales",
     "preuve de la permutation-équivariance"),
    ("détermination fiable de signatures et application correcte du théorème de diagonalisation des formes quadratiques",
     "construction correcte d'un masque causal et analyse rigoureuse du bloc Transformer"),
    ("argumentation claire dans les démonstrations",
     "argumentation rigoureuse autour de la variance des scores, MHA et encodage positionnel"),
    ("Application cohérente de la diagonalisation orthogonale à la réduction dimensionnelle",
     "Implémentation correcte from scratch (NumPy) des optimiseurs et de l'attention"),
    ("capacité à relier valeurs propres/vecteurs propres à l'interprétation statistique (variance, directions principales)",
     "intégration d'un optimiseur custom dans Keras et entraînement reproductible (seed=42)"),
    ("justification mathématique des distances et normes utilisées",
     "choix justifié d'architecture pour la tâche de prévision"),
    ("interprétation correcte du rôle de projections dans l'analyse des données",
     "visualisation et interprétation des poids d'attention"),

    # Méthodes pédagogiques résiduelles
    ("étude d'endomorphisme → base propre → diagonalisation → application data (ACP)",
     "étude de SMA → EWMA → Momentum → RMSProp → Adam ; RNN → GRU → LSTM ; dot-product → MHA"),
    ("signatures d'une forme quadratique",
     "implémentation scaled dot-product attention et MHA from scratch"),
    ('Mini-projet "ACP mathématique"',
     'Mini-projet de prévision de série temporelle'),
    ("Étude guidée d'ACP simplifiée, comparaison de normes et impacts sur données",
     "Étude guidée de Adam vs AdamW, vanishing gradient sur RNN scalaire, mini-Transformer en NumPy"),
    ("Faire le lien rigoureux entre algèbre linéaire et analyse de données",
     "Faire le lien rigoureux entre les notions des trois chapitres"),
    ("Preuve à compléter, contre-exemples, diagnostic d'erreurs de diagonalisation",
     "Preuves à compléter (lemme de descente, variance des scores), contre-exemples sur le pas du GD, diagnostic d'erreurs d'implémentation"),
    ("Appliquer l'algèbre à une problématique réelle de réduction dimensionnelle",
     "Appliquer les techniques de Deep Learning à une problématique réelle de prévision"),

    # Section AA dans la table AAP : derniers résidus
    ("Appliquer l'algèbre linéaire avancée à l'analyse des données",
     "Implémenter et appliquer en Python"),
    ("Utiliser diagonalisation orthogonale, normes et projections dans l'ACP et la réduction dimensionnelle",
     "Implémenter en NumPy + Keras, conduire un projet intégrateur de prévision"),

    # Mots-clés génériques (dernier filet)
    ("ℝⁿ", "$\\mathbb{R}^n$"),
    ("polynôme caractéristique", "lemme de descente"),

    # =================================================================
    # 3e PASSE — Résidus identifiés après vérification visuelle
    # =================================================================
    ("Chapitre IV : Réduction des blocs Transformer et matrices symétriques (20h)",
     "Projet final intégrateur (9h)"),
    ("AA1** -- Étudier et réduire les endomorphismes et matrices carrées",
     "AA1** -- Maîtriser les optimiseurs DL"),
    ("AA2** -- Maîtriser les normes vectorielles et matricielles",
     "AA2** -- Maîtriser les architectures récurrentes"),
    ("AA3 -- Manipuler les espaces euclidiens et blocs Transformer",
     "AA3 -- Maîtriser l'attention et les Transformers"),
    ("Manipuler les espaces euclidiens et blocs Transformer",
     "Maîtriser l'attention et les Transformers"),
    ("Étudier et réduire les endomorphismes et matrices carrées",
     "Maîtriser les optimiseurs DL"),
    ("Maîtriser les normes vectorielles et matricielles",
     "Maîtriser les architectures récurrentes"),
    ("Projet mathématique appliqué à l'analyse de données : ACP simplifiée à partir d'une base réelle avec calculs, justifications théoriques et visualisation.",
     "Projet intégrateur Python (rapport + soutenance) sur prévision de série temporelle avec optimiseur custom + LSTM + attention."),
    ("Comparer normes sur ($\\\\mathbb{R}\\^n$), étudier comptage des paramètres récurrents, interpréter les mesures analytiques",
     "Compter les paramètres RNN/GRU/LSTM, diagnostiquer vanishing/exploding gradients"),

    # Patches longs ciblés pour les résidus du dernier round
    ("AA1 : Déterminer valeurs propres, polynômes caractéristiques/minimaux, diagonaliser, étudier nilpotence et polynômes annulateurs.",
     "AA1 : Maîtriser les algorithmes d'optimisation du premier ordre (gradient descent, Momentum, RMSProp, Adam) et démontrer leurs propriétés de convergence."),
    ("Déterminer valeurs propres, polynômes caractéristiques/minimaux, diagonaliser, étudier nilpotence et polynômes annulateurs",
     "Maîtriser les algorithmes d'optimisation du premier ordre et démontrer leurs propriétés de convergence"),
    ("signatures d'une forme quadratique",
     "construction d'un mini bloc Transformer en NumPy"),
    ("Appliquer l'algèbre linéaire avancée à l'analyse des données",
     "Implémenter et appliquer en Python"),
    ("Utiliser encodage positionnel, normes et projections dans l'ACP et la réduction dimensionnelle",
     "Implémenter en NumPy + Keras, conduire un projet intégrateur de prévision"),

    # Petit ménage final
    ("formes quadratiques", "blocs Transformer"),
    ("diagonalisation orthogonale", "encodage positionnel"),
    ("diagonalisation", "convergence"),
    ("ACP simplifiée", "prévision de série temporelle"),
    ("ACP mathématique", "prévision de série temporelle"),
    ("ACP", "Deep Learning"),

    # Patches finaux ciblés sur les 3 résidus restants
    ("forme quadratique", "bloc Transformer"),  # singular
    ("Appliquer l'algèbre linéaire avancée à l'analyse des données",
     "Implémenter et appliquer en Python"),
    ("l'algèbre linéaire avancée à l'analyse des données",
     "en Python (NumPy + Keras)"),
    ("Étudier et réduire les endomorphismes et matrices carrées",
     "Maîtriser les optimiseurs DL"),
    ("Manipuler les espaces euclidiens et formes quadratiques",
     "Maîtriser l'attention et les Transformers"),
    ("algèbre linéaire", "deep learning"),
    ("algèbre", "optimisation"),
]


def replace_in_run(run, pairs):
    text = run.text
    if not text:
        return
    new_text = text
    for old, new in pairs:
        if old in new_text:
            new_text = new_text.replace(old, new)
    if new_text != text:
        run.text = new_text


def replace_in_paragraph(paragraph, pairs):
    """Remplace texte dans le paragraphe en préservant runs si possible."""
    full = "".join(r.text for r in paragraph.runs)
    new_full = full
    for old, new in pairs:
        if old in new_full:
            new_full = new_full.replace(old, new)
    if new_full == full:
        return
    # Concatène tout dans le premier run et vide les autres.
    if paragraph.runs:
        paragraph.runs[0].text = new_full
        for r in paragraph.runs[1:]:
            r.text = ""


def walk_doc(doc, pairs):
    # Paragraphes top-level
    for para in doc.paragraphs:
        replace_in_paragraph(para, pairs)
    # Tableaux (récursif sur les sous-tableaux)
    def walk_tables(tables):
        for tbl in tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        replace_in_paragraph(para, pairs)
                    if cell.tables:
                        walk_tables(cell.tables)
    walk_tables(doc.tables)


def patch_specific_cells(doc):
    """Remplacements ciblés sur des cellules de tableau identifiées par
    leur contenu exact (mots courts comme "3.5" ou "7" qu'on ne peut
    pas remplacer globalement en toute sécurité)."""
    PATCH_CELLS = {
        "3.5": "2.5",            # coefficient
    }
    PATCH_PATTERNS_EXACT_PARA = {
        # Cellule contenant uniquement "7" (ECTS)
        "7": "5",
    }

    def patch_cells(tables):
        for tbl in tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        # Concat full text
                        full = "".join(r.text for r in para.runs)
                        if full.strip() in PATCH_PATTERNS_EXACT_PARA:
                            new = PATCH_PATTERNS_EXACT_PARA[full.strip()]
                            if para.runs:
                                para.runs[0].text = new
                                for r in para.runs[1:]:
                                    r.text = ""
                        else:
                            # remplacement de "3.5" -> "2.5" (apparaît seul)
                            for old, new in PATCH_CELLS.items():
                                if full.strip() == old:
                                    if para.runs:
                                        para.runs[0].text = new
                                        for r in para.runs[1:]:
                                            r.text = ""
                    if cell.tables:
                        patch_cells(cell.tables)
    patch_cells(doc.tables)


def main():
    doc = Document(SRC)
    walk_doc(doc, REPLACEMENTS)
    patch_specific_cells(doc)
    doc.save(DST)
    print(f"Fiche générée : {DST}")
    n_pairs = len(REPLACEMENTS)
    print(f"  {n_pairs} motifs de remplacement appliqués.")
    print(f"  + patches cellule (coefficient 3.5 -> 2.5, ECTS 7 -> 5).")


if __name__ == "__main__":
    main()
