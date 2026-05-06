# LIVRABLE — Module Optimisation numérique

**Responsable :** Aymen Ben Brik · `aymen.benbrik@esprit.tn`
**Établissement :** Esprit School of Business
**Année universitaire :** 2025–2026

> Checklist de conformité du module *Optimisation numérique* par rapport
> à la fiche pédagogique (`Fiche Module/Fiche_OptimNum.docx`).

---

## 1. Identification du module

| Champ | Valeur | Statut |
|---|---|---|
| Intitulé de l'UE | Optimisation numérique | ✅ |
| Code UE / Code ECUE | **à confirmer** (placeholder `UEF5x0` / `ECUE5xx`) | ⏳ |
| Filière | Mathématiques | ✅ |
| Département | Mathématiques appliquées | ✅ |
| Option | Sciences des données | ✅ |
| Semestre | S5 (à confirmer) | ⏳ |
| Responsable | Aymen Ben Brik | ✅ |
| Email pro | aymen.benbrik@esprit.tn | ✅ |

## 2. Volume horaire et coefficient

| Composante | Valeur fiche | Réel produit | Statut |
|---|---|---|---|
| Cours (C) | 30 h | Polycopié 27 pages, 3 chapitres | ✅ |
| TD | 18 h | Inclus dans le polycopié | ✅ |
| TP | 18 h | 3 TPs (TP1, TP2, TP3) | ✅ |
| Projet | 9 h (à confirmer) | 1 projet final intégrateur | ✅ |
| **Total présentiel** | 75 h | — | ✅ |
| Coefficient | 2.5 | — | ⏳ à confirmer |
| ECTS | 5 | — | ⏳ à confirmer |

## 3. Acquis d'apprentissage (AA)

| AA | Libellé | Couvert par |
|---|---|---|
| AA1 | Maîtriser les optimiseurs DL (GD, Momentum, RMSProp, Adam) et démontrer leurs propriétés de convergence | Ch.1 (polycopié + slides + TP1) |
| AA2 | Construire et analyser RNN/GRU/LSTM ; calculer leur nb de paramètres ; diagnostiquer vanishing/exploding gradients | Ch.2 (polycopié + slides + TP2) |
| AA3 | Formaliser le mécanisme d'attention et analyser le bloc Transformer | Ch.3 (polycopié + slides + TP3) |
| AA4 | Implémenter en Python (NumPy + Keras), conduire le projet intégrateur | TPs + projet final |

## 4. Supports produits

### Polycopié (`polycopie/polycopie.pdf`)

- [x] Page de garde personnalisée (auteur Aymen Ben Brik, email pro)
- [x] Avant-propos signé
- [x] Table des matières globale
- [x] Ch.1 Optimiseurs (démonstrations + exemples chiffrés)
- [x] Ch.2 RNN/GRU/LSTM (démonstrations + comptage de paramètres)
- [x] Ch.3 Attention/Transformers (démonstrations + exemple chiffré 3×3)
- [x] Bibliographie organisée par thème (Cauchy 1847 → FlashAttention 2022)
- [x] **27 pages** au total, références croisées résolues, aucun overfull

### Slides Beamer (Metropolis 16:9, par chapitre)

- [x] `chapitre1-optimizers/slides.pdf` — **29 frames**
- [x] `chapitre2-rnn/slides.pdf` — **29 frames**
- [x] `chapitre3-attention/slides.pdf` — **44 frames**
- [x] Authorship Aymen Ben Brik / aymen.benbrik@esprit.tn sur chaque slide titre
- [x] Charte couleur cohérente (espritBlue, espritAccent)

### TPs (énoncé + correction + canevas + solution Python)

- [x] **TP1** Optimiseurs : énoncé 3p, correction 4p, `seed.py` + `correction.py` testés
- [x] **TP2** RNN/GRU/LSTM : énoncé 3p, correction 3p, exos NumPy testés
- [x] **TP3** Attention : énoncé 3p, correction 3p, exos 1–5 testés (NumPy)
- [x] Reproductibilité : `np.random.seed(42)` + UTF-8 forcé partout
- [x] Auteur Aymen Ben Brik dans chaque docstring d'en-tête

### Projet final intégrateur (`projet-final/`)

- [x] `sujet.pdf` (4 pages) avec grille de notation /100
- [x] `seed/projet.py` (canevas étudiant)
- [x] `correction/projet.py` (solution de référence, syntaxe validée)
- [x] Mobilise les 3 chapitres : AdamWFromScratch (Ch.1), SimpleRNN/GRU/LSTM
      multi-horizon (Ch.2), LSTM+Attention/MHA + visualisation des poids (Ch.3)

### Activité réflexive (`activite-reflexive/`)

- [x] `activite-reflexive.tex` : 7 questions guidées d'auto-évaluation
      (auto-positionnement, schéma Transformer à main levée, calcul mental,
      lien entre les 3 chapitres, plan d'action personnel)
- [x] Non notée, à proposer en fin de module

### Fiche pédagogique (`Fiche Module/`)

- [x] `Fiche_OptimNum.docx` au format officiel Esprit (template ECUE311)
- [x] Generation automatisée et reproductible via `generate_fiche.py`
- [ ] **À confirmer manuellement par le responsable** : code ECUE, code UE,
      semestre, volumes horaires précis, AAP du programme, durée examen final

## 5. Modalités d'évaluation

| Composante | Pondération | Statut |
|---|---|---|
| Activités formatives (quiz, mini-problèmes) | 0% (feedback uniquement) | ✅ prévu (`activite-reflexive/`) |
| Contrôle continu | 30% (15 écrit + 15 mini-projet) | ⏳ à organiser |
| Examen final | 70% | ⏳ à organiser |
| **Total** | **100%**, validation ≥ 10/20 | — |

## 6. Reproductibilité technique

- [x] Repo Git initialisé (`git log --oneline` : 12 commits étape 1 → 11)
- [x] `.gitignore` LaTeX complet
- [x] Compilation testée sous **MiKTeX 21** + **Python 3.14**
- [x] Préambules réutilisables : `slides-preamble.tex`, `poly-preamble.tex`,
      `td-tp-preamble.tex`, `macros.tex`
- [x] Wrappers standalone par chapitre + assemblage dans le polycopié final
- [x] Code Python testé localement (NumPy) ; parties Keras prêtes pour Colab

## 7. À finaliser avec la direction Esprit

- [ ] Fixer le **code ECUE et code UE** définitif
- [ ] Confirmer **semestre / filière / option** exacts dans le programme
- [ ] Confirmer **volumes horaires** exacts (C / TD / TP / Projet)
- [ ] Confirmer **coefficient et ECTS**
- [ ] Cocher les **AAP** (acquis d'apprentissage du programme) effectivement
      ciblés par le module dans la grille (table en page 7 de la fiche)
- [ ] Préciser la **durée de l'examen final** (par défaut : 2h)

---

**Statut global : ✅ tous les supports techniques sont produits ; il reste
les choix administratifs à arbitrer avec la direction Esprit.**

\hfill *Aymen Ben Brik, aymen.benbrik@esprit.tn*
