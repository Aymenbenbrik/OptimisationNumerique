# Optimisation numérique — Module Esprit School of Business

**Responsable du module :** Aymen Ben Brik
**Adresse pro :** aymen.benbrik@esprit.tn
**Établissement :** Esprit School of Business
**Année universitaire :** 2025–2026

> Module *Optimisation numérique* (code ECUE à confirmer) — orienté
> Deep Learning : optimiseurs, réseaux récurrents (RNN, GRU, LSTM),
> mécanisme d'attention et Transformers.

---

## Aperçu visuel

| Page de garde du polycopié | Frame titre slides Ch.3 (Metropolis 16:9) |
|:---:|:---:|
| ![Polycopié](assets/polycopie-cover.png) | ![Slides Ch.3](assets/slides-ch3-titre.png) |

## Plan du module

| # | Chapitre | Sections principales |
|---|----------|----------------------|
| 1 | **Optimizers** | Moving Average · EWMA · Gradient Descent · Momentum · RMSProp · Adam |
| 2 | **Réseaux de neurones récurrents** | Limites des ANN · Architecture RNN · # paramètres · Limites du RNN · GRU · LSTM |
| 3 | **Attention & Transformers** | Self-attention · Scaled dot-product · Multi-Head Attention · Encoder/Decoder Transformer |

Chaque chapitre est livré avec :
- un **chapitre du polycopié** (`chapitreX/chapitre.tex`),
- un jeu de **slides Beamer Metropolis 16:9** (`chapitreX/slides.tex`),
- un **TP** (énoncé + correction + seed Python).

Un **polycopié final** assemblé (`polycopie/polycopie.pdf`, 27 pages),
un **projet final intégrateur** (`projet-final/`) mobilisant les 3 chapitres,
une **activité réflexive** (`activite-reflexive/`) et la **fiche pédagogique
ECUE** au format Esprit (`Fiche Module/`) complètent le module.

## Récap des livrables

### Polycopié et slides

| Fichier | Pages | Description |
|---|---:|---|
| [`polycopie/polycopie.pdf`](polycopie/polycopie.pdf) | **27** | **Polycopié final** assemblé (book class) — page de garde + avant-propos + 3 chapitres + bibliographie thématique |
| [`chapitre1-optimizers/slides.pdf`](chapitre1-optimizers/slides.pdf) | 29 | Slides Ch.1 Optimiseurs (Metropolis 16:9) |
| [`chapitre1-optimizers/chapitre-standalone.pdf`](chapitre1-optimizers/chapitre-standalone.pdf) | 11 | Ch.1 polycopié en standalone |
| [`chapitre2-rnn/slides.pdf`](chapitre2-rnn/slides.pdf) | 29 | Slides Ch.2 RNN/GRU/LSTM |
| [`chapitre2-rnn/chapitre-standalone.pdf`](chapitre2-rnn/chapitre-standalone.pdf) | 9 | Ch.2 polycopié en standalone |
| [`chapitre3-attention/slides.pdf`](chapitre3-attention/slides.pdf) | 44 | Slides Ch.3 Attention/Transformers |
| [`chapitre3-attention/chapitre-standalone.pdf`](chapitre3-attention/chapitre-standalone.pdf) | 10 | Ch.3 polycopié en standalone |

### TPs (énoncé + correction + canevas + solution Python)

| TP | Énoncé | Correction | Code Python |
|---|---:|---:|---|
| TP1 Optimiseurs | [3 p](chapitre1-optimizers/tp1-optimizers/enonce.pdf) | [4 p](chapitre1-optimizers/tp1-optimizers/correction.pdf) | `tp1-optimizers/{seed,correction}.py` (testé NumPy) |
| TP2 RNN/GRU/LSTM | [3 p](chapitre2-rnn/tp2-rnn-lstm-gru/enonce.pdf) | [3 p](chapitre2-rnn/tp2-rnn-lstm-gru/correction.pdf) | `tp2-rnn-lstm-gru/{seed,correction}.py` (NumPy + Keras) |
| TP3 Attention | [3 p](chapitre3-attention/tp3-attention/enonce.pdf) | [3 p](chapitre3-attention/tp3-attention/correction.pdf) | `tp3-attention/{seed,correction}.py` (NumPy + Keras) |

### Projet final, activité réflexive et fiche

| Fichier | Pages | Description |
|---|---:|---|
| [`projet-final/sujet.pdf`](projet-final/sujet.pdf) | 4 | **Projet intégrateur** : prévision multi-horizon avec AdamW custom + LSTM + attention. Grille /100. |
| [`activite-reflexive/activite-reflexive.pdf`](activite-reflexive/activite-reflexive.pdf) | 2 | Auto-évaluation guidée (7 questions, non notée) |
| `Fiche Module/Fiche_OptimNum.docx` | — | **Fiche pédagogique ECUE** au format officiel Esprit (généré via `generate_fiche.py`) |
| [`LIVRABLE.md`](LIVRABLE.md) | — | Checklist de conformité (7 sections) |

### Statistiques globales

- **15 PDFs** produits, **184 pages** au total
- **102 frames** Beamer Metropolis 16:9 (29 + 29 + 44)
- **27 pages** de polycopié final assemblé
- **3 TPs** Python complets + **1 projet final** intégrateur
- **Reproductibilité** : `numpy.random.seed(42)`, encodage UTF-8 forcé
- **Démonstrations rigoureuses** : lemme de descente, variance des scores
  iid, permutation-équivariance de l'attention, # params RNN/GRU/LSTM

## Arborescence

```
.
├── README.md                       (ce fichier)
├── LIVRABLE.md                     (checklist conformité fiche)
├── .gitignore                      (LaTeX complet)
├── assets/                         (screenshots README)
├── preamble/
│   ├── macros.tex                  (macros math communes)
│   ├── slides-preamble.tex         (Beamer Metropolis 16:9)
│   ├── poly-preamble.tex           (book + tcolorbox)
│   └── td-tp-preamble.tex          (article + fancyhdr pour TPs)
├── chapitre1-optimizers/
│   ├── slides.{tex,pdf}            (29 frames)
│   ├── chapitre.tex                (contenu polycopié)
│   ├── chapitre-standalone.{tex,pdf}
│   └── tp1-optimizers/             (énoncé + correction + seed.py + correction.py)
├── chapitre2-rnn/                  (idem)
├── chapitre3-attention/            (idem, + figures/frame4.png)
├── polycopie/
│   └── polycopie.{tex,pdf}         (27 pages, 3 chapitres assemblés)
├── projet-final/
│   ├── sujet.{tex,pdf}             (4 pages, grille /100)
│   ├── seed/projet.py              (canevas étudiant)
│   └── correction/projet.py        (solution de référence)
├── activite-reflexive/
│   └── activite-reflexive.{tex,pdf}
├── Fiche Module/
│   ├── Fiche_OptimNum.docx         (fiche officielle ECUE)
│   └── generate_fiche.py           (script de génération reproductible)
├── _build_test/                    (skeletons de validation)
└── _archives/                      (sources Attention initiales + ressources)
```

## Conventions

- **Slides :** Beamer thème *Metropolis*, ratio 16:9, page de titre avec
  `Aymen Ben Brik` + `aymen.benbrik@esprit.tn` + `Esprit School of Business`.
- **Polycopié :** classe `book`, tcolorbox stylé (`defbox`, `thbox`,
  `propbox`, `exbox`, `rembox`, `infobox`, `warnbox`), fancyhdr.
- **TPs :** énoncé + correction + script Python `seed.py` (canevas
  étudiant) + `correction.py` (solution complète, testée pour les
  parties NumPy).
- **Polycopié = démonstrations complètes** ; polycopié + slides =
  exemples chiffrés (matrices/vecteurs explicites, vérifications,
  contre-exemples).
- **Code Python :** docstring d'en-tête `Auteur : Aymen Ben Brik` +
  `aymen.benbrik@esprit.tn`, `np.random.seed(42)`, encodage UTF-8.

## Compilation

```bash
# Polycopié final (27 pages)
cd polycopie && pdflatex polycopie.tex && pdflatex polycopie.tex

# Slides d'un chapitre
cd chapitre1-optimizers && pdflatex slides.tex && pdflatex slides.tex

# TP (énoncé + correction)
cd chapitre1-optimizers/tp1-optimizers
pdflatex enonce.tex && pdflatex enonce.tex
pdflatex correction.tex && pdflatex correction.tex

# Fiche module .docx (depuis le template ECUE311)
cd "Fiche Module" && python generate_fiche.py
```

> Compiler **deux fois** chaque .tex pour résoudre la TOC et les
> références croisées.

## Tableau d'avancement

| # | Étape | Statut |
|---|-------|--------|
| 1 | Repo + skeleton + préambules communs | ✅ |
| 2 | Ch.1 — chapitre polycopié (Optimizers) | ✅ |
| 3 | Ch.1 — slides | ✅ |
| 4 | Ch.1 — TP1 | ✅ |
| 5 | Ch.2 — chapitre polycopié (RNN/GRU/LSTM) | ✅ |
| 6 | Ch.2 — slides | ✅ |
| 7 | Ch.2 — TP2 | ✅ |
| 8 | Ch.3 — migration Attention vers Metropolis 16:9 | ✅ |
| 9 | Ch.3 — TP3 | ✅ |
| 10 | Polycopié final assemblé | ✅ |
| 11 | Projet final intégrateur | ✅ |
| 12 | Fiche module + activité réflexive + LIVRABLE.md | ✅ |
| 13 | Compilation finale + screenshots | ✅ |
| 14 | Tag de release | ⏳ |

---

\hfill *Aymen Ben Brik · aymen.benbrik@esprit.tn · Esprit School of Business*
