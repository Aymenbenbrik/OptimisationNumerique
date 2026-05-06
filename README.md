# Optimisation numérique — Module Esprit School of Business

**Responsable du module :** Aymen Ben Brik
**Adresse pro :** aymen.benbrik@esprit.tn
**Établissement :** Esprit School of Business
**Année universitaire :** 2025–2026

> Module *Optimisation numérique* (code ECUE à compléter) — orienté
> Deep Learning : optimiseurs, réseaux récurrents (RNN, GRU, LSTM),
> mécanisme d'attention et Transformers.

---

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

Un **polycopié final** (`polycopie/polycopie.tex`) regroupe les trois
chapitres, et un **projet final intégrateur** (`projet-final/`) mobilise
les notions des trois chapitres.

## Arborescence

```
.
├── preamble/
│   ├── macros.tex                  # macros math communes
│   ├── slides-preamble.tex         # préambule Beamer Metropolis 16:9
│   └── poly-preamble.tex           # préambule book + tcolorbox (polycopié)
├── chapitre1-optimizers/
│   ├── slides.tex                  # slides du chapitre 1
│   ├── chapitre.tex                # contenu polycopié du chapitre 1
│   └── tp1-optimizers/             # énoncé + correction + seed
├── chapitre2-rnn/                  # idem
├── chapitre3-attention/            # idem (migré depuis Cours Attention.tex)
├── polycopie/
│   └── polycopie.tex               # polycopié final (book class)
├── projet-final/
│   └── sujet.tex                   # projet intégrateur
├── _build_test/                    # tests de compilation
└── _archives/                      # ressources brutes (docx, notebooks, zips)
```

## Conventions

- **Slides :** Beamer thème *Metropolis*, ratio 16:9, page de titre avec
  `Aymen Ben Brik` + `aymen.benbrik@esprit.tn` + `Esprit School of Business`.
- **Polycopié :** classe `book`, tcolorbox stylé (`defbox`, `thbox`,
  `propbox`, `exbox`, `rembox`), fancyhdr `Optimisation numérique — Aymen Ben Brik`.
- **TPs :** énoncé + correction + script Python `seed.py` reproductible.
- **Polycopié = démonstrations complètes** ; polycopié + slides = exemples
  chiffrés (matrices/vecteurs explicites, vérifications, contre-exemples).
- **Code Python :** docstring d'en-tête `Auteur : Aymen Ben Brik` +
  `aymen.benbrik@esprit.tn`.

## Compilation

```bash
# Slides du chapitre 1
cd chapitre1-optimizers && pdflatex slides.tex && pdflatex slides.tex

# Chapitre du polycopié (build standalone, voir chapitre-standalone.tex)
cd chapitre1-optimizers && pdflatex chapitre-standalone.tex

# Polycopié final
cd polycopie && pdflatex polycopie.tex && pdflatex polycopie.tex
```

> Compiler **deux fois** pour résoudre la table des matières et les
> références croisées.

## État d'avancement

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
| 13 | Compilation finale + screenshots | ⏳ |
| 14 | Tag de release | ⏳ |
