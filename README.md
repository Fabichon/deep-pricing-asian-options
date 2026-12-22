# Deep Pricing : options asiatiques par *differential learning*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fabichon/deep-pricing-asian-options/blob/master/Deep_Pricing_Asian_Options_NN.ipynb)

Un réseau de neurones qui price des options asiatiques **et leurs Greeks**, comparé à un Monte Carlo optimisé, **à précision égale**.

C'est la suite de [deep-pricing-black-scholes](https://github.com/Fabichon/deep-pricing-black-scholes). Le premier projet approximait une formule connue. Celui-ci s'attaque à un produit **sans formule fermée**, le Call asiatique arithmétique, et reprend trois pistes laissées ouvertes : un Gamma exploitable, le respect du non-arbitrage et un benchmark GPU contre GPU.

## Résultats clés

*Test sur 15 000 options jamais vues, NVIDIA GeForce RTX 3090.*

- **Apprendre les Greeks améliore tout.** À architecture et nombre de mises à jour égaux, l'erreur de prix est divisée par **2,5** (RMSE de 0,0094 € pour un prix moyen de 18,7 €) et celle de Vega par **6,0**.
- **Même Gamma, que le réseau n'a jamais vu,** passe d'un R² de 0,926 à **0,997**.
- **70 fois moins d'options d'entraînement.** Avec 1 000 options, le réseau différentiel bat le réseau classique qui en a vu 70 000, sur le prix et sur tous les Greeks.
- **Environ ×3 400 plus rapide que le Monte Carlo** pour le prix, et ×1 000 pour le prix et les Greeks, à erreur égale et sur le même GPU.

![Greeks](greeks_autograd.png)

## Le problème

Un Call asiatique paie l'écart entre la **moyenne** du sous-jacent et le strike :

$$\text{payoff} = \max\left(\frac{1}{M}\sum_{j=1}^{M} S_{t_j} - K,\ 0\right), \qquad M = 50$$

Sous Black-Scholes, une somme de log-normales n'est pas log-normale : il n'y a pas de formule fermée, il faut simuler. Un Monte Carlo précis coûte cher dès qu'on price des millions d'options ou de scénarios. L'idée est de payer ce coût une seule fois, pour entraîner un réseau.

## La méthode

### 1. Des labels précis : Monte Carlo avec variable de contrôle

L'option asiatique **géométrique**, elle, a une formule fermée (Kemna & Vorst, 1990) et suit de très près l'arithmétique. On simule les deux sur les mêmes trajectoires, et l'erreur connue sur l'une corrige l'autre. À 100 000 chemins, l'erreur sur le prix est divisée par **8,4**. La correction s'applique aussi à Delta, Vega et Gamma.

Dataset : 100 000 options, 100 000 chemins chacune, généré en 75 s. Erreur standard moyenne : 0,0021 €.

### 2. Un réseau qui apprend les dérivées

Le réseau est dérivé par `torch.autograd` pendant l'entraînement, et la perte pénalise aussi l'erreur sur Delta et Vega :

$$\mathcal L = \frac{\text{MSE}(C)}{\text{Var}(C)} + \lambda_\Delta \frac{\text{MSE}(\partial_S C)}{\text{Var}(\Delta)} + \lambda_{\mathcal V} \frac{\text{MSE}(\partial_\sigma C)}{\text{Var}(\mathcal V)} + \text{pénalité } C \le C_{BS}$$

Gamma n'est **jamais** dans la perte : il sert de test indépendant de la qualité des dérivées. Les poids sont choisis sur la validation, jamais sur le test.

> **Differential ML ou Sobolev training ?** Le *Differential Machine Learning* de Huge & Savine (2020) apprend sur des labels très bruités, une seule trajectoire par exemple. Ici, chaque label est une moyenne sur 100 000 chemins, ce qui se rapproche du *Sobolev training* (Czarnecki et al., 2017) : le principe est le même, le régime de bruit est différent.

### 3. Une comparaison qui isole chaque idée

Trois réseaux de même architecture (5-128-128-128-1, 33 921 paramètres), même nombre de mises à jour, 3 graines chacun (moyenne ± écart-type) :

| | ReLU, prix seul | SiLU, prix seul | SiLU différentiel |
|---|---|---|---|
| RMSE prix (€) | 0,0272 ± 0,0010 | 0,0236 ± 0,0012 | **0,0094 ± < 0,0001** |
| Erreur relative moyenne, prix ≥ 1 € (%) | 0,31 ± 0,01 | 0,24 ± 0,02 | **0,09 ± < 0,01** |
| R² Delta | 0,99845 ± 0,00011 | 0,99988 ± 0,00001 | **0,99999 ± < 0,00001** |
| R² Vega | 0,98659 ± 0,00049 | 0,99873 ± 0,00003 | **0,99997 ± < 0,00001** |
| R² Gamma (jamais appris) | -0,541 ± 0,000 | 0,926 ± 0,015 | **0,997 ± < 0,001** |
| Prix sous la borne géométrique (%) | 3,48 ± 0,35 | 1,33 ± 0,08 | **0,09 ± 0,03** |
| Prix au-dessus de Black-Scholes (%) | 0,80 ± 0,28 | 0,02 ± 0,01 | **0,00 ± 0,00** |

*Bornes de non-arbitrage vérifiées à 0,01 € près. Le ReLU est linéaire par morceaux, donc son Gamma est nul partout. C'était la limite du premier projet.*

## Combien de données faut-il ?

![Courbe d'apprentissage](learning_curve.png)

| Options d'entraînement | RMSE prix, SiLU | RMSE prix, SiLU différentiel |
|---|---|---|
| 1 000 | 0,0344 € | **0,0146 €** |
| 5 000 | 0,0250 € | **0,0119 €** |
| 20 000 | 0,0269 € | **0,0101 €** |
| 70 000 | 0,0236 € | **0,0094 €** |

Chaque option apporte trois informations au lieu d'une : le prix et deux pentes.

*Moyenne sur 3 graines, même nombre de mises à jour partout. Le jeu de validation (15 000 options) est le même pour tous et ne compte pas dans ces tailles. Une mise à jour différentielle coûte environ deux fois plus cher en calcul.*

## Vitesse à précision égale

Un réseau est toujours plus rapide qu'un Monte Carlo inutilement précis. Je cherche donc d'abord combien de chemins il faut au Monte Carlo pour atteindre **la même erreur que le réseau**, puis je compare les temps.

![Benchmark](benchmark.png)

| Sur le même GPU | Prix seul | Prix + Greeks |
|---|---|---|
| Chemins nécessaires au Monte Carlo | 12 628 | 19 138 |
| Monte Carlo, par option | 70 µs | 190 µs |
| Réseau, par option | 0,020 µs | 0,19 µs |
| **Gain de vitesse** | **×3 441** | **×998** |
| **Rentable à partir de** | 2,4 M d'options | 0,9 M d'options |

La dernière ligne compte : générer les données et entraîner le réseau prend 170 s. **Pour quelques milliers d'options, le Monte Carlo reste le bon choix.** Le réseau devient intéressant pour des calculs massifs et répétés : scénarios de risque, XVA, calibration.

Sans variable de contrôle, le Monte Carlo n'atteint pas la précision du réseau, même avec 100 000 chemins.

## Limites

- **Domaine d'entraînement.** S et K entre 50 et 150, T entre 0,1 et 2 ans, r entre 1 et 5 %, σ entre 10 et 50 %. En dehors, le réseau extrapole sans garantie.
- **Zone la plus difficile.** L'erreur est maximale à la monnaie et à maturité courte, là où Gamma est le plus fort ([carte d'erreur](error_heatmap.png)).
- **Non-arbitrage encouragé, pas garanti.** Le prix est positif par construction, mais les autres bornes viennent d'une pénalité ou de l'apprentissage.
- **Réglage sensible.** Avec un poids de 1 au lieu de 0,1 sur Vega, la MSE de prix en validation est environ 29 fois plus grande.
- **Modèle de marché simple.** Black-Scholes à volatilité constante, un seul sous-jacent, 50 dates fixes.
- **Monte Carlo perfectible.** Des suites quasi aléatoires (Sobol) réduiraient sans doute encore l'écart de vitesse.
- **Coût fixe partiel.** Le seuil de rentabilité compte un entraînement, pas la recherche des poids de la perte.

## Reproduire

```bash
git clone https://github.com/Fabichon/deep-pricing-asian-options.git
cd deep-pricing-asian-options
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                        # 23 tests
python Deep_Pricing_Asian_Options.py --quick  # version réduite, fonctionne aussi sans GPU
python Deep_Pricing_Asian_Options.py          # étude complète, GPU recommandé
```

Le dataset est généré automatiquement s'il est absent. Tous les chiffres de cette page viennent de [`results_summary.json`](results_summary.json).

```
├── generate_dataset.py                  # Monte Carlo GPU, variable de contrôle, formules fermées
├── model.py                             # Réseau, Greeks par autograd, entraînement différentiel
├── benchmark.py                         # Comparaison à précision égale, seuil de rentabilité
├── plots.py                             # Graphiques
├── Deep_Pricing_Asian_Options.py        # Pipeline complet
├── Deep_Pricing_Asian_Options_NN.ipynb  # Notebook exécuté
├── results_summary.json                 # Tous les résultats
└── tests/                               # Tests mathématiques et de bout en bout
```

Les tests vérifient notamment que l'option à une seule date redonne Black-Scholes (prix et Greeks), que la variable de contrôle ne biaise aucun estimateur, et que les Greeks géométriques correspondent aux différences finies.

## Pistes suivantes

- Apprendre seulement l'écart avec le prix géométrique, pour garantir la borne inférieure par construction.
- Labels à une seule trajectoire, le vrai régime de Huge & Savine, pour réduire le coût des données.
- Volatilité stochastique (Heston) et options à barrière.

## Références

- Kemna & Vorst (1990), *A Pricing Method for Options Based on Average Asset Values*
- Broadie & Glasserman (1996), *Estimating Security Price Derivatives Using Simulation*
- Czarnecki et al. (2017), *Sobolev Training for Neural Networks*
- Huge & Savine (2020), *Differential Machine Learning*

## Auteur

**Frank Danielou**, M1 Mathématiques Appliquées & IA, CY Cergy Paris Université. [GitHub](https://github.com/Fabichon) · [LinkedIn](https://www.linkedin.com/in/frank-danielou/)

Licence [MIT](LICENSE).
