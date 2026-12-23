# Deep Pricing : options asiatiques par *differential learning*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fabichon/deep-pricing-asian-options/blob/master/Deep_Pricing_Asian_Options_NN.ipynb)

Un réseau de neurones qui price des options asiatiques **et leurs Greeks**, comparé à un Monte Carlo optimisé, **à précision égale**, et à une approximation analytique de référence.

C'est la suite de [deep-pricing-black-scholes](https://github.com/Fabichon/deep-pricing-black-scholes). Le premier projet approximait une formule connue. Celui-ci s'attaque à un produit **sans formule fermée exacte**, le Call asiatique arithmétique, et reprend trois pistes laissées ouvertes : un Gamma exploitable, le respect du non-arbitrage et un benchmark GPU contre GPU.

## Résultats clés

*Options jamais vues à l'entraînement : 15 000 pour le prix, 2 000 pour les Greeks et la vitesse. NVIDIA GeForce RTX 3090.*

- **Apprendre les Greeks donne de bien meilleurs Greeks.** À temps de calcul égal, l'erreur de Delta est divisée par **1,5** et celle de Vega par **3,2**.
- **Même Gamma, que le réseau n'a jamais vu,** passe d'un R² de 0,967 à **0,997**.
- **Sur le prix, le gain est plus modeste.** L'erreur est divisée par 2,5 à nombre de mises à jour égal, mais par 1,2 seulement à temps de calcul égal (RMSE de 0,0094 € pour un prix moyen de 18,7 €).
- **70 fois moins d'options pour les Greeks.** Entraîné sur 1 000 options, le réseau différentiel a de meilleurs Greeks que le réseau classique qui en a vu 70 000.
- **Environ ×2 200 plus rapide que le Monte Carlo** pour le prix, et ×810 pour le prix et les Greeks, à erreur égale et sur le même GPU.
- **Mais une approximation analytique fait mieux sur ce produit précis.** Sous Black-Scholes, la borne de Curran et Rogers-Shi est plus précise que le réseau. Je l'ai incluse dans le benchmark : elle montre où un réseau est utile, et où il ne l'est pas.

![Greeks](greeks_autograd.png)

## Le problème

Un Call asiatique paie l'écart entre la **moyenne** du sous-jacent et le strike :

$$\text{payoff} = \max\left(\frac{1}{M}\sum_{j=1}^{M} S_{t_j} - K,\ 0\right), \qquad M = 50$$

Sous Black-Scholes, une somme de log-normales n'est pas log-normale : il n'y a pas de formule fermée exacte. La méthode générale est la simulation, mais un Monte Carlo précis coûte cher dès qu'on price des millions d'options ou de scénarios. L'idée est de payer ce coût une seule fois, pour entraîner un réseau.

**Pourquoi Black-Scholes, alors ?** C'est un banc d'essai contrôlé. Il existe des approximations analytiques rapides (Turnbull & Wakeman, Curran, Rogers & Shi) et des bornes exactes, donc chaque résultat du réseau peut être vérifié. La méthode, elle, n'utilise pas la forme log-normale : elle vise les modèles où ces approximations n'existent pas ou deviennent bien plus lourdes. Sous volatilité stochastique, par exemple, la borne se généralise, mais par inversion de Fourier (Fusai & Kyriakou, 2016). Ce projet ne teste pas encore ces modèles.

## La méthode

### 1. Des labels précis : Monte Carlo avec variable de contrôle

L'option asiatique **géométrique**, elle, a une formule fermée (Kemna & Vorst, 1990) et suit de très près l'arithmétique. On simule les deux sur les mêmes trajectoires, et l'erreur connue sur l'une corrige l'autre. À 100 000 chemins, l'erreur est divisée par **7,8** sur le prix, 2,8 sur Delta et 4,8 sur Vega.

Dataset : 100 000 options, 100 000 chemins chacune, généré en 75 s. Erreur standard moyenne : 0,0021 €.

### 2. Un réseau qui apprend les dérivées

Le réseau est dérivé par `torch.autograd` pendant l'entraînement, et la perte pénalise aussi l'erreur sur Delta et Vega :

$$\mathcal L = \frac{\text{MSE}(C)}{\text{Var}(C)} + \lambda_\Delta \frac{\text{MSE}(\partial_S C)}{\text{Var}(\Delta)} + \lambda_{\mathcal V} \frac{\text{MSE}(\partial_\sigma C)}{\text{Var}(\mathcal V)} + \text{pénalité } C \le C_{BS}$$

Gamma n'est **jamais** dans la perte : il sert de test indépendant de la qualité des dérivées. Les poids sont choisis sur la validation, jamais sur le test.

> **Differential ML ou Sobolev training ?** Le *Differential Machine Learning* de Huge & Savine (2020) apprend sur des labels très bruités, une seule trajectoire par exemple. Ici, chaque label est une moyenne sur 100 000 chemins, ce qui se rapproche du *Sobolev training* (Czarnecki et al., 2017) : le principe est le même, le régime de bruit est différent.

### 3. Une comparaison à budget égal

Même architecture partout (5-128-128-128-1, 33 921 paramètres), 3 graines par colonne (moyenne ± écart-type). Une mise à jour différentielle coûte un peu plus de deux fois plus de calcul. La colonne « 2× plus long » donne donc au réseau classique un temps de calcul presque égal (environ 10 % de moins) : c'est elle qu'il faut comparer à la dernière.

| | ReLU, prix seul | SiLU, prix seul | SiLU, prix seul, 2× plus long | SiLU différentiel |
|---|---|---|---|---|
| Mises à jour | 27 400 | 27 400 | 54 800 | 27 400 |
| RMSE prix (€) | 0,0272 ± 0,0012 | 0,0236 ± 0,0015 | 0,0110 ± 0,0001 | **0,0094 ± < 0,0001** |
| Erreur relative moyenne, prix ≥ 1 € (%) | 0,31 ± 0,01 | 0,24 ± 0,03 | 0,11 ± 0,01 | **0,09 ± < 0,01** |
| R² Delta | 0,99845 ± 0,00014 | 0,99988 ± 0,00001 | 0,99997 ± < 0,00001 | **0,99999 ± < 0,00001** |
| R² Vega | 0,98659 ± 0,00060 | 0,99873 ± 0,00003 | 0,99964 ± 0,00003 | **0,99997 ± < 0,00001** |
| R² Gamma (jamais appris) | -0,541 ± 0,000 | 0,926 ± 0,019 | 0,967 ± 0,014 | **0,997 ± < 0,001** |
| Prix sous la borne géométrique (%) | 3,48 ± 0,43 | 1,33 ± 0,10 | 0,37 ± 0,02 | **0,09 ± 0,03** |
| Prix au-dessus de Black-Scholes (%) | 0,80 ± 0,35 | 0,02 ± 0,02 | 0,00 ± 0,00 | **0,00 ± 0,00** |

*Bornes de non-arbitrage vérifiées à 0,01 € près.*

- **SiLU contre SiLU différentiel** isole l'effet des Greeks dans la perte : tout le reste est identique.
- **ReLU contre SiLU** change trois choses à la fois : l'activation, la sortie rendue positive (softplus) et la pénalité Black-Scholes. Une seule conclusion est certaine : le ReLU est linéaire par morceaux, donc son Gamma est nul partout. C'était la limite du premier projet.

## Combien de données faut-il ?

![Courbe d'apprentissage](learning_curve.png)

| Options d'entraînement | Prix, SiLU 2× plus long | Prix, différentiel | Vega, SiLU 2× plus long | Vega, différentiel |
|---|---|---|---|---|
| 1 000 | 0,0275 € | 0,0146 € | 0,465 | 0,138 |
| 5 000 | 0,0132 € | 0,0119 € | 0,254 | 0,083 |
| 20 000 | 0,0119 € | 0,0101 € | 0,241 | 0,071 |
| 70 000 | 0,0110 € | 0,0094 € | 0,220 | 0,069 |

Chaque option apporte trois informations au lieu d'une : le prix et deux pentes. L'avantage est net sur les Greeks à toutes les tailles. Sur le prix, l'erreur est divisée par 1,9 avec 1 000 options, puis l'écart se réduit à 1,2 avec 70 000.

*RMSE moyenne sur 3 graines, à temps de calcul comparable. Le jeu de validation (15 000 options) est le même pour tous et ne compte pas dans ces tailles.*

## Vitesse à précision égale

Un réseau est toujours plus rapide qu'un Monte Carlo inutilement précis. Je cherche donc d'abord combien de chemins il faut au Monte Carlo pour atteindre **la même erreur que le réseau**, puis je compare les temps, transferts de données compris.

![Benchmark](benchmark.png)

| Sur le même GPU | Prix seul | Prix + Greeks |
|---|---|---|
| Chemins nécessaires au Monte Carlo | ≈ 13 100 | ≈ 17 500 |
| Monte Carlo, par option | 56 µs | 130 µs |
| Réseau, par option | 0,026 µs | 0,17 µs |
| Approximation analytique, par option | 0,056 µs | 0,073 µs |
| **Gain du réseau sur le Monte Carlo** | **≈ ×2 200** | **≈ ×810** |
| **Rentable face au Monte Carlo à partir de** | 3,1 M d'options | 1,3 M d'options |
| Idem, avec la recherche des poids | 10,7 M d'options | 4,5 M d'options |

Les deux dernières lignes comptent : générer les données et entraîner le réseau prend 176 s, et 601 s avec la recherche des poids de la perte. **Pour quelques milliers d'options, le Monte Carlo reste le bon choix.** Le réseau devient intéressant pour des calculs massifs et répétés : scénarios de risque, XVA, calibration.

Sans variable de contrôle, le Monte Carlo n'atteint pas la précision du réseau, même avec 100 000 chemins.

### Et l'approximation analytique ?

Conditionner par la moyenne géométrique donne une borne inférieure très serrée du prix : une racine en dimension 1, puis une somme de 50 fonctions de répartition ([`analytic.py`](analytic.py)).

| RMSE sur 2 000 options | Prix (€) | Delta | Vega |
|---|---|---|---|
| Approximation analytique | **0,0045** | **0,00011** | **0,034** |
| Réseau différentiel | 0,0090 | 0,00153 | 0,062 |

Elle est plus précise que le réseau, 2,3 fois plus rapide avec les Greeks (mais 2,2 fois plus lente pour le prix seul), et elle ne demande aucun entraînement. **Pour ce produit sous Black-Scholes, c'est elle qu'il faut utiliser.** Le réseau garde un avantage : sa méthode ne dépend pas du modèle, il suffit de savoir simuler.

## Limites

- **Domaine d'entraînement.** S et K entre 50 et 150, T entre 0,1 et 2 ans, r entre 1 et 5 %, σ entre 10 et 50 %. En dehors, le réseau extrapole sans garantie.
- **Zone la plus difficile.** L'erreur est maximale à la monnaie et à maturité courte, là où Gamma est le plus fort ([carte d'erreur](error_heatmap.png)).
- **Non-arbitrage encouragé, pas garanti.** Le prix est positif par construction, mais les autres bornes viennent d'une pénalité ou de l'apprentissage.
- **Réglage sensible.** Avec un poids de 1 au lieu de 0,1 sur Vega, l'erreur quadratique de prix en validation est plus de 4 fois plus grande que celle du SiLU entraîné **sans** les Greeks. L'apprentissage différentiel n'aide donc le prix que si ce poids est bien choisi.
- **Réglage inégal.** Les poids du réseau différentiel ont été choisis parmi quatre combinaisons. Le réseau classique n'a pas eu de recherche équivalente.
- **Modèle de marché simple.** Black-Scholes à volatilité constante, un seul sous-jacent, 50 dates fixes.
- **Monte Carlo perfectible.** Des suites quasi aléatoires (Sobol) réduiraient sans doute encore l'écart de vitesse.

## Reproduire

```bash
git clone https://github.com/Fabichon/deep-pricing-asian-options.git
cd deep-pricing-asian-options
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                        # 28 tests
python Deep_Pricing_Asian_Options.py --quick  # version réduite, fonctionne aussi sans GPU
python Deep_Pricing_Asian_Options.py          # étude complète, GPU recommandé
```

La version réduite écrit dans `quick_results/`, sans toucher aux résultats publiés. Le dataset est généré automatiquement s'il est absent. Les résultats de cette page viennent de [`results_summary.json`](results_summary.json).

```
├── generate_dataset.py                  # Monte Carlo GPU, variable de contrôle, formules fermées
├── analytic.py                          # Approximation analytique (Curran, Rogers & Shi)
├── model.py                             # Réseau, Greeks par autograd, entraînement différentiel
├── benchmark.py                         # Comparaison à précision égale, seuil de rentabilité
├── plots.py                             # Graphiques
├── Deep_Pricing_Asian_Options.py        # Pipeline complet
├── Deep_Pricing_Asian_Options_NN.ipynb  # Notebook exécuté
├── results_summary.json                 # Tous les résultats
└── tests/                               # Tests mathématiques et de bout en bout
```

Les tests vérifient notamment que l'option à une seule date redonne Black-Scholes (prix et Greeks), que la variable de contrôle ne biaise aucun estimateur, que l'approximation analytique reste entre le prix géométrique et le Monte Carlo, et que les Greeks géométriques correspondent aux différences finies.

## Pistes suivantes

- Apprendre seulement l'écart avec le prix géométrique, pour garantir la borne inférieure par construction.
- Labels à une seule trajectoire, le vrai régime de Huge & Savine, pour réduire le coût des données.
- Volatilité stochastique : c'est l'objet de la suite, [deep-pricing-heston](https://github.com/Fabichon/deep-pricing-heston).
- Options à barrière, où la formule utilisée ici ne s'applique plus directement.

## Références

- Kemna & Vorst (1990), *A Pricing Method for Options Based on Average Asset Values*
- Turnbull & Wakeman (1991), *A Quick Algorithm for Pricing European Average Options*
- Curran (1994), *Valuing Asian and Portfolio Options by Conditioning on the Geometric Mean Price*
- Rogers & Shi (1995), *The Value of an Asian Option*
- Broadie & Glasserman (1996), *Estimating Security Price Derivatives Using Simulation*
- Fusai & Kyriakou (2016), *General Optimized Lower and Upper Bounds for Discrete and Continuous Arithmetic Asian Options*
- Czarnecki et al. (2017), *Sobolev Training for Neural Networks*
- Huge & Savine (2020), *Differential Machine Learning*

## Auteur

**Frank Danielou**, M1 Mathématiques Appliquées & IA, CY Cergy Paris Université. [GitHub](https://github.com/Fabichon) · [LinkedIn](https://www.linkedin.com/in/frank-danielou/)

Licence [MIT](LICENSE).
