# Prévoir une alerte vibratoire sur un roulement industriel

**Mini-projet d’EDS · Master 2 MSPRO · Mouvement brownien fractionnaire**

Lorsque la vibration est sous le seuil, quelle est la probabilité qu’au moins une des six prochaines mesures le dépasse ou l’atteigne ? Chaque mesure est espacée de dix minutes. L’objectif est de savoir si un technicien pourrait anticiper une alerte à l’horizon d’une heure.

Sur cet essai, **le modèle fractionnaire manque la première hausse brutale**. Le brownien classique donne les meilleures prévisions parmi les trois méthodes comparées. Les intervalles des deux modèles sont trop étroits pour décider seuls d’une intervention.

![Mesures du roulement 1 et prévisions décalées à leur date cible](results/vibrations.png)

## Du capteur à l’indice de suivi

Les données proviennent de l’[essai IMS de l’Université de Cincinnati diffusé par la NASA](https://data.nasa.gov/dataset/ims-bearings). Le programme lit la colonne `Bearing_1_RMS` du [fichier de caractéristiques calculées par aadil619261](https://github.com/aadil619261/Predictive-Maintenance-NASA-Bearing/blob/72a416dc6efdeb7c8123efee73a3e82802041a22/bearing_features.csv). Il utilise les valeurs efficaces (RMS) déjà extraites des signaux du deuxième essai. Les signaux bruts ne sont pas redistribués ici.

- Du 12 au 19 février 2004, on dispose de 984 relevés réguliers. Aux deux derniers instants, les quatre voies passent simultanément sous 10 % de leur médiane du premier jour. On écarte ces deux relevés de très faible amplitude. Leur cause reste inconnue.
- Les 687 premières mesures servent à estimer les paramètres. Les 295 suivantes servent au test chronologique. Les paramètres restent fixes pendant le test.
- On choisit comme seuil expérimental le double de la médiane des 144 premières mesures, soit $A_*=0{,}154853$. Ce choix illustre la méthode et ne constitue pas une norme industrielle.

Avec $A_0=0{,}074179$ et $A_t$ la vibration RMS du roulement 1, on reprend la normalisation du mémoire.

$$X_t=\\frac{A_t-A_0}{A_*-A_0},\\qquad D=1.$$

L’indice vaut zéro au départ et atteint un au seuil. Une baisse des vibrations ne prouve pas que la pièce se répare.

## Estimation à partir des mesures

Le modèle à bruit additif s’écrit $dX_t=\\mu\\,dt+\\sigma\\,dB_t^H$, soit $X_t=X_0+\\mu t+\\sigma B_t^H$. Une unité de temps représente dix minutes.

| Paramètre | Estimation | Interprétation |
|---|---:|---|
| $H$ | 0,20404 | Les accroissements successifs ont une corrélation négative dans le modèle ajusté. |
| $\\mu$ | 0,0004722 | Hausse moyenne estimée de l’indice par pas de dix minutes. |
| $\\sigma$ | 0,0171761 | Écart-type d’un accroissement sur un pas. |

On ajuste les 686 accroissements $y_i=X_i-X_{i-1}$ par maximum de vraisemblance gaussienne. Pour un candidat $H$, la matrice $R_H$ a pour entrée au décalage $k=|i-j|$ la quantité

$$r_H(k)=\\tfrac12\\left((k+1)^{2H}+|k-1|^{2H}-2k^{2H}\\right).$$

On factorise $R_H=LL^T$, puis on résout $Lv=y$ et $Lu=\\mathbf{1}$. Pour $n=686$, on obtient

$$\\widehat\\mu_H=\\frac{u^Tv}{u^Tu},\\qquad \\widehat\\sigma_H^2=\\frac{\\lVert v-\\widehat\\mu_H u\\rVert^2}{n}.$$

On minimise $n\\log\\widehat\\sigma_H+\\sum_i\\log L_{ii}$ sur $[0{,}001,0{,}999]$. La dérive est estimée librement. Pour le modèle classique, on fixe $H=0{,}5$ et on réestime les deux autres paramètres.

## Prévisions et résultats

À chaque date, on utilise les observations disponibles jusqu’à cette date. La factorisation triangulaire permet de reconstruire les innovations passées et de simuler les six prochaines innovations indépendantes. On conserve ainsi la dépendance entre le passé et le futur du MBF. La proportion de trajectoires qui atteignent 1 sur ces six dates estime le risque d’alerte (10 000 trajectoires, graine 20261230). Un passage entre deux relevés peut échapper au capteur.

| Méthode | Erreur absolue moyenne à 1 h | Score de Brier | Couverture de l’intervalle à 95 % |
|---|---:|---:|---:|
| Brownien fractionnaire | 0,27750 | 0,17794 | 23,1 % |
| Brownien classique | **0,23094** | **0,16823** | 50,7 % |
| Persistance du dernier niveau | 0,23102 | 0,23077 | — |

L’erreur et la couverture portent sur **290 prévisions** de l’indice à une heure. Le score de Brier est la moyenne des écarts au carré entre probabilité et événement observé. On le calcule uniquement aux **143 dates sous le seuil**, dont 33 sont suivies d’une alerte dans l’heure. La persistance attribue un risque nul à ces dates. Une erreur et un score plus faibles indiquent de meilleures prévisions. Les fenêtres se chevauchent et plusieurs prévisions peuvent concerner la même alerte.

**Exemple du 17 février.** À 06 h 32 min 39 s, l’indice vaut 0,410. Le MBF prévoit 0,395 une heure plus tard. Aucune des 10 000 trajectoires simulées ne franchit le seuil, alors que l’indice mesuré atteint 1,149 à 07 h 32 min 39 s. C’est le premier dépassement observé. Une fréquence simulée nulle ne garantit donc pas l’absence de risque.

La dispersion augmente fortement en fin d’essai. Une dérive et une volatilité constantes décrivent mal cette phase. La valeur de $H$ caractérise la période d’ajustement et peut aussi refléter le bruit de mesure. Avant tout usage opérationnel, il faudrait tester une volatilité variable sur d’autres roulements et valider le seuil avec les responsables de maintenance. Cette étude ne permet pas de déduire une date de panne.

## Reproduire l’étude

Avec Python 3.12, depuis la racine du dépôt, dans un environnement virtuel actif, exécuter

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

Le premier lancement télécharge le CSV à une révision fixe et vérifie son empreinte SHA-256. Pour une exécution hors ligne, placer le fichier original inchangé dans `data/bearing_features.csv`. Les tests vérifient la covariance du MBF, le cas brownien et l’absence d’effet des mesures futures sur une prévision passée.

- [Code de l’étude](analysis.py)
- [Paramètres et indicateurs](results/summary.json)
- [Prévisions par date](results/forecasts.csv) — `origin` donne la date de calcul, `actual_1h` le niveau observé une heure après, `hit_1h` indique une alerte dans l’heure. Les suffixes `lo` et `hi` donnent les bornes gaussiennes à 95 %, `mean` la moyenne prévue et `risk` le risque simulé.
