# BPC-UIM Projekt – Detekce diabetické retinopatie z obrazu sítnice

## Cíl
Provést co možná nejpřesnější predikci přítomnosti známek diabetické retinopatie z příznaků extrahovaných algoritmy zpracování obrazu z fotografií sítnice.

## Předzpracování trénovacích dat
1. Odstranění řádků s kvalitou rovnou 0, aby nedocházelo ke zkreslení při trénování
2. Rozdělení dat na trénovací (80 %) a testovací (20%); trénovací dále rozdělit do 5 foldů kvůli použití cross-validace (4 foldy jsou použity pro trénování a 1 je použit pro validaci); výsledný model je pak natrénován na celém datasetu
3. Odstranění outlierů ze sloupců `vzdalenost_makula_papila` a `prumer_papily`
4. Výběr příznaků – odstranění sloupců kvalita a target, aby jejich hodnoty neovlivňovali trénování
5. Logaritmizace sloupců exsudaty
6. Doplnění chybějících hodnot (NaN) pomocí k-NN (podle 5 nejbližších sousedů)
7. Standardizace upraveného datasetu s průměrem a směrodatnou odchylkou z trénovacích dat
8. Uložení natrénovaného předzpracování do souboru `predzpracovani.joblib`

## Trénování modelu – LOGISTICKÁ REGRESE
Jako způsob pro binární klasifikaci dat byla zvolena motoda logistické regrese.

**Hyperparametry:**

Síla regularizace (c): 300

Práh klasifikace: 0.64

Po natrénování se model uloží do `model.joblib`

## Instalace potřebných balíčků

Před použitím projektu je nejdříve potřeba nainstalovat balíčky ze souboru `requirements.txt` a to pomocí příkazu:

```bash
pip install -r requirements.txt
```

## Výsledky trénování

Výsledky natrénování jsou uloženy ve složce `models\` – natrénované předzpracování v souboru `predzpracovani.joblib`, natrénovaný model v souboru `model.joblib`

