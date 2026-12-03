# BPC-UIM Projekt – Detekce diabetické retinopatie z obrazu sítnice

## Cíl
Provést co možná nejpřesnější predikci přítomnosti známek diabetické retinopatie z příznaků extrahovaných algoritmy zpracování obrazu z fotografií sítnice.

## Postup při předzpracování dat
### Při trénování modelu
1. Odstranění řádků s kvalitou == 0, aby nedocházelo ke zkreslení při trénování
2. Rozdělení dat na trénovací (80 %) a testovací (20%); trénovací dále rozdělit do 5 foldů kvůli použití cross-validace (4 foldy jsou použity pro trénování a 1 je použit pro validaci)
3. 
