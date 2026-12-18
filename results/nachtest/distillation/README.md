# Nachtest: Distillation

Die Leerzeichen am Übergang zwischen Textanfang und Fortsetzung wurden vereinheitlicht und 2'000 Paare zurückgehalten. Beide Zweige trainierten auf denselben 149'613 Anfängen mit je 49'642'968 Fortsetzungstokens.

Die Einstellung wurde nur nach Validierungsverlust gewählt:

| Pilot | Einstellung | Endverlust |
|---|---|---:|
| K1, gewählt | Neuer Optimizer; Lernrate 3e-5 bis 3e-6; 100 Aufwärmschritte; nur Fortsetzung | 3,9423 |
| K2 | Optimizer der Basis; 6e-5 bis 6e-6; kein Aufwärmen; nur Fortsetzung | 4,0011 |
| K3 | Wie K2, zusätzlich Verlust auf dem Textanfang | 4,0255 |

Kein Pilot erreichte die vorab festgelegte Grenze von 3,85.

| Modell | FineWeb PPL | WikiText PPL | Mensch BPB | Lehrer BPB |
|---|---:|---:|---:|---:|
| Basis | 39,28 | 116,46 | 1,1280 | 1,0149 |
| Kontrolle | 43,92 ± 0,11 | 126,10 ± 0,20 | 1,1279 ± 0,0000 | 1,0156 ± 0,0001 |
| Student | 51,53 ± 0,27 | 172,89 ± 1,39 | 1,1838 ± 0,0002 | 0,9194 ± 0,0001 |

Mittelwert ± Standardabweichung aus drei Seeds. BPB = Bits pro Byte auf den zurückgehaltenen menschlichen bzw. Lehrer-Fortsetzungen derselben 2'000 Anfänge; kleiner ist besser.

Der Student wird auf Lehrertexten besser und auf menschlichen und allgemeinen Testtexten schlechter. Eine menschliche Bewertung der Texte wurde nicht durchgeführt.

`distill_generate.py` erzeugt die Fortsetzungen. `rebuild_pairs.py` vereinheitlicht die Übergänge und trennt die zurückgehaltenen Paare ab. `distill_train.py` bereitet die Daten vor und trainiert beide Zweige mit den Seeds 1337, 42 und 2026. Die allgemeinen Testdaten werden mit `evaluate.py`, die zurückgehaltenen Paare mit `eval_pairs.py` bewertet.

- `measurements/`: Testwerte (JSON)
- [Abbildung 5](../../../plots/figures/Abbildung_5_Distillation.png)
- [Abbildung 8](../../../plots/figures/Abbildung_8_Distillation_Validation.png)
