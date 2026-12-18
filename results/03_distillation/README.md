# Knowledge Distillation

Zwei Kopien des Basismodells wurden auf denselben 151'642 Textanfängen mit je 50'341'875 Fortsetzungstokens weitertrainiert. Das Kontrollmodell lernte menschliche Fortsetzungen, der Student Fortsetzungen von DeepSeek V4 Flash 0731. Beide Zweige wurden mit drei Seeds trainiert.

| Modell | FineWeb-Edu PPL | WikiText-103 PPL |
|---|---:|---:|
| Basismodell | 39,28 | 116,46 |
| Kontrolle | 48,90 | 138,42 |
| Student | 61,78 | 249,04 |

Die Qualität beider Modelle verschlechterte sich. Die Ursachen wurden im [Nachtest](../nachtest/distillation/README.md) untersucht.

Die Dateien in `measurements/` dokumentieren die Testwerte, die Einstellungen der Teacher-Generierung und den Validierungsverlust aller zwölf Läufe aus Hauptversuch und Nachtest.
