# Messwerte

Pro Versuch eine Mappe. Dort kommen die Rohdaten der Messungen hinein
(JSON oder CSV), dazu eine kurze Notiz, welcher Checkpoint und welche
Einstellungen verwendet wurden.

```text
basismodell/     Pretraining-Lauf und Perplexity des Ausgangsmodells
distillation/    Control-Modell und Distilled Student, dazu der Teacher
quantisierung/   FP16, INT8 und INT4 am selben Checkpoint
moe/             OLMoE gegen die dichten OLMo-Modelle
```

Bei den Inferenzmessungen halte ich jede Wiederholung einzeln fest und
berichte Median und Streuung, nicht einen Einzelwert. Läufe, die ich für die
Auswertung ausschliesse, bleiben mit der Begründung stehen.

Noch sind hier keine Ergebnisse. Der Hauptlauf steht aus.
