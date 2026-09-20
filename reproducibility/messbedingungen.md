# Messbedingungen

Diese Bedingungen halte ich bei allen Inferenzmessungen konstant:

- feste Batch-Grösse, feste Anzahl Input-Tokens, feste Anzahl Output-Tokens
- mindestens fünf Wiederholungen pro Messung, berichtet werden Median und Streuung
- Aufwärmläufe vor der eigentlichen Messung, die nicht in die Auswertung einfliessen
- dieselbe GPU, dieselben Treiber- und Bibliotheksversionen, keine weiteren Prozesse
- dieselbe Inferenz-Implementierung für alle Präzisionsstufen

Erfasst werden pro Messung:

- Gewichtsspeicher des Modells
- Peak Inferenz-VRAM
- Tokens pro Sekunde
- Latenz pro Token
- Perplexity beziehungsweise Bits pro Byte

Bei der Quantisierung halte ich zusätzlich fest, welche Tensoren quantisiert
werden. Embedding und Ausgabeschicht bleiben voraussichtlich in FP16.
