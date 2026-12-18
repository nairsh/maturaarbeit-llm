# Messbedingungen

Diese Bedingungen halte ich bei allen Inferenzmessungen konstant:

- Batch-Grösse 1, 128 Eingabetokens, 32 Ausgabetokens
- fünf Messläufe, zwei Aufwärmläufe
- RTX 5090, greedy Decoding

Erfasst werden pro Messung:

- Gewichtsspeicher des Modells
- Peak Inferenz-VRAM
- Tokens pro Sekunde
- Latenz pro Token
- Perplexity beziehungsweise Bits pro Byte

Bei der Quantisierung werden die Gewichte der linearen Schichten quantisiert. Die Embeddings bleiben in FP16. Für MoE wird die Qualität mit BPB auf denselben 300 Testdokumenten gemessen.
