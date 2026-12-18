# Basismodell

GPT mit 30'384'000 Parametern (10 Schichten, Breite 384, 6 Attention Heads, Kontext 1024, Wortschatz 32'000), trainiert mit 600 Millionen FineWeb-Edu-Tokens auf einer RTX 5090.

| Testkorpus | Perplexität | Bits pro Byte |
|---|---:|---:|
| FineWeb-Edu | 39,28 | 1,1509 |
| WikiText-103 | 116,46 | 1,5772 |

WikiText wurde zeilenweise ausgewertet und ist deshalb nicht direkt mit anderen WikiText-Benchmarks vergleichbar.

Nach dem Training wird das Modell mit `evaluate.py` ausgewertet. Die WikiText-Testdatei aus der im Manifest angegebenen Revision wird mit `prepare_external.py` aufbereitet.

- `measurements/`: Testwerte
- `records/`: aufgezeichnete Validierungswerte und Datenmanifeste
- [Abbildung 7](../../plots/figures/Abbildung_7_Pretraining.png)
