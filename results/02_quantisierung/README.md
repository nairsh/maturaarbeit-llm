# Quantisierung

Alle Varianten stammen vom Basismodell. INT8 und INT4 quantisieren mit TorchAO nur die Gewichte der linearen Schichten; die Embeddings bleiben FP16.

| Variante | Gewichtsdatei (MiB) | Peak GPU-Speicher (MiB) | Tokens/s | FineWeb PPL | WikiText PPL |
|---|---:|---:|---:|---:|---:|
| FP16 | 58,0 | 69,1 | 318,4 | 39,28 | 116,46 |
| INT8 | 41,3 | 52,3 | 176,1 | 39,29 | 116,46 |
| INT4 | 44,2 | 55,0 | 159,4 | 41,48 | 122,26 |

INT8 hält die Qualität, INT4 verschlechtert sie. Beide waren in dieser Umsetzung langsamer als FP16; bei einem so kleinen Modell ist das keine allgemeine Aussage über quantisierte Modelle.

```bash
python quantize.py --checkpoint runs/pretrain-seed1337/latest.pt --out quantized
python quantization_benchmark.py --checkpoint runs/pretrain-seed1337/latest.pt --tokenizer data/tokenizer.json --fineweb-test data/raw/test.jsonl --wikitext-test data/wikitext-103-test.jsonl --artifacts quantized --out runs/quantization-evaluation
```

- `measurements/`: Messungen
- [Abbildung 3](../../plots/figures/Abbildung_3_Quantisierung.png)
