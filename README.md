# Maturaarbeit: Effizienz von Sprachmodellen

Sharath Nair, V4h, KME

Code und Messdaten zu meiner Maturaarbeit über Quantisierung, Knowledge Distillation und Mixture of Experts.

## Ergebnisse

| Modell | FineWeb-Edu PPL | WikiText-103 PPL |
|---|---:|---:|
| Basismodell | 39,28 | 116,46 |
| INT8 | 39,29 | 116,46 |
| INT4 | 41,48 | 122,26 |
| Kontrolle, Nachtest | 43,92 | 126,10 |
| Student, Nachtest | 51,53 | 172,89 |

| MoE-Fallstudie | Peak-VRAM (GB) | Tokens/s | BPB |
|---|---:|---:|---:|
| OLMo-2 1B | 3,00 | 143,0 | 0,7269 |
| OLMoE 1B-7B | 13,87 | 13,2 | 0,6610 |
| OLMo-2 7B | 14,70 | 67,1 | 0,6412 |

PPL = Perplexity, BPB = Bits pro Byte. Bei beiden Grössen gilt: kleiner ist besser. Die Werte des Distillation-Nachtests sind Mittelwerte aus drei Läufen.

- [Basismodell](results/01_basismodell/README.md)
- [Quantisierung](results/02_quantisierung/README.md)
- [Distillation](results/03_distillation/README.md) und [Nachtest](results/nachtest/distillation/README.md)
- [Mixture of Experts](results/04_moe/README.md)
- [Abbildungen 3, 5, 6, 7 und 8](plots/README.md)

## Aufbau und Ausführung

Die Python-Dateien im Hauptordner enthalten die Datenaufbereitung, das Training und die Messungen. Die Messdaten liegen in `results/`, der Code zu den Diagrammen in `plots/`. Die Trainingsdaten und Modellstände sind wegen ihrer Grösse nicht enthalten.

```bash
python -m pip install -r requirements.txt

python prepare.py fetch --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
python prepare.py tokenizer
python prepare.py encode
python train.py --out runs/pretrain-seed1337
```

Die weiteren Messungen sind in den Ergebnisordnern beschrieben. Für Einzelheiten zur Datenaufteilung und Messumgebung siehe [Reproduzierbarkeit](reproducibility/README.md).

Die Diagramme lassen sich aus den vorhandenen Messdaten ohne GPU erstellen:

```bash
python plots/plot_results.py
```

Der Modellcode basiert auf [nanoGPT](https://github.com/karpathy/nanoGPT) von Andrej Karpathy, Commit `3adf61e` ([MIT-Lizenz](LICENSE)). Der Code wurde mit Unterstützung von KI-Werkzeugen entwickelt.
