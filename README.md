# Maturaarbeit: Effizienz von Sprachmodellen

Sharath Nair, V4h, KME — Maturaarbeit Informatik, HS 2026

Hier liegen der Code und die Messwerte zum experimentellen Teil meiner
Maturaarbeit. Ich untersuche, wie sich ausgewählte Methoden zur
Modelloptimierung auf das Verhältnis zwischen Inferenzaufwand und
Modellqualität auswirken. Methode, Hauptergebnisse und Diskussion stehen in
der schriftlichen Arbeit; dieses Repository ersetzt den gedruckten Anhang.

## Die Versuche

**Basismodell.** Ich trainiere einen GPT-artigen Decoder-only-Transformer mit
ungefähr 30 Millionen Parametern: 10 Layer, Hidden Dimension 384, 6 Attention
Heads, Kontextlänge 1024, Vokabular ungefähr 32'000 Tokens. Als Trainingsdaten
verwende ich einen festen Ausschnitt von ungefähr 600 Millionen Tokens aus
FineWeb-Edu. Das Training läuft auf einer AWS-GPU.

**Knowledge Distillation.** Aus demselben Pretraining-Checkpoint erstelle ich
zwei identische Kopien. Beide werden mit ungefähr 50 Millionen zusätzlichen
Target-Tokens weitertrainiert. Die eine lernt auf menschlichen Fortsetzungen
aus dem Originaldatensatz, die andere auf Fortsetzungen, die ein deutlich
grösseres Teacher-Modell (Qwen3.8-27B) erzeugt hat. Es handelt sich um
Sequence-Level Distillation.

**Quantization.** Am ursprünglichen Pretraining-Checkpoint vergleiche ich FP16,
INT8 und INT4 als Weight-only Quantization. Gemessen werden Gewichtsgrösse,
Peak VRAM, Tokens pro Sekunde, Latenz und Perplexity.

**Mixture of Experts.** MoE untersuche ich als Fallstudie an bestehenden
Modellen: OLMoE gegen dichte OLMo-Modelle, einmal bei ungefähr gleicher
aktiver Parameterzahl und einmal bei ungefähr gleicher Gesamtparameterzahl.

Die Modellqualität messe ich mit der Perplexity auf strikt getrennten
Testdaten (zurückgehaltener Teil von FineWeb-Edu sowie WikiText-103). Für den
Vergleich mit dem Teacher verwende ich Bits pro Byte, weil die Tokenizer
unterschiedlich sind.

**Stand:** Der Code läuft, der Hauptlauf steht noch aus. Unter `results/`
liegen deshalb noch keine fertigen Messwerte.

## Aufbau

```text
model.py            GPT-Modell
prepare.py          Daten vorbereiten und Tokenizer trainieren
train.py            Training, mit Fortsetzen unterbrochener Läufe
sample.py           Text mit einem trainierten Modell erzeugen
evaluate.py         Perplexity auf zurückgehaltenen Texten messen
common.py           kleine Hilfsfunktionen
configs/            Einstellungen für Demo und Haupttraining
results/            Messwerte, eine Mappe pro Versuch
reproducibility/    Umgebung, Daten und Messbedingungen
```

`data/` und `runs/` entstehen beim Ausführen. Die Trainingsdaten und die
Checkpoints sind zu gross für GitHub und bleiben deshalb ausserhalb.

## Einrichten

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Ausführen

Zuerst ein kurzer Demo-Lauf auf der CPU. Er braucht keinen Download und keine
GPU und erzeugt noch keine brauchbaren Texte:

```bash
python prepare.py demo
python train.py --config configs/demo.json --data data/demo/encoded --out runs/demo --device cpu
```

Das eigentliche Training:

```bash
python prepare.py fetch
python prepare.py tokenizer
python prepare.py encode
python train.py --config configs/pretrain.json --out runs/pretrain-seed1337 --stop-after 100
python train.py --config configs/pretrain.json --out runs/pretrain-seed1337 --resume
python evaluate.py --checkpoint runs/pretrain-seed1337/latest.pt --out results/basismodell/validation.json
```

Zuerst nur 100 Schritte laufen lassen und daraus Laufzeit und Kosten
abschätzen. Die Auswertung verwendet den Validation-Teil; der Testteil bleibt
bis zum Schluss unbenutzt und wird erst mit `--split test --final-test`
geöffnet.

## Herkunft des Modells

`model.py` stammt aus [nanoGPT](https://github.com/karpathy/nanoGPT) von
Andrej Karpathy. Die MIT-Lizenz liegt unverändert in `LICENSE`.
