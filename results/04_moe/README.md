# Mixture of Experts

OLMoE und zwei dichte OLMo-2-Modelle wurden in BF16 auf einer RTX 5090 gemessen. Die Inferenzmessung verwendete Batch 1, 128 Eingabe- und 32 Ausgabetokens, zwei Aufwärmläufe und fünf Messläufe.

| Modell | Parameter gesamt | Aktiv pro Token | Peak-VRAM (GB) | Tokens/s | BPB |
|---|---:|---:|---:|---:|---:|
| OLMo-2 1B | 1,48 Mrd. | 1,48 Mrd. | 3,00 | 143,0 | 0,7269 |
| OLMoE 1B-7B | 6,92 Mrd. | ca. 1,3 Mrd. | 13,87 | 13,2 | 0,6610 |
| OLMo-2 7B | 7,30 Mrd. | 7,30 Mrd. | 14,70 | 67,1 | 0,6412 |

Am 16. Dezember 2026 wurde die Qualität aller drei Modelle auf denselben 300 FineWeb-Edu-Dokumenten (1'354'551 Bytes) gemessen. Das Kontextfenster beträgt 1024 Tokens, die Schrittweite 512 Tokens. Die BPB-Messung verwendet die Modellrevisionen der Inferenzmessung.

OLMoE erreicht bei ähnlich vielen aktiven Parametern einen um rund 9 % tieferen BPB-Wert als OLMo-2 1B. Das Modell benötigt jedoch ähnlich viel Speicher wie OLMo-2 7B.

Der OLMoE-Tokenizer hat kein Anfangstoken. Das erste Token jedes Dokuments bleibt deshalb unbewertet, während seine Bytes in die Berechnung einfliessen. Dieser kleine Unterschied begünstigt OLMoE geschätzt um etwa 0,002 BPB. Die Modelle unterscheiden sich zudem in Trainingsdaten und Trainingsdauer.

Für die Messungen werden die drei Modelle in den dokumentierten Revisionen lokal gespeichert. Beispiel für OLMoE:

```bash
hf download allenai/OLMoE-1B-7B-0924 --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 --local-dir models/olmoe
python moe_benchmark.py --model models/olmoe --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 --out runs/olmoe.json
head -n 300 data/raw/test.jsonl > data/test300.jsonl
python moe_bpb.py --model models/olmoe --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 --text data/test300.jsonl --out runs/olmoe-bpb.json
```

Für die Qualitätsmessung werden die ersten 300 Zeilen bewertet. Die archivierten Messungen enthalten die Prüfsumme der Datei mit diesen 300 Zeilen.

- `measurements/olmo*.json`: Inferenzmessungen vom September 2026
- `measurements/*-bpb-2026-12-16.json`: gültige Qualitätsmessungen vom Dezember 2026
- `moe_benchmark.py` und `moe_bpb.py` im Hauptordner: Messcode
