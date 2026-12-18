# Daten

| Angabe | Wert |
| --- | --- |
| Datensatz | FineWeb-Edu |
| Version / Revision | `sample-10BT`, `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Sampling-Verfahren | deterministische Aufteilung nach Text-Prüfsumme |
| Tokenizer | eigener BPE-Tokenizer, Vokabular 32'000 |
| Tokens Pretraining | ungefähr 600 Millionen |
| Tokens Fine-Tuning je Zweig | ungefähr 50 Millionen |
| Externer Testkorpus | WikiText-103 |

Pretraining, Fine-Tuning, Validation und finale Evaluation verwenden strikt
getrennte Teile. Die finalen Testdaten verwende ich weder beim Pretraining
noch beim Fine-Tuning noch bei der Generierung der Teacher-Daten.

Für die Teacher-Daten halte ich zusätzlich fest: Modellversion und Präzision,
Prompt-Struktur, Temperatur, Längenbegrenzung sowie die Filterregeln für
offensichtlich schlechte Ausgaben.

Die genauen Revisionen, Aufteilung und Prüfsummen sind in den [Datenmanifesten](../results/01_basismodell/records/manifests/) festgehalten.
