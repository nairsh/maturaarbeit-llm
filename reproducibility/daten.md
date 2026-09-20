# Daten

| Angabe | Wert |
| --- | --- |
| Datensatz | FineWeb-Edu |
| Version / Revision | noch offen |
| Sampling-Verfahren | noch offen |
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

Zu den grossen Dateien, die nicht in Git liegen, notiere ich Speicherort und
Prüfsumme, damit klar bleibt, welcher Stand verwendet wurde.
