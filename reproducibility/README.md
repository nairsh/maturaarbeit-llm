# Reproduzierbarkeit

Damit die Versuche nachvollziehbar bleiben, halte ich hier fest, unter welchen
Bedingungen sie gelaufen sind. Die drei Dateien fülle ich aus, bevor der
Hauptlauf startet, und ergänze sie nach jeder Messreihe.

- `umgebung.md` — Hardware, Treiber und Softwareversionen
- `daten.md` — Datensatz, Tokenizer, Aufteilung der Daten
- `messbedingungen.md` — feste Bedingungen der Inferenzmessungen

Jeder Trainingslauf schreibt zusätzlich automatisch die installierten Pakete
und Angaben zur Hardware in seine Lauf-Mappe unter `runs/`.
