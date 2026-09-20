# Umgebung

| Angabe | Wert |
| --- | --- |
| GPU-Instanz (AWS) | noch offen |
| GPU und VRAM | noch offen |
| Maschinenimage | noch offen |
| NVIDIA-Treiber | noch offen |
| CUDA | noch offen |
| Python | 3.12 |
| PyTorch | 2.10.0 |
| numpy | 2.2.6 |
| tokenizers | 0.22.2 |
| datasets | 4.5.0 |

Für alle Präzisionsstufen und alle Geschwindigkeitsmessungen verwende ich
dieselbe GPU, dieselben Treiber- und Bibliotheksversionen und dieselbe
Inferenz-Implementierung. Während einer Messung laufen keine weiteren Prozesse
auf der GPU.

Den Commit, mit dem ein Lauf gestartet wurde, notiere ich bei den Messwerten.
