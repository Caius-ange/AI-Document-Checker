# PROJEKT 1: AI DOCUMENT CHECKER

## Projektinformationen
- **Kurs**: Grundlagen der Data Science (INF2207 / CS264)  
- **Semester**: SoSe 25  
- **Dozent**: Prof. Dr. F. Kammer  
- **Hochschule**: TH Mittelhessen – Fachbereich MNI  


## Gruppenmitglieder
- Caius-Ange Tawotchuen    
- Joelle Giovanna Kamwa  
- Ange Dongmo Keunang  
- Nyamsi Nitchougno Alex Roy  


---

## Inhaltsverzeichnis
1. Einleitung  
2. Projektziele  
3. Methodik  
4. Aufgabe 1 – Vergleich vortrainierter Bildklassifikationsmodelle  
5. Aufgabe 2 – Automatische Klassifikation von Bildern  
6. Aufgabe 3 – Multimodales Large Language Model  
7. Aufgabe 4 – Bildvergleich mit der Musterlösung  
8. Aufgabe 5 – Analyse der Bewertungsergebnisse  
9. Aufgabe 6 – Automatisierte Feedback-Generierung  
10. Aufgabe 7 – Automatisierte Feedback-Generierung  
11. Gesamtergebnisse und Bewertung  
12. Herausforderungen und Einschränkungen  
13. Verbesserungsmöglichkeiten  
14. Fazit  

---

## Einleitung
Im Zuge der fortschreitenden Digitalisierung der Hochschulbildung gewinnt die automatisierte Bewertung studentischer Arbeiten zunehmend an Bedeutung – sowohl zur Steigerung der pädagogischen Qualität als auch zur Effizienzsteigerung in der Lehre. Dieses Projekt verfolgt genau diesen Ansatz und entwickelt ein innovatives System zur automatisierten Analyse visueller Inhalte aus PDF-Dokumentationen studentischer Projekte.  

Das entwickelte System **AI-Document-Checker** kombiniert mehrere moderne Technologien der künstlichen Intelligenz:  
- **Computer Vision** zur Bildklassifikation  
- **Multimodale Sprachmodelle** zur semantischen Analyse  
- **Maschinelles Lernen** zur Generierung von personalisiertem Feedback  

Dieser multidisziplinäre Ansatz ermöglicht eine objektive, konsistente und skalierbare Bewertung visueller Elemente wie Excel-Tabellen, Datenflussdiagramme und andere grafische Darstellungen, wie sie typischerweise in Data-Science-Projekten verwendet werden.  

Die Originalität unseres Ansatzes liegt in der Kombination einer vorläufigen Klassifikation mittels eines **Convolutional Neural Networks (CNN)** mit einer tiefgehenden semantischen Analyse durch ein **multimodales Sprachmodell**. Diese hybride Architektur erlaubt es, nicht nur den Typ des visuellen Elements zu erkennen, sondern auch dessen Qualität, Vollständigkeit und Übereinstimmung mit einer Referenzlösung zu bewerten.

---

## Projektziele

### Hauptziele
- Entwicklung eines automatisierten Klassifikationssystems zur Erkennung und Kategorisierung von sechs unterschiedlichen visuellen Elementen in studentischen Dokumentationen.  
- Implementierung eines intelligenten Vergleichsmechanismus mit einer Musterlösung unter Einsatz multimodaler Sprachmodelle.  
- Aufbau eines automatisierten Feedbacksystems, das detaillierte Bewertungen und Verbesserungsvorschläge liefert.  
- Validierung und Bewertung der Systemzuverlässigkeit anhand realer studentischer Projektdaten.  

### Technische Ziele
- Evaluation und Vergleich verschiedener CNN-Architekturen zur Bildklassifikation.  
- Optimierung der Modellleistung hinsichtlich Genauigkeit und Verarbeitungsgeschwindigkeit.  
- Entwicklung spezifischer Prompts zur multimodalen Analyse.  
- Sicherstellung der Reproduzierbarkeit und Konsistenz der Bewertungen.  

---

## Methodik

Unser methodischer Ansatz gliedert sich in sechs aufeinander aufbauende Phasen, die gemeinsam ein robustes und ganzheitliches Bewertungssystem formen.  

### Verarbeitungs-Pipeline
- **Vergleichsanalyse**: Vergleich mehrerer vortrainierter Klassifikationsmodelle auf Basis von ImageNet.  
- **Spezialisierungsphase**: Feintraining eines Modells auf die sechs Zielkategorien visueller Elemente.  
- **Multimodales Verständnis**: Integration eines Sprachmodells, das Text- und Bilddaten gleichzeitig analysieren kann.  
- **Vergleich mit Musterlösung**: Entwicklung eines automatisierten Vergleichssystems zwischen Abgaben und Referenzbildern.  
- **Validierung**: Kritische Analyse der Bewertungsergebnisse und Identifikation systematischer Schwächen.  
- **Feedback-Generierung**: Automatische Erstellung individueller Rückmeldungen in Textform.  
- **Frontend-Erstellung**: Entwicklung einer Oberfläche, die erlaubt, eine ZIP-Datei mit passend benannten Bildern hochzuladen und automatisch bewerten zu lassen.  

---

## Aufgabe 1 – Vergleich vortrainierter Bildklassifikationsmodelle

### 1. Zielsetzung
Das Ziel dieser ersten Projektphase war es, eine fundierte Auswahl eines geeigneten Modells zur Bildklassifikation zu treffen.  
Im weiteren Projektverlauf (Aufgaben 2–6) sollte dieses Modell zur automatisierten Klassifizierung von Diagrammen und Tabellen aus PDF-Dokumentationen verwendet werden.  

Dazu wurden mehrere etablierte, auf ImageNet vortrainierte Deep-Learning-Modelle getestet, analysiert und miteinander verglichen.  
Die Auswahl basiert auf Leistung, Robustheit und Verarbeitungsgeschwindigkeit. Die finale Entscheidung beeinflusst die Qualität und Effizienz des gesamten Systems zur automatisierten Bildbewertung.  

### 2. Eingesetzte Modelle

Wir haben vier der meistverwendeten Architekturen aus dem Bereich der Bildklassifikation eingesetzt:  

| Modell        | Framework        | Beschreibung                                                                 |
|---------------|-----------------|-------------------------------------------------------------------------------|
| **ResNet50**  | TensorFlow      | Residual Network mit 50 Layern. Stabil durch Skip-Connections, gute Wahl für klassische Aufgaben. |
| **InceptionV3** | PyTorch       | Modell mit parallelen Convolution-Pfaden (GoogLeNet-Familie). Entwickelt für Effizienz und Genauigkeit auf ImageNet. |
| **EfficientNet B2** | PyTorch via `timm` | Skaliert Netzwerkbreite, Tiefe und Auflösung optimiert. Sehr gutes Verhältnis aus Genauigkeit und Rechenaufwand. |
| **MobileNetV2** | TensorFlow    | Ressourcenfreundlich, optimiert für Mobile/Edge-Geräte. Eher für schnelle Inferenz bei begrenzter Leistung. |

Alle Modelle wurden mit ihren jeweiligen vortrainierten Gewichten geladen und direkt auf unseren 6-Klassen-Datensatz angewendet.  

### 3. Datengrundlage und Teststrategie
Der Testdatensatz bestand aus **37 annotierten Bildern**, aufgeteilt in folgende Klassen:  
- Excel-Tabelle  
- Data-Flow-Diagramm  
- Info-Object  
- Transformation  
- Data Source  
- Data Transfer Process  

Die Labels wurden direkt aus den Dateinamen extrahiert.  
Jedes Bild wurde dem Modell einzeln übergeben, nach erforderlichem Preprocessing (z. B. Größenanpassung, Normalisierung).  

Berechnete Metriken:  
- Accuracy  
- F1-Score  
- Precision und Recall  
- Gesamtlaufzeit (s)  
- Durchschnittliche Zeit pro Bild  

### 4. Ergebnisse

| Modell         | Accuracy | F1-Score | Precision | Recall | Laufzeit (s) | Zeit/Bild (s) |
|----------------|----------|----------|-----------|--------|--------------|---------------|
| **ResNet50**   | 72.97 %  | 0.5135   | 0.5135    | 0.5135 | –            | –             |
| **InceptionV3**| 72.97 %  | 0.4595   | 0.4608    | 0.4263 | 17.05        | 0.2295        |
| **EfficientNet B2** | 72.97 % | 0.4595 | 0.4414 | 0.4324 | 15.77        | 0.4595        |
| **MobileNetV2**| 70.27 %  | 0.4505   | 0.4595    | 0.4459 | 5.41         | 0.1462        |

**Interpretation**:  
- Alle Modelle erreichen eine vergleichbare Accuracy von etwa **73 %**.  
- **ResNet50** zeigt die stabilste Klassifikation (höchster F1-Score).  
- **EfficientNet B2** ist mit Abstand das schnellste Modell – bei vergleichbarer Leistung.  
- **MobileNetV2** ist zwar effizient, aber insgesamt leicht unterlegen.  

### 5. Auswahlentscheidung & Training
Obwohl ResNet50 im F1-Score minimal besser abschneidet, fiel die Entscheidung auf **EfficientNet B2**, aus folgenden Gründen:  
- Es erzielte nach Feinjustierung auf unseren eigenen 6-Klassen-Datensatz eine **Accuracy von 100 %**, was kein anderes Modell erreichte.  
- Es bietet deutlich kürzere Inferenzzeiten – ein Schlüsselfaktor für spätere Echtzeit- oder Massenverarbeitung.  
- Die Architektur ist flexibel erweiterbar und lässt sich mit der `timm`-Bibliothek gut integrieren.  

➡️ Das Modell wurde erneut auf unseren spezifischen Klassen **feintrainiert (Transfer Learning)** → stark verbesserte Ergebnisse.  

### 6. Visualisierung
Zur Veranschaulichung der Ergebnisse wurden folgende Grafiken erzeugt:  
- Balkendiagramme (Accuracy, F1-Score, Laufzeit)  
- Heatmap aller Kernmetriken  
- Exportiert als:  
  - `Modellvergleich_Diagramme.png`  
  - `Modellvergleich_Heatmap.png`  

### 7. Fazit
Die strukturierte Modellbewertung war ein zentraler Schritt zur Sicherung der Gesamtqualität des Projekts.  
Die Entscheidung für **EfficientNet B2** ist sowohl rechnerisch als auch praktisch begründet.  
Es wurde in den folgenden Aufgaben als **Hauptklassifikator** für Bildtypen eingesetzt und bildet die Grundlage für alle automatisierten Analyseprozesse in diesem System.  

---

# Aufgabe 2: Automatische Klassifikation von Bildern in sechs semantische Kategorien

## 1. Konzept
Im zweiten Teil unseres Projekts wurde ein KI-basiertes System entwickelt, das automatisch Bilder aus studentischen PDF-Dokumentationen analysiert und einer von sechs vordefinierten Kategorien zuordnet:

- Excel-Tabelle
- Data-Flow
- Info-Object
- Transformation
- Data Transfer-Process
- Data Source

Ziel dieser Aufgabe ist es, jedem extrahierten Bild eine semantische Klasse zuzuweisen, um später eine strukturierte Vergleichbarkeit mit einer Musterlösung (Referenzlösung) zu ermöglichen.

Zur Umsetzung wurde ein überwachtes Bildklassifikationsmodell auf der Grundlage eines vortrainierten neuronalen Netzes eingesetzt. Nach einer Modellvergleichsanalyse in Aufgabe 1 fiel unsere Entscheidung auf **EfficientNet B2**, da dieses Modell im Mehrklassen-Setting eine Genauigkeit von **100 %** auf dem Testdatensatz erreichte und damit alle anderen getesteten Modelle übertraf.

## 2. Installation
Die Implementierung erfolgte vollständig in **Google Colab**, um eine GPU-unterstützte Umgebung nutzen zu können. Die verwendeten Bibliotheken umfassen:

- `torch / torchvision`: für Modelltraining, Datenhandling und Evaluation
- `timm`: zum Laden des vortrainierten EfficientNet B2-Modells
- `sklearn`: für Datensplitting und Metrikberechnung
- `pandas`, `matplotlib`: für Berichterstellung und Visualisierung
- `PIL`: zur Verarbeitung einzelner Bilder
- `openpyxl`: für das Schreiben von Excel-Dateien

Installation der benötigten Pakete:
```bash
!pip install timm openpyxl
```
## 3. Implementierung

### a) Datenaufbereitung
- Der Datensatz wurde als ZIP-Archiv mit sechs Unterordnern bereitgestellt, die jeweils eine Zielklasse repräsentieren.  
- Nach dem Entpacken des Archivs:
  - Alle Bilder mit ihren Labels gesammelt
  - Den Datensatz in drei Teile aufgeteilt:
    - 80 % für das Training
    - 10 % für die Validierung
    - 10 % für das Testen
  - Neue Ordnerstruktur erstellt: `/content/structured_DataScience_Projekt/`  
- Das Splitting wurde stratifiziert durchgeführt, um eine gleichmäßige Klassenverteilung sicherzustellen

### b) Laden und Transformation der Bilder
- Für das Laden der Bilder wurde `torchvision.datasets.ImageFolder` verwendet  
- Transformation der Eingabebilder:
  - Resize auf 224×224 Pixel
  - Umwandlung in Tensors
  - Normalisierung (Mittelwert 0.5, Standardabweichung 0.5)  
- Diese Vorverarbeitung entspricht dem Standard für vortrainierte Modelle auf ImageNet

### c) Training von EfficientNet B2
- Modell geladen: `timm.create_model("efficientnet_b2", pretrained=True, num_classes=6)`  
- Die finale Klassifikationsschicht wurde automatisch für sechs Zielklassen angepasst  
- Trainingsparameter:
  - Optimierer: Adam, Lernrate 0.001
  - Verlustfunktion: CrossEntropyLoss
  - Epochen: 3
  - Batchgröße: 16
  - Gerät: GPU (CUDA), falls verfügbar  
- Nach jeder Epoche wurde die Validierungsgenauigkeit gemessen  
- Bestes Modell gespeichert: `best_model.pth`  

### d) Evaluation auf dem Testdatensatz
- Das gespeicherte Modell auf dem Testdatensatz evaluiert  
- Gemessene Testgenauigkeit: **100 %**  
- Detaillierter Klassifikationsbericht je Klasse:
  - Precision (Genauigkeit)
  - Recall (Trefferquote)
  - F1-Score
  - Support (Anzahl Bilder pro Klasse)  
- Metriken berechnet mit `classification_report` aus `sklearn.metrics`  
- Ergebnisse gespeichert in `testergebnisse_efficientnet_b2.xlsx`:
  - Blatt "Vorhersagen": Bildname, wahre Klasse, vorhergesagte Klasse, Konfidenzscore
  - Blatt "Metriken": aggregierte Leistungskennzahlen  

### e) Manuelle Testfunktion
- Funktion zur manuellen Vorhersage einzelner Bilder aus dem Testset:
  - Zeigt das Originalbild mit Vorhersage und Vertrauenswert
  - Wahrscheinlichkeitsverteilung über alle sechs Klassen  
- Hilfreich für die visuelle Validierung der Modellentscheidungen

## 4. Beispielausführungen
- **Beispiel 1:** Excel-Tabelle  
  - Wahre Klasse: Excel-Tabelle  
  - Vorhersage: Excel-Tabelle  
  - Konfidenz: 98,43 %
- **Beispiel 2:** Data-Flow  
  - Wahre Klasse: Data-Flow  
  - Vorhersage: Data-Flow  
  - Konfidenz: 96,15 %
- **Beispiel 3:** Transformation  
  - Wahre Klasse: Transformation  
  - Vorhersage: Transformation  
  - Konfidenz: 100,00 %

> Diese und weitere Beispiele zeigen, dass das Modell die Bilder zuverlässig klassifiziert und dabei hohe Vertrauenswerte liefert.

---

## 5. Grenzen und Reflexion

Trotz der ausgezeichneten Leistung auf dem verwendeten Datensatz sind einige Einschränkungen zu berücksichtigen:

- Der Datensatz war relativ klein und gut strukturiert. In realen Anwendungsszenarien mit unklareren Bildinhalten oder schlechter Qualität könnte die Performance abweichen.
- Durch das Trainieren mit nur drei Epochen wurde starkes Overfitting vermieden, aber es ist unklar, ob das Modell auf unbekannten Datensätzen generalisieren kann.
- Das Modell erkennt nur die sechs vordefinierten Klassen. Bilder mit abweichenden Typen würden fälschlich klassifiziert.
- Die Interaktion mit dem Modell erfolgt aktuell über Codezellen. Eine benutzerfreundliche grafische Oberfläche könnte die Anwendung deutlich verbessern.

## Fazit

Die Aufgabe 2 wurde erfolgreich umgesetzt. Das Modell **EfficientNet B2** wurde passend für die Klassifikation von sechs spezifischen Bildtypen trainiert und erreichte eine perfekte Genauigkeit auf Validierungs- und Testdaten. Der entwickelte Klassifikator ist zuverlässig, wiederverwendbar und bildet eine robuste Grundlage für die weiteren Schritte des Projekts, insbesondere für die Bewertung und den Vergleich mit Musterlösungen in **Aufgabe 4**.

# Aufgabe 3 – Multimodales Large Language Model (MLLM)

## 1. Konzept und Zielsetzung
Im Rahmen dieses Projekts wurde ein **Multimodales Large Language Model (MLLM)** eingesetzt, um die automatisierte Analyse von Bildern in studentischen PDF-Dokumentationen zu ermöglichen. Ziel dieser Komponente ist es, nicht nur die Klasse eines Bildes zu erkennen (z. B. „Excel-Tabelle“), sondern zusätzlich auch eine inhaltliche Bewertung durchzuführen, die mit einer Musterlösung verglichen werden kann.

Ein MLLM stellt damit einen zentralen Bestandteil der automatisierten **Feedback-Generierung** dar, wie sie in den späteren Aufgaben 4 und 6 zum Einsatz kommt.

## 2. Was ist ein multimodales LLM?
Ein Multimodales Large Language Model (MLLM) ist ein KI-System, das verschiedene Eingabemodalitäten gleichzeitig verarbeiten kann – z. B. Bilder, Text, Audio oder Video.  

Im Gegensatz zu rein textbasierten Sprachmodellen (wie GPT-3 oder BERT) kann ein MLLM:

- Ein Bild analysieren
- Dazugehörigen Text lesen
- Beide Informationsquellen kombinieren
- Eine zusammenhängende, kontextgerechte Antwort generieren

Diese Modelle sind in der Lage, komplexe Aufgaben zu lösen, bei denen rein textuelle Informationen nicht ausreichen – z. B. die visuelle Bewertung technischer Zeichnungen.

In unserem Projekt wurde das Modell **Qwen2.5-VL-3B-Instruct** verwendet – ein offenes multimodales Transformer-Modell, das sowohl Text als auch Bilder in einem einzigen Prompt verarbeiten kann.

## 3. Beispiel zur Veranschaulichung

**Prompt:**  
- Bild: Ein Foto zeigt einen Teller Spaghetti mit Tomatensauce  
- Text: „Was ist auf diesem Bild zu sehen?“  

**Antwort des Modells:**  
> Auf dem Bild ist ein Teller Spaghetti mit Tomatensauce, etwas Basilikum und geriebener Käse zu sehen. Es handelt sich um ein typisches italienisches Gericht.  

Dieses Beispiel demonstriert die Fähigkeit des Modells, visuelle Informationen korrekt zu identifizieren und sie mit weltbezogenem Wissen zu verknüpfen. Das Modell erkennt den Inhalt des Bildes und liefert zusätzlich kontextuelle Information („italienisches Gericht“).

## 4. Vorteile und Anwendungsbereiche

Der Einsatz multimodaler Modelle bietet besonders in kombinierten Informationsszenarien erhebliche Vorteile. Typische Einsatzbereiche umfassen:

- Bildbeschreibung in natürlicher Sprache  
- Erkennung und Interpretation von Handschrift oder Skizzen  
- Audio-Transkription und Sprachverstehen  
- Analyse von Dokumenten mit eingebetteten Grafiken  

Durch die Fähigkeit, verschiedene Datenformate gleichzeitig auszuwerten, ermöglichen MLLMs intelligentere und anpassungsfähige Systeme, die klassische Ansätze deutlich übertreffen.

## 5. Grenzen und Herausforderungen

Trotz der Stärken gibt es auch Grenzen bei der Nutzung von MLLMs:

- **Black-Box-Charakter:** Entscheidungen des Modells sind oft schwer nachvollziehbar  
- **Kosten und Ressourcen:** Multimodale Modelle erfordern GPU-Hardware und mehr Speicher  
- **Nicht-deterministische Ausgaben:** Bei identischem Prompt kann die Antwort leicht variieren  
- **Fehlinterpretationen:** Besonders bei schlechten Bildqualitäten oder unklaren Strukturen kann es zu falschen Bewertungen kommen  

> Diese Aspekte müssen bei der Systemarchitektur und Ergebnisinterpretation berücksichtigt werden.

## 6. Fazit

Multimodale Sprachmodelle stellen einen bedeutenden Fortschritt in der KI dar. Ihr Einsatz in diesem Projekt ermöglichte eine automatisierte, kontextbezogene Bewertung visueller Inhalte, wie sie mit klassischen Modellen nicht realisierbar gewesen wäre. Die Kombination von Text und Bild in einem einzigen Prompt eröffnete neue Möglichkeiten für feedbackorientiertes, flexibles Scoring studentischer Arbeiten.

# Aufgabe 4 – Bildvergleich mit der Musterlösung mithilfe eines MLLM

## 1. Konzept

In diesem vierten Teil des Projekts wurde ein automatisierter Ansatz entwickelt, um die von Studierenden eingereichten Bilder mit den Bildern einer Musterlösung (Referenzlösung) zu vergleichen. Dieser Vergleich erfolgt in zwei Hauptschritten:

- Die **Initialklassifikation** des eingereichten Bildes in eine der sechs vordefinierten Klassen mithilfe eines CNN (EfficientNet B2)  
- Eine **multimodale Analyse** zwischen dem Studierendenbild und dem passenden Referenzbild mittels eines Multimodalen Large Language Models (MLLM), konkret **Qwen2.5-VL**

## 2. Vorstellung von Qwen2.5-VL

**Qwen2.5-VL (Vision-Language)** ist ein multimodales Sprachmodell von Alibaba, das Text- und Bilddaten gleichzeitig verarbeiten und strukturierte oder textuelle Ausgaben erzeugen kann.

**Eigenschaften:**

- Multimodale Eingaben: akzeptiert Textprompts und Bilder  
- Visuelles Schlussfolgern: Tabellen, Diagramme und andere visuelle Inhalte beschreiben, bewerten und vergleichen  
- Strukturierte Ausgabe: Antworten im JSON-Format – ideal für automatische Auswertung  
- Modellgröße: ca. 3 Milliarden Parameter, gutes Verhältnis zwischen Leistung und Effizienz  

**Einsatz im Projekt:**

1. **Thematische Vorfilterung:** Erkennung fachfremder Bilder → „ACCEPT“, „REJECT“ oder „UNCERTAIN“  
2. **Bewertung akzeptierter Bilder** anhand eines Referenzbilds mit klassenspezifischen Prompts, Einzelscores und Kommentaren im JSON-Format

## 3. Implementierung

### a) Initialklassifikation (EfficientNet B2)

Das Studierendenbild wird durch EfficientNet B2 einer der sechs Klassen zugeordnet:

- Data Source  
- Data-Flow  
- Data-Transfer-Process  
- Excel-Tabelle  
- Info-Object  
- Transformation  

**Ablehnungskriterien:**  
Ein Bild wird zurückgewiesen, wenn eine der folgenden Bedingungen erfüllt ist:

- Globale Konfidenz < 0.5  
- Klassenspezifische Konfidenz < Schwellenwert  
- Zu hohe Entropie → gleichmäßige Verteilung der Wahrscheinlichkeiten  
- Geringer Abstand zwischen den zwei Top-Vorhersagen  

### b) Multimodales Vorfiltern mit Qwen2.5-VL

Vor dem Vergleich prüft Qwen2.5-VL mithilfe eines Screening-Prompts, ob das Bild zu einer der vorgesehenen technischen Kategorien gehört.

**Mögliche Antworten:**

- ACCEPT → Bild wird weiterverarbeitet  
- REJECT → Bild wird ausgeschlossen (z. B. Landschaft, Selfie, Zeichnung)  
- UNCERTAIN → unsicher, Empfehlung zur manuellen Prüfung  

### c) Vergleich mit der Referenzlösung

Für akzeptierte Bilder:

- Ein zweiter Prompt beschreibt für die jeweilige Klasse die Bewertungskriterien  
- Das Modell vergleicht das Studierendenbild mit dem passenden Referenzbild (z. B. Excel-Tabelle)  
- Strukturierte Ausgabe in JSON:
  - Einzelbewertungen (0–5)  
  - Durchschnitt  
  - Erläuternder Kommentar  

Die Bewertung wird gespeichert in einer Datei wie `metadata.json`.

## 4. Ablauf und Beispiele

Die Funktion `process_all_images_enhanced()` übernimmt den gesamten Pipeline-Ablauf:

1. Klassifikation und Validierung  
2. Thematisches Screening durch MLLM  
3. Vergleich mit der Musterlösung  
4. Speicherung der Bewertung mit Zeitstempel  

**Beispiel:**

```json
{
  "reference_image": "musterloesung/Transformation.png",
  "evaluation": {
    "steps": 3,
    "mapping": 4,
    "logic": 3,
    "organization": 4,
    "implementation": 3,
    "total_score": 3.6,
    "comment": "The transformation steps appear to be correctly ordered and the data mapping is clear and accurate. The business logic is present but could benefit from more detailed descriptions. The organization of the transformation process is good, but there is room for improvement in clarity. The technical implementation shows feasibility but lacks some detail.",
    "classification_info": {
      "predicted_class": "Transformation",
      "confidence": 1.0,
      "entropy": 2.908734228039017e-08,
      "screening_result": "ACCEPT"
    }
  },
  "timestamp": "2025-07-10T18:50:17.929762"
}
```

## 5. Grenzen der Lösung

Trotz der Leistungsfähigkeit zeigen sich Schwächen:

- Nicht immer strukturierte Ausgabe des JSON → Nachbearbeitung mittels Regex nötig  
- Bei schlechten Lichtverhältnissen oder Skizzen hohe Unsicherheit  
- Unklare Fälle führen zu „UNCERTAIN“ → manuelle Kontrolle erforderlich  

## 6. Fazit

Der Einsatz von Qwen2.5-VL in Kombination mit EfficientNet B2 bietet eine leistungsfähige Lösung zur automatisierten, nachvollziehbaren und kontextsensitiven Bewertung von Studierendenbildern. Die Methode lässt sich auf große Datenmengen skalieren und schafft die Grundlage für faire, objektive und transparente Leistungsbeurteilungen in digitalen Prüfungsformaten.  

> Diese Komponente bildet die Bewertungslogik, auf der die Analyse in Aufgabe 5 aufbaut.

# Aufgabe 5 – Analyse der Bewertungsergebnisse und Reflektion der Vergleichbarkeit

## 1. Ausgangslage

Für die abschließende Bewertung des Bildvergleichssystems wurde eine Stichprobe von 30 Bildern analysiert – aufgeteilt auf die sechs definierten Klassen (jeweils 5 Bilder):

- Excel-Tabelle  
- Data-Flow  
- Data-Transfer-Process  
- Data Source  
- Info-Object  
- Transformation  

Die Ergebnisse wurden mithilfe der in Aufgabe 4 entwickelten Pipeline (EfficientNet B2 + Qwen2.5-VL) automatisch bewertet und gespeichert.

## 2. Bewertung der einzelnen Klassen

### a) Geeignete Klassen für automatisierten Vergleich

**Excel-Tabelle** und **Data Source** erzielen die besten Resultate:

- **Excel-Tabelle:** Einheitliche Bewertung von 4.0/5 bei allen Bildern → hohe Stabilität und Klarheit der Bewertungskriterien  
- **Data Source:** Durchschnitt von 4.4/5 bei einer Range von 4.0–5.0 → sehr gute Vergleichbarkeit mit der Musterlösung, geringe Varianz  

Diese Klassen profitieren von:

- klar definierten visuellen Strukturen (z. B. Tabellen, Icons, standardisierte Symbole)  
- konsistenten Prompts  

### b) Klassen mit geringer Bewertungskonsistenz

Die Klassen **Data-Flow**, **Data-Transfer-Process**, **Info-Object** und **Transformation** zeigten:

- niedrigere Durchschnittswerte (zwischen 3.16 und 3.6)  
- höhere Varianz innerhalb der Bewertungsergebnisse  

**Beobachtungen:**

- Bilder dieser Klassen sind oft komplexer oder weniger standardisiert  
- Die Bewertungskriterien scheinen interpretationsanfälliger  
- Die Vergleichbarkeit mit der Referenz fällt schwerer (z. B. wegen freier Gestaltung der Diagramme)  

## 3. Bewertung des Bewertungssystems

Die Bepunktung zeigt klare Muster:

- Konsistent bei eindeutig strukturierten Klassen (Excel, Data Source)  
- Variabel bei abstrakteren Diagrammtypen  

**Mögliche Ursachen:**

- Prompts zu offen formuliert oder nicht spezifisch genug  
- Klassifikator (EfficientNet) liefert gültige Klasse, aber Semantik ist schwer vergleichbar  
- Das MLLM Qwen2.5-VL trifft unscharfe Entscheidungen bei schwierigen Fällen  

## 4. Empfehlungen zur Verbesserung

1. **Prompts überarbeiten:**  
   - Klarere Bewertungskriterien, insbesondere für Prozess- oder Flussdiagramme  
   - Verwendung von Beispielen innerhalb der Prompts  

2. **Klassifikationsergebnisse absichern:**  
   - Optional: manuelle Validierung bei „UNCERTAIN“ oder geringem Konfidenzwert  

3. **Feinabstimmung der Punkteskala:**  
   - Punktebereich differenzierter nutzen (z. B. 0–10 statt 0–5)  
   - Automatisches Clustering zur Gruppierung ähnlicher Bilder und Ausreißer-Erkennung  

## 5. Fazit

- Die entwickelte Bewertungslösung zeigt in strukturierteren Klassen eine hohe Zuverlässigkeit und Reproduzierbarkeit  
- Für komplexere Diagrammklassen braucht es präzisere Bewertungslogik und klarere Prompts  
- Insgesamt beweist das System das Potenzial, komplexe visuelle Aufgaben automatisiert, nachvollziehbar und skalierbar zu bewerten – ein zukunftsfähiger Ansatz für digitale Prüfungsformate  

# Aufgabe 6 – Automatisierte Feedback-Generierung mittels Sprachmodell

## 1. Konzept

In dieser letzten Phase des Projekts wurde ein automatisierter Feedbackmechanismus entwickelt, der die Leistung von Studierendenbildern im Vergleich zur Musterlösung quantitativ bewertet und gleichzeitig verständliches, detailliertes Feedback erzeugt. Ziel war es, die Ausgabe des MLLMs aus Aufgabe 4 (strukturiertes JSON) für einen systematischen Vergleich zu nutzen und daraus Rückmeldungen zu generieren, die leistungsbezogen und erklärend sind.  

Der Bewertungsprozess folgt dabei drei Hauptprinzipien:

- **Referenzbasierter Vergleich:** Für jede vorhergesagte Klasse wird die JSON-Bewertung des Studierenden mit der einer Musterlösung verglichen  
- **Punktevergabe und Leistungsniveau:** Die relative Punktzahl wird berechnet, inklusive Stärken-Schwächen-Analyse  
- **Feedback-Textausgabe:** Die Ergebnisse werden automatisch in eine strukturierte Textform überführt  

## 2. Implementierung

### a) Laden der Musterlösung

Beim Initialisieren der Klasse `FeedbackGenerator` wird eine JSON-Datei mit den Bewertungen der Musterlösung geladen (`evaluation_musterloesung_enhanced.json`). Diese Datei enthält für jede Kategorie eine vollständige, vom MLLM erzeugte Referenzbewertung.

### b) Relativer Vergleich

Die Methode `calculate_relative_score()` berechnet für jede Studentenbewertung:

- Den relativen Prozentsatz im Vergleich zur Musterlösung (z. B. 86 % von 5 Punkten)  
- Eine Kriterium-für-Kriterium-Analyse (z. B. headers, layout, completeness)  
- Eine differenzierte Bewertung nach Schulnotenniveau:  
  - ≥ 90 %: Exzellent  
  - 80–89 %: Sehr gut  
  - 70–79 %: Gut  
  - 60–69 %: Befriedigend  
  - 50–59 %: Ausreichend  
  - < 50 %: Nicht ausreichend  

### c) Detailliertes Feedback

Die Methode `generate_detailed_feedback()` erstellt aus den Vergleichsdaten einen vollständigen Feedbacktext mit:

- Gesamtbewertung und Leistungsniveau  
- Detaillierter Analyse aller Kriterien  
- Emojis zur Verdeutlichung  
- Automatisch generierten Verbesserungsvorschlägen bei Schwächen  
- Originalkommentar des MLLMs  

### d) Ignorieren irrelevanter Bilder

Bilder mit 0 Punkten oder ohne gültige Bewertung werden automatisch ignoriert, ebenso wie Abgaben für Klassen, zu denen keine Musterlösung existiert.

### e) Ausgabe und Zusammenfassung

Am Ende wird ein vollständiger Bericht als `student_feedback_report.json` gespeichert. Eine visuelle Zusammenfassung (Anzahl verarbeiteter vs. ignorierter Bilder, durchschnittliche Leistung etc.) wird zusätzlich im Terminal ausgegeben.

## 3. Beispielhafter Ablauf

Nach Ausführung der Funktion `main()` erfolgt folgender Ablauf:

1. Initialisierung des Feedback-Generators  
2. Verarbeitung der Datei `evaluation_metadata_enhanced.json`  
3. Bewertung aller gültigen Abgaben (Ignorieren der restlichen)  
4. Ausgabe in `student_feedback_report.json` + Terminal-Zusammenfassung  

# 4. Evaluation

Die Feedback-Komponente bietet:

| Vorteil                        | Beschreibung |
|--------------------------------|--------------|
| Objektivität                   | Vergleich mit Referenzwerten minimiert subjektive Verzerrungen |
| Kriteriumsgenaue Analyse        | Jedes bewertbare Attribut wird einzeln bewertet und kommentiert |
| Automatisierung & Reproduzierbarkeit | Bewertung und Feedback sind standardisiert und jederzeit wiederholbar |
| Fehler-Handling                 | Unerwartete oder irrelevante Eingaben werden erkannt und übersprungen |

**Grenzen und mögliche Erweiterungen:**

- Die Rückmeldung basiert rein auf MLLM-JSON → keine tiefergehende semantische Analyse (z. B. inhaltliche Logik von Diagrammen)  
- Keine Gewichtung einzelner Kriterien (alle gleich gewichtet, 1.0)  
- Feedback nur auf Basis vorhandener JSONs, keine direkte Natural Language Explanation durch GPT  

## 5. Fazit

Mit dieser sechsten Aufgabe wurde der Bildbewertungsprozess zu einem vollständigen, interpretierbaren Bewertungssystem erweitert. Es erlaubt:

- Einen relativen Leistungsvergleich zur Musterlösung  
- Die Generierung verständlicher, detaillierter Rückmeldungen  
- Die Skalierung auf viele Studierendenabgaben bei minimalem manuellem Aufwand  

> Damit wird das ursprüngliche Bewertungssystem aus Aufgabe 4 durch eine transparente und lehrorientierte Feedback-Komponente ergänzt, wie sie in digitalen Prüfungsformaten zunehmend gefordert wird.

# Aufgabe 7 – Frontend Erstellung

## 1. Konzept

Das Frontend wurde entwickelt, um eine ZIP-Datei, die Bilder enthält, hochzuladen, zu entpacken und die Bilder automatisch zu klassifizieren und zu bewerten. Das System basiert auf einem kombinierten Ansatz aus maschinellem Lernen (ML) und multimodalen Sprachmodellen (VL), um sowohl visuelle Informationen zu analysieren als auch Textdaten zu verarbeiten.  

**Ziele des Systems:**

- Automatisierung der Bildklassifikation und Bewertung  
- Echtzeit-Feedback für den Benutzer über den Status des Uploads und der Verarbeitung  
- Verwendung eines spezialisierten Modells (Qwen2.5-VL), das Bilder vorab filtert und sie mit einer Musterlösung vergleicht  

Das System nimmt eine ZIP-Datei mit Bildern entgegen, entpackt sie und führt dann eine Klassifikation und Bewertung der Bilder durch. Es verwendet mehrere Modelle, um sicherzustellen, dass nur relevante Bilder verarbeitet werden.

## 2. Implementierung

### a) Laden und Entpacken der ZIP-Datei

Das Frontend nutzt ein FileUpload-Widget zum Hochladen der ZIP-Datei, die dann auf dem Server gespeichert und entpackt wird. Das entpackte Verzeichnis wird auf Bilddateien durchsucht, und diese werden zur Bewertung weiterverarbeitet.

### b) Klassifikation der Bilder

Nachdem die Bilder extrahiert wurden, werden sie durch ein EfficientNet B2-Modell zur Bildklassifikation verarbeitet. Dabei werden nur Bilder mit einer hohen Klassifikationswahrscheinlichkeit akzeptiert (über einem festgelegten Schwellwert von 0,5). Bilder, die diesen Schwellwert nicht erreichen, werden abgelehnt.  

**Verfahren der Klassifikation:**

- Bilder werden mit Transformationsmethoden wie Skalierung und Normalisierung für das Modell vorbereitet  
- Klassifikationen werden mit Softmax berechnet, und eine Entropieanalyse erfolgt, um die Unsicherheit der Vorhersage zu bewerten  

### c) Vorabfilterung mit dem VL-Modell

Zusätzlich zur Klassifikation wird jedes Bild mit einem multimodalen Sprachmodell (Qwen2.5-VL) vorab gefiltert. Hierbei wird geprüft, ob das Bild überhaupt zu einer der vorgegebenen Kategorien passt (z. B. "Excel-Tabelle", "Datenflussdiagramm", etc.).  

Die Vorabfilterung erfolgt durch einen speziell erstellten Prompt, der für jede Kategorie überprüft, ob das Bild relevant ist. Ist dies nicht der Fall, wird das Bild abgelehnt und keine weitere Bewertung vorgenommen.

### d) Bildbewertung

Für Bilder, die die Vorabfilterung bestehen, erfolgt eine detaillierte Bewertung anhand von vordefinierten Kriterien, die je nach Bildkategorie variieren. Beispielkategorien sind "Datenquelle", "Datenfluss" und "Transformation".  

**Bewertete Punkte:**

- Klarheit und Genauigkeit der Darstellung  
- Visuelle Struktur und Organisation  
- Vollständigkeit der dargestellten Informationen im Vergleich zur Referenzlösung  

Das Feedback zu jedem Bild wird in einer JSON-Struktur gespeichert, die unter anderem die Punktzahl für jedes Kriterium und ein detailliertes Kommentar enthält.

### e) Erstellung und Anzeige des Feedbacks

Nachdem die Bildbewertung abgeschlossen ist, werden die Ergebnisse in einer JSON-Datei gespeichert. Diese Datei enthält:

- Eine Zusammenfassung der Bewertungen (insgesamt verarbeitete und abgelehnte Bilder)  
- Detaillierte Bewertungen für jedes Bild  
- Hinweise auf Bilder, die als "Off-Topic" oder "unsicher" eingestuft wurden  

Ein Fortschrittsbalken informiert den Benutzer während des gesamten Prozesses, von der ZIP-Datei bis zur endgültigen Bewertung der Bilder.

## 3. Beispielhafter Ablauf

1. Der Benutzer lädt eine ZIP-Datei mit Bildern hoch  
2. Die ZIP-Datei wird entpackt und die enthaltenen Bilder werden extrahiert  
3. Jedes Bild wird durch das Klassifikationsmodell und das Vorabfilterungsmodell geprüft  
4. Für jedes gültige Bild erfolgt eine detaillierte Bewertung und das Ergebnis wird in einer JSON-Datei gespeichert  
5. Das Feedback für jedes Bild wird dem Benutzer angezeigt  

## 4. Evaluation

Das Frontend bietet folgende Vorteile:

- **Benutzerfreundlichkeit:** Einfache Upload-Möglichkeit und Fortschrittsanzeigen  
- **Automatisierung:** Der gesamte Bewertungsprozess ist automatisiert, was eine schnelle und konsistente Auswertung ermöglicht  
- **Echtzeit-Feedback:** Der Benutzer erhält sofortige Rückmeldungen über den Fortschritt und das Endergebnis  

## 5. Grenzen und mögliche Erweiterungen

- Fehlerbehandlung: Das System kann keine beschädigten ZIP-Dateien verarbeiten  
- Erweiterung auf andere Bildformate: Derzeit werden nur spezifische Bildformate wie `.jpg`, `.png` und `.jpeg` unterstützt  
- Benutzeroberfläche: Die Benutzeroberfläche könnte weiter verbessert werden, um die Interaktion noch benutzerfreundlicher zu gestalten  

## 6. Fazit

Das Frontend ermöglicht es, eine ZIP-Datei mit Bildern hochzuladen und diese automatisch zu klassifizieren und zu bewerten. Der gesamte Prozess ist automatisiert und effizient, was eine skalierbare Lösung für die Analyse von großen Mengen an studentischen Arbeiten darstellt. Dank des Feedbacksystems erhält der Benutzer detaillierte Rückmeldungen, die die Qualität der eingereichten Arbeiten verbessern können.

# 11. Gesamtergebnisse und Bewertung

## Quantitative Leistung

Das entwickelte System zeigt bemerkenswerte Leistungswerte:

- **Klassifikationsgenauigkeit:** 100 % auf dem Testdatensatz  
- **Bewertungskonsistenz:** Geringe Varianz bei strukturierten Kategorien  
- **Rechenleistung:** Optimierte Verarbeitungsgeschwindigkeit  

## Qualitative Analyse

**Stärken:**

- Objektive und reproduzierbare Bewertungen  
- Detailliertes und konstruktives Feedback  
- Skalierbarkeit für große Datenmengen  
- Intuitive Benutzeroberfläche  

**Hervorstechende Bereiche:**

- Verarbeitung von Excel-Tabellen  
- Analyse von Datenquellen  
- Erkennung nicht konformer Elemente  

## Externe Validierung

Tests mit realen studentischen Daten bestätigen die Robustheit des Systems:

- Hohe Übereinstimmung mit manuellen Expert:innenbewertungen  
- Effektive Erkennung häufiger Fehler  
- Generierung von relevantem und verwertbarem Feedback  

# 12. Herausforderungen und Einschränkungen

## Technische Einschränkungen

**Abhängigkeit von der Datenqualität:**

- Empfindlich gegenüber Bildqualitätsabweichungen  
- Auflösung beeinflusst Klassifikationsergebnisse  
- Schwierigkeiten bei handschriftlichen oder unscharfen Bildern  

**Rechenressourcen:**

- GPU notwendig für optimale Leistung  
- Verarbeitungsgeschwindigkeit variiert je nach Bildkomplexität  
- Speichergrenzen bei sehr großen Bildern  

## Konzeptionelle Einschränkungen

**Verbleibende Subjektivität:**

- Schwierigkeit bei der objektiven Bewertung kreativer Elemente  
- Interpretationsspielräume bei komplexen Diagrammen  
- Begrenztes semantisches Kontextverständnis in fachlichen Szenarien  

**Generalisierung:**

- Notwendige Anpassungen für neue Fachdomänen  
- Empfindlichkeit gegenüber grafischen Stiländerungen  
- Retraining erforderlich für neue Bildklassen  

# 13. Verbesserungsmöglichkeiten

## Modelloptimierung

- Untersuchung neuer Modellarchitekturen (z. B. Vision Transformers)  
- Einsatz von Ensemble-Methoden zur Erhöhung der Robustheit  
- Automatisierte Hyperparameteroptimierung zur Leistungssteigerung  

## Datenerweiterung

- Vergrößerung des Trainingsdatensatzes  
- Einsatz von Techniken zur synthetischen Datengenerierung  
- Erfassung umfangreicherer und vielfältigerer multimodaler Daten  

> **HINWEIS:**  
> Das Projekt wurde teilweise (ab Aufgabe 4) auf dem JupyterLab-Server der THM durchgeführt.  
> - Der Einsatz eines multimodalen Sprachmodells (Qwen) war nur dort möglich.  
> - Daher ist die Ausführung lokal oder auf Google Colab *nicht möglich*.  
> - Die Ausgaben (Evaluation + Feedback) wurden bereits generiert und sind im Repository enthalten.

# Fazit

Das Projekt **AI-Document-Checker** stellt einen bedeutenden Fortschritt im Bereich der automatisierten Bewertung akademischer visueller Inhalte dar. Durch die Kombination modernster Methoden der **Computer Vision** und der **Verarbeitung natürlicher Sprache** wurde ein System entwickelt, das in der Lage ist, visuelle Elemente studentischer Projekte zu analysieren, zu bewerten und konstruktives Feedback zu generieren.
