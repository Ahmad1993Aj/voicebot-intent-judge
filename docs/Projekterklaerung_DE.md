# Voicebot Intent-Validierung mit LLM-Judge: Projekterklärung (Deutsch)

Diese Datei ist für dich: zum Verstehen, zum Erklären im Vorstellungsgespräch und als Grundlage für den Text auf deiner Portfolio-Seite.

## 1. Worum geht es?

Ein Voicebot am Telefon muss erkennen, **was der Anrufer will** (die „Absicht“ oder *Intent*), und ihn passend weiterleiten:
Schaden melden, Vertrag kündigen, Bankdaten ändern und so weiter. Das macht ein Sprachmodell (NLU), das mit Beispielsätzen
trainiert wurde. Solche Modelle orientieren sich stark an **Schlüsselwörtern**. Sagt jemand „kündigen“, landet er schnell bei
„Vertrag kündigen“, auch wenn er nur sagen wollte: „Ich will nicht alles kündigen, nur das Verkehrsmodul streichen.“

Niemand merkt solche Fehler, solange niemand die Gespräche liest. Tausende Gespräche von Hand zu prüfen geht nicht.

**Die Idee:** Ein zweites, unabhängiges Modell (ein *LLM als Richter*, „LLM-Judge“) liest jedes Gespräch nach **Bedeutung** und
entscheidet selbst, was der Anrufer wollte. Wo Bot und Judge sich **widersprechen**, entsteht ein Verdachtsfall (*Mismatch*).
Nur diese Fälle muss ein Mensch prüfen.

## 2. Die Pipeline in vier Schritten

1. **Extraktion** (`vbjudge/extract.py`). Bei Cognigy liegt der gesprochene Text in der Sammlung `Conversations`, das
   NLU-Ergebnis (Intent und Score) in `Analytics`. Beide werden über `sessionId` und `inputId` zusammengeführt. Ergebnis: pro
   Anruf der Text und die Entscheidung des Bots.
2. **Bereinigung** (`vbjudge/preprocess.py`). Der Text kommt aus der Spracherkennung und ist schmutzig: „äh“, „um“,
   `[inaudible]`, Wiederholungen („I I want“). Das wird entfernt. Außerdem werden **persönliche Daten maskiert**
   (Policennummer, Telefonnummer, E-Mail, IBAN), bevor irgendein Text an ein externes Modell geht. Aus „call me on 0176 555 0142“ wird
   „call me on `<PHONE>`“.
3. **LLM-Judge** (`vbjudge/judge.py`). Das Modell bekommt eine Anleitung mit allen Intents samt Beschreibung (die *Rubrik*)
   und acht Beispielen (*Few-Shot*). Es antwortet immer als JSON: Intent, Sicherheit (0 bis 1) und eine kurze Begründung.
   **Wichtig: Der Judge sieht die Entscheidung des Bots nie.** So kann er sich nicht an ihr orientieren.
4. **Bericht** (`vbjudge/report.py`). Pro Anruf wird Bot gegen Judge verglichen. Ergebnis sind eine JSON-Datei für die App,
   ein CSV und ein Markdown-Bericht mit allen Mismatches.

Danach zeigt die **Streamlit-App** alles an: Kennzahlen, eine Heatmap „Bot gegen Judge“, einen Explorer für jeden einzelnen Anruf
und einen Live-Tab, in dem Besucher einen eigenen Satz prüfen lassen können.

## 3. Die Daten (erfunden)

Die Versicherung „Acme Legal Protection“ ist erfunden. Es gibt **60 handgeschriebene Anrufe** auf Englisch:
12 Intents mal 5 Anrufe, im Stil von Spracherkennung (Füllwörter, Stottern, `[inaudible]`, zwei Anrufe mit zwei Äußerungen,
drei mit persönlichen Daten). In **5 Anrufen liegt der Bot absichtlich falsch**, weil ein Schlüsselwort in die falsche Richtung
zeigt. Die Daten haben das Format von Cognigys OData-Schnittstelle, damit der Extraktions-Code derselbe wäre wie bei echten Daten.

Es gibt keine kostenlosen öffentlichen Cognigy-Voicebot-Daten, und die Testversion von Cognigy ist nur zur Evaluierung
gedacht. Deshalb ist die Demo nicht von Cognigy abhängig.

## 4. Beispiel eines Mismatches

| | |
|---|---|
| Anrufer sagt | „I don't want to cancel everything I just want to drop the traffic module because it's too expensive.“ |
| Bot entscheidet | **Vertrag kündigen** (Score 0,81), weil „cancel“ drinsteht |
| Judge entscheidet | **Vertrag ändern** (Sicherheit 0,96) |
| Begründung des Judge | Der Anrufer will nur ein Modul streichen und den Rest behalten, das ist eine Vertragsänderung. |

## 5. Ergebnis

- 60 Anrufe, **5 Mismatches (8,3 %)**, und es sind genau die 5 absichtlich eingebauten Bot-Fehler.
- Gegen die handgeschriebenen Labels liegt der Bot in **91,7 %** richtig, der Judge in **100 %**. Es gab keine Judge-Fehler,
  die mittlere Sicherheit liegt bei 0,96.
- **Einordnung:** Das ist ein Beleg für die Methode, kein Benchmark. Die Anrufe sind kurz, klar formuliert und von einem LLM
  geschrieben. Bei echten, unordentlichen Gesprächen wären die Werte schlechter.

## 6. Wichtige Entscheidungen und warum

| Entscheidung | Grund |
|---|---|
| Judge sieht den Bot nicht | Sonst stimmt er ihm eher zu. Der Vergleich passiert erst danach. |
| Rubrik plus Beispiele statt Schlüsselwörter | Das Modell soll auf Bedeutung achten, auch bei Fallen wie „ein Modul kündigen“. |
| Beispiele sind keine Testfälle | Sonst wäre das Ergebnis geschönt. Ein Test prüft das. |
| Persönliche Daten vor dem Modellaufruf maskieren | Datenschutz, besonders bei der öffentlichen Live-Demo. |
| Ergebnisse vorberechnet, Live-Tab mit kleinem Budget | Kostenlose LLM-Kontingente sind klein. Ein Besuch kostet so nichts. |
| Key nur in `.env` und den Streamlit-Secrets | Der Key darf nie im Code oder im Browser stehen. |
| Nur Standardbibliothek für HTTP | Weniger Abhängigkeiten, läuft mit jedem OpenAI-kompatiblen Anbieter (Groq, OpenRouter, Cerebras). |
| Mock-Modus ehrlich gekennzeichnet | Zum Entwickeln ohne Key. Die App zeigt dann eine Warnung, es wird nie als LLM-Ergebnis ausgegeben. |
| `uv` mit `pyproject.toml` und `uv.lock` | Reproduzierbare Versionen, ein Befehl (`uv sync`), und Streamlit Cloud erkennt `uv.lock`. |

## 7. Technik im Überblick

Python 3.12, uv, Streamlit, pandas, Altair, pytest, GitHub Actions, Groq (`openai/gpt-oss-120b`). 35 automatische Tests,
die ohne Internet und ohne Key laufen. Ein Test startet sogar einen kleinen lokalen Server, um das Verhalten bei
Rate-Limits (Wiederholung nach Fehler 429) und bei falschem Key (kein Wiederholen bei 401) zu prüfen.

## 8. Grenzen (ehrlich benennen)

- 60 erfundene Anrufe sind ein Beispiel, kein Nachweis für die Praxis.
- Auch ein LLM kann sich irren. Ein Mismatch ist ein **Prüfkandidat**, kein Urteil.
- Das kostenlose Modell kann sich ändern oder wegfallen. Darum sind die Ergebnisse vorberechnet.
- Der Weg zu einem echten Cognigy-System ist nur mit einem Fake-Server getestet, nicht gegen ein echtes System.

## 9. Kurzfassung für das Gespräch (30 Sekunden)

> „Ein Voicebot ordnet Anrufer nach Schlüsselwörtern ein und liegt bei ähnlich klingenden Anliegen oft falsch. Ich habe eine
> Pipeline gebaut, in der ein LLM jedes Gespräch unabhängig vom Bot neu beurteilt, mit Rubrik und Few-Shot-Beispielen. Wo Bot und
> LLM sich widersprechen, entsteht automatisch ein Bericht, und nur diese Fälle prüft ein Mensch. Die Demo läuft auf erfundenen
> Daten, persönliche Daten werden vor dem Modellaufruf maskiert, und die Ergebnisse sind in einem Streamlit-Dashboard
> klickbar. Auf meinen 60 Testanrufen hat der Judge genau die 5 eingebauten Bot-Fehler gefunden. Das ist ein Beleg für die
> Methode, kein Benchmark.“

## 10. Text für die Portfolio-Seite (Vorschlag)

**Voicebot Intent-Validierung mit LLM-Judge.** Ein Voicebot leitet Anrufer anhand ihrer Absicht weiter und verwechselt
ähnlich klingende Anliegen. Diese Pipeline extrahiert Gespräche aus einer Cognigy-OData-Struktur, bereinigt die
Spracherkennungstexte, maskiert persönliche Daten und lässt ein LLM mit Few-Shot-Prompting unabhängig vom Bot urteilen.
Abweichungen zwischen Bot und Judge werden automatisch als Mismatch-Bericht ausgegeben und in einem Streamlit-Dashboard
dargestellt, inklusive Live-Test mit Tagesbudget. Umgesetzt auf erfundenen Daten einer fiktiven Versicherung.
*Python, uv, Streamlit, LLM (Groq), pytest, GitHub Actions.*

**Hinweis:** Die Idee stammt aus deiner Arbeit. Das Repo nutzt keine Firmendaten, Prompts oder echten Intent-Namen. Kläre trotzdem
kurz mit deinem Arbeitgeber ab, ob du das Konzept öffentlich zeigen darfst.
