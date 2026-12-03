# Traccia ML-3 - Riconoscimento dell'attività fisica da smartwatch

Scrivere un programma Python che addestri e valuti classificatori bayesiani e gaussiani per riconoscere l'attività fisica svolta (camminata, corsa, bicicletta) a partire dai segnali di uno smartwatch. Il file `data/attivita_smartwatch.csv` contiene finestre di un minuto registrate durante sessioni di attività. I dati sono sintetici.

## Dataset

Il file contiene 1800 righe; ciascuna riga è una finestra di un minuto.

| Campo | Descrizione |
|---|---|
| `session_id` | Identificativo della sessione (da escludere dalle feature) |
| `acc_mean` | Media del modulo dell'accelerazione (m/s²) |
| `acc_std` | Deviazione standard dell'accelerazione nella finestra (m/s²) |
| `cadence_spm` | Cadenza (passi al minuto); bassa e molto variabile in bicicletta |
| `speed_kmh` | Velocità da GPS (km/h); circa 3% di valori mancanti |
| `heart_rate_bpm` | Frequenza cardiaca (battiti al minuto); circa 5% di valori mancanti (perdita di contatto del sensore) |
| `altitude_change_m` | Variazione di altitudine nel minuto (m) |
| `wrist` | Polso su cui è indossato lo smartwatch (`sinistro`, `destro`) |
| `attivita` | Variabile target: `camminata`, `corsa`, `bicicletta` |

Distribuzione delle classi: `camminata` 40%, `corsa` 35%, `bicicletta` 25%. Le classi si sovrappongono in parte (ad esempio camminata veloce e corsa lenta).

## Elaborazioni richieste

1. Caricare il file e separare le feature dal target `attivita`, escludendo `session_id`.
2. Suddividere i dati con `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`.
3. Costruire il preprocessing con un `ColumnTransformer`, indicando prima le colonne numeriche e poi quella categorica, nell'ordine del dataset:
   - colonne numeriche (`acc_mean`, `acc_std`, `cadence_spm`, `speed_kmh`, `heart_rate_bpm`, `altitude_change_m`): `SimpleImputer(strategy="median")` seguito da `StandardScaler()`;
   - colonna `wrist`: `SimpleImputer(strategy="most_frequent")` seguito da `OneHotEncoder(handle_unknown="ignore", drop="if_binary")`. L'opzione `drop="if_binary"` evita due colonne collineari per una variabile a due valori.
4. Valutare sul test set una baseline `DummyClassifier(strategy="most_frequent")`. Per le metriche del Dummy utilizzare `zero_division=0` in `f1_score` e `classification_report`, perché alcune classi non vengono mai predette.
5. Costruire tre `Pipeline` (preprocessing + modello), ciascuna con un proprio `GridSearchCV` (`scoring="f1_macro"`, `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `refit=True`), addestrato solo sul training set:
   - `GaussianNB`, con `var_smoothing` in `[1e-9, 1e-6, 1e-3]`;
   - `LinearDiscriminantAnalysis(solver="lsqr")`, con `shrinkage` in `[None, "auto", 0.1, 0.5]`;
   - `QuadraticDiscriminantAnalysis`, con `reg_param` in `[0.0, 0.01, 0.1, 0.5]`.
6. Stampare, per ciascuno dei tre modelli, gli iperparametri migliori e il valore medio di F1 macro in cross-validation (tabella di confronto).
7. Calcolare e stampare la correlazione di Pearson tra `speed_kmh` e `cadence_spm` separatamente per ciascuna classe, sul solo training set (i valori mancanti vengono ignorati). Il risultato serve a discutere l'ipotesi di indipendenza di Naive Bayes.
8. Scegliere il modello con il miglior punteggio di cross-validation e valutare **solo quello** sul test set: accuracy, F1 macro, matrice di confusione (ordine delle etichette: `bicicletta`, `camminata`, `corsa`) e `classification_report`.
9. Salvare `results.csv` con le colonne `model,best_params,cv_f1_macro,test_accuracy,test_f1_macro` e le righe `dummy`, `gaussian_nb`, `lda`, `qda`. Le metriche sul test set vanno compilate solo per `dummy` e per il modello scelto; per gli altri scrivere `-`. Scrivere `best_params` nella forma `nome=valore`, separando più iperparametri con `; ` (per il Dummy `-`) e i numeri con 3 decimali.

## Organizzazione del codice

Il codice è suddiviso in quattro file. Nomi e firme delle funzioni sono suggeriti e devono essere concordati dalla coppia.

- `config.py` (in comune): costanti condivise, ad esempio `DATA_PATH`, `RANDOM_STATE`, elenchi delle colonne, ordine delle classi, griglie degli iperparametri.
- `preprocessing.py` (studente A): funzioni suggerite `load_data`, `split_data`, `build_preprocessor`, `correlation_by_class`. Non addestra modelli.
- `models.py` (studente B): funzioni suggerite `build_pipeline`, `tune_model`, `evaluate_model`. Non legge né scrive file e non interagisce con l'utente.
- `main.py` (in comune): integra i moduli, stampa i risultati nel terminale e scrive `results.csv`.

Output: terminale e file `results.csv` con le colonne indicate.

## Relazione

Compilare `REPORT.md` (già presente nel repository come modello), in al massimo una pagina circa: tabella dei risultati, risposte brevi alle tre domande, breve descrizione del conflitto risolto durante l'integrazione (quale file, come è stato risolto).

## Linee guida per lo svolgimento

- Svolgere l'esercitazione in coppia. Lo studente A sviluppa `preprocessing.py`, lo studente B sviluppa `models.py`; `config.py` e `main.py` sono in comune.
- Utilizzare Python con `pandas`, `scikit-learn` e, se utile, `matplotlib` (vedere `requirements.txt`). Il codice consegnato deve essere in file `.py`, non in notebook.
- È preferibile un programma eseguibile che svolga solo parte delle elaborazioni piuttosto che un programma completo ma non funzionante.

### Preparazione del repository

- Effettuare un fork del repository (un fork per coppia) e aggiungere il secondo studente come collaboratore. Clonare il fork su entrambi i computer.
- Prima di iniziare, concordare l'interfaccia dei due moduli: nomi delle funzioni, parametri, strutture dati e valori restituiti.
- Uno solo dei due studenti riporta l'interfaccia concordata nella sezione "Interfaccia concordata" di questo file, crea `config.py` con le costanti comuni (ad esempio `DATA_PATH` e `RANDOM_STATE = 42`), quindi effettua commit e push su `main`. L'altro studente esegue `git pull` prima di iniziare.

### Sviluppo

- Ciascuno studente crea il proprio branch a partire da `main` aggiornato: `preprocessing` per lo studente A, `modelling` per lo studente B.
- Lavorare per piccoli passi, con commit frequenti e messaggi descrittivi (ad esempio "Aggiunge standardizzazione delle feature numeriche", non "modifiche"). Effettuare push regolarmente.
- Ciascuno studente aggiunge in fondo a `config.py`, nel proprio branch, le costanti di cui ha bisogno (ad esempio `TEST_SIZE = 0.2` per A, `QDA_REG_PARAMS = [0.0, 0.01, 0.1, 0.5]` per B).
- Verificare il proprio modulo anche in modo indipendente, con dati di prova semplici, prima dell'integrazione.

### Integrazione

- Ciascuno studente apre sul fork una pull request dal proprio branch verso `main`. L'altro studente la rivede, lascia almeno un commento e, se è tutto corretto, effettua il merge.
- Dopo il primo merge, la seconda pull request presenterà con ogni probabilità un conflitto in `config.py`. Risolverlo mantenendo le costanti di entrambi (ad esempio aggiornando il branch con `git merge main`, correggendo il file e completando il merge con un commit), quindi effettuare push e completare la pull request.
- Sviluppare `main.py` in un branch `integration`, verificare il programma completo sui dati forniti e integrarlo in `main` con una pull request rivista dall'altro studente.
- Completare `REPORT.md` e marcare la versione finale con il tag `v1.0` (`git tag v1.0`, poi `git push origin v1.0`).

### Consegna

- Entro la scadenza indicata dal docente, aprire una pull request dal `main` del fork verso il `main` di questo repository, indicando nel titolo i cognomi dei due studenti.
- Non effettuare il merge della pull request e non modificare il branch consegnato dopo la scadenza.
- La valutazione considera il codice, la relazione e la storia del repository: entrambi gli studenti devono comparire con commit significativi e le pull request interne devono essere visibili nel fork.

## Esempio di risultato

```text
=== Baseline Dummy (most_frequent), test ===
accuracy = 0.400, macro-F1 = 0.190

=== Correlazione speed_kmh / cadence_spm per classe (train) ===
bicicletta    0.403
camminata     0.227
corsa         0.744

=== Confronto modelli (CV, scoring f1_macro) ===
gaussian_nb  var_smoothing=1e-09    cv_f1_macro = 0.789
lda          shrinkage=auto         cv_f1_macro = 0.826
qda          reg_param=0.0          cv_f1_macro = 0.864

Modello scelto (miglior CV): qda

=== Valutazione sul test set ===
accuracy = 0.853, macro-F1 = 0.865

Matrice di confusione (righe = classe vera):
                 pred bicicletta  pred camminata  pred corsa
vero bicicletta               84               6           0
vero camminata                 2             113          29
vero corsa                     0              16         110

Classification report:
              precision    recall  f1-score   support

  bicicletta       0.98      0.93      0.95        90
   camminata       0.84      0.78      0.81       144
       corsa       0.79      0.87      0.83       126

    accuracy                           0.85       360
   macro avg       0.87      0.86      0.86       360
weighted avg       0.86      0.85      0.85       360
```

```csv
model,best_params,cv_f1_macro,test_accuracy,test_f1_macro
dummy,-,-,0.400,0.190
gaussian_nb,var_smoothing=1e-09,0.789,-,-
lda,shrinkage=auto,0.826,-,-
qda,reg_param=0.0,0.864,0.853,0.865
```

Differenze minime (alla terza cifra decimale) possono dipendere dalla versione delle librerie.

## Estensioni facoltative

- Tracciare la curva ROC e calcolare l'AUC one-vs-rest per la classe `corsa`, utilizzando `predict_proba`.
- Mostrare gli esempi del test set con la probabilità a posteriori più incerta (massimo delle probabilità inferiore a 0.6) e commentarne le caratteristiche.
- Modificare le probabilità a priori (parametro `priors`) e osservare l'effetto sulla matrice di confusione.

## Interfaccia concordata

Da completare a cura della coppia (vedere "Linee guida per lo svolgimento").
