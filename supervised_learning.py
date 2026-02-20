import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib  # <-- Aggiunto per il salvataggio dei modelli

# Disabilitiamo i warning per avere un terminale pulito per la tesi
import warnings

warnings.filterwarnings('ignore')
import os

os.environ["LOKY_MAX_CPU_COUNT"] = "1"  # Previene warning residui di joblib

from sklearn.cluster import KMeans


def create_target_classes(df, n_classes):
    print(f" -> Discretizzazione del target in {n_classes} fasce di consumo (Numeriche)...")

    # 1. Clustering grezzo iniziale
    km = KMeans(n_clusters=n_classes, n_init=10, random_state=42)
    df['raw_cluster'] = km.fit_predict(df[['active_power']])

    # 2. Calcoliamo le medie per ordinare i cluster dal minore al maggiore
    means = df.groupby('raw_cluster')['active_power'].mean().sort_values()

    # 3. Mappatura NUMERICA (power_class: 0, 1, 2...)
    num_mapping = {old_id: new_id for new_id, old_id in enumerate(means.index)}
    df['power_class'] = df['raw_cluster'].map(num_mapping)

    # 4. Pulizia: rimuoviamo la colonna grezza
    df = df.drop(columns=['raw_cluster'])

    return df


def get_power_class_label(class_value, n_classes):
    """
    Traduce il valore numerico del cluster (0, 1, 2...) nell'etichetta testuale
    corrispondente, basandosi sul numero totale di classi.
    """
    if n_classes == 2:
        labels = ['Low', 'High']
    elif n_classes == 3:
        labels = ['Low', 'Medium', 'High']
    elif n_classes == 4:
        labels = ['Low', 'Medium-Low', 'Medium-High', 'High']
    elif n_classes == 5:
        labels = ['Low', 'Medium-Low', 'Medium', 'Medium-High', 'High']
    else:
        labels = [f"Level_{i + 1}" for i in range(n_classes)]

    # Cast a intero per sicurezza e recupero dell'etichetta
    try:
        return labels[int(class_value)]
    except (IndexError, ValueError):
        return "Sconosciuto"


def apply_cyclical_time(df):
    print(" -> Feature Engineering: Trasformazione del tempo in coordinate cicliche (Seno/Coseno)...")
    # Siccome i dati sono già stati normalizzati tra 0 e 1, possiamo applicare direttamente il Pi Greco
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'])
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'])
    df['month_sin'] = np.sin(2 * np.pi * df['month'])
    df['month_cos'] = np.cos(2 * np.pi * df['month'])

    # Rimuoviamo le vecchie variabili temporali lineari
    return df.drop(columns=['hour', 'month'])


def prepare_dataset(df_raw, n_classes):
    """
    Funzione unificata per preparare il dataset per tutti i modelli (Supervisionati e Bayes).
    """
    df = df_raw.copy()

    # 1. Creazione target numerico ordinato (power_class)
    df = create_target_classes(df, n_classes)

    # 2. Feature Engineering: Tempo Ciclico (Seno/Coseno)
    df = apply_cyclical_time(df)

    # 3. Definizione Target e Feature
    y = df['power_class']

    # Rimuoviamo colonne non predittive o ridondanti
    cols_to_drop = ['active_power', 'power_class']
    if 'weather' in df.columns: cols_to_drop.append('weather')
    if 'date' in df.columns: cols_to_drop.append('date')
    if 'description' in df.columns: cols_to_drop.append('description')

    X = df.drop(columns=cols_to_drop)

    return X, y


def run_supervised_learning(df_input, n_classes=3, models_dir="models", results_dir="results"):
    print("--- INIZIO APPRENDIMENTO SUPERVISIONATO ---")

    # Assicuriamoci che le cartelle di destinazione esistano
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Preparazione unificata
    X, y = prepare_dataset(df_input, n_classes)

    # Suddivisione training/test set
    print("\n -> Suddivisione in Training (80%) e Test (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Bilanciamento SMOTE
    print(" -> Bilanciamento classi con SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Modelli
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=12),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, random_state=42, max_depth=6)
    }

    results = []
    fig, axes = plt.subplots(3, 1, figsize=(10, 15))
    fig.tight_layout(pad=6.0)

    print("\n -> Addestramento modelli in corso (Attendere prego, nessuna parallelizzazione per evitare warning)...")
    for i, (name, model) in enumerate(models.items()):
        # Addestramento
        print(f"    [ ] {name} in corso...")
        model.fit(X_train_bal, y_train_bal)

        # ---> SALVATAGGIO DEL MODELLO NELLA CARTELLA 'MODELS' <---
        filename = f"modello_{name.replace(' ', '_').lower()}.pkl"
        filepath = os.path.join(models_dir, filename)
        joblib.dump(model, filepath)

        # Previsioni e Metriche
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        prec = precision_score(y_test, predictions, average='weighted', zero_division=0)
        rec = recall_score(y_test, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)

        results.append({
            "Modello": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4)
        })
        print(f"    [+] {name} completato e salvato in '{filepath}'.")

        print(f"    [ ] Valutazione {name} in corso...")

        # Curva di Apprendimento
        train_sizes, train_scores, test_scores = learning_curve(
            model, X_train_bal, y_train_bal, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 5), scoring='f1_weighted'
        )

        axes[i].plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="red", label="Training Score")
        axes[i].plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="green", label="Cross-Validation Score")
        axes[i].set_title(f"Curva di Apprendimento: {name}")
        axes[i].set_xlabel("Esempi nel Training Set")
        axes[i].set_ylabel("F1-Score")
        axes[i].legend(loc="best")
        axes[i].grid(True)

        print(f"    [+] Valutazione {name} completata")


    print("\n -> Generazione dei grafici...")

    # --- SALVATAGGIO GRAFICI NELLA CARTELLA 'RESULTS' ---
    plt.savefig(os.path.join(results_dir, 'learning_curves.png'))
    plt.close(fig)

    res_df = pd.DataFrame(results)
    res_df.set_index('Modello').plot(kind='bar', figsize=(10, 6), colormap='viridis')
    plt.title(f"Confronto Metriche ({n_classes} Fasce)")
    plt.ylabel("Punteggio")
    plt.xticks(rotation=0)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'metrics_comparison.png'))
    plt.close()

    best_model_name = res_df.loc[res_df['F1_Score'].idxmax()]['Modello']
    best_model = models[best_model_name]

    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)
        plt.figure(figsize=(10, 6))
        plt.title(f'Cosa causa il consumo? ({best_model_name})')
        plt.barh(range(len(indices)), importances[indices], align='center', color='teal')
        plt.yticks(range(len(indices)), [X.columns[j] for j in indices])
        plt.xlabel('Importanza Relativa')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'feature_importance.png'))
        plt.close()

    print("\n--- TABELLA DELLE PRESTAZIONI FINALI ---")
    print(res_df.to_string(index=False))
    print(f"\nIL MODELLO VINCITORE È: {best_model_name}!")
    print("\n--- APPRENDIMENTO SUPERVISIONATO COMPLETATO ---")
