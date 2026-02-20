import os
import pandas as pd
import numpy as np
import pickle
import warnings
import matplotlib.pyplot as plt
import networkx as nx

from supervised_learning import create_target_classes, apply_cyclical_time, prepare_dataset

from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')


def visualize_naive_bayes_graph(features, results_dir, target_name="Power Class"):
    print(" -> Generazione del Grafo Naive Bayes...")
    G = nx.DiGraph()

    # Aggiungiamo il nodo centrale (Target)
    G.add_node(target_name, color='#ff9999', size=4000)

    # Aggiungiamo le feature e gli archi (Dal target alle feature)
    for feature in features:
        G.add_node(feature, color='#99ccff', size=2500)
        G.add_edge(target_name, feature)

    plt.figure(figsize=(10, 8))

    # Layout a stella per evidenziare l'indipendenza condizionale
    pos = nx.spring_layout(G, k=0.8, seed=42)

    colors = [node[1]['color'] for node in G.nodes(data=True)]
    sizes = [node[1]['size'] for node in G.nodes(data=True)]

    nx.draw(G, pos, with_labels=True, node_color=colors, node_size=sizes,
            font_size=10, font_weight="bold", arrows=True, arrowsize=20, edge_color='gray')

    plt.title("Struttura Grafo: Gaussian Naive Bayes", fontsize=14)

    # SALVATAGGIO GRAFICO NELLA CARTELLA RESULTS
    filepath = os.path.join(results_dir, 'naive_bayes_graph.png')
    plt.savefig(filepath)
    plt.close()
    print(f"    [+] Grafo salvato in '{filepath}'")


def train_evaluate_and_plot(X, y, models_dir, results_dir):
    print("\n--- INIZIO ADDESTRAMENTO E VALUTAZIONE ---")

    # Suddivisione Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Bilanciamento classi con SMOTE
    print(" -> Bilanciamento classi del Training Set con SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Addestramento sui dati bilanciati
    model = GaussianNB()
    model.fit(X_train_bal, y_train_bal)

    # Previsioni e Metriche sul Test Set
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, average='weighted', zero_division=0)
    rec = recall_score(y_test, predictions, average='weighted', zero_division=0)
    f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)

    print("\n--- RISULTATI SUL TEST SET (20%) ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # Grafico a Barre delle metriche
    metrics_dict = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1_Score': f1}
    plt.figure(figsize=(8, 5))
    plt.bar(metrics_dict.keys(), metrics_dict.values(), color=['#4b0082', '#008080', '#20b2aa', '#ffa500'])
    plt.ylim(0, 1.1)
    plt.title(f"Prestazioni Gaussian Naive Bayes ({len(y.unique())} Fasce)")
    plt.ylabel("Punteggio")
    for i, v in enumerate(metrics_dict.values()):
        plt.text(i, v + 0.02, str(round(v, 4)), ha='center', fontweight='bold')
    plt.tight_layout()

    # SALVATAGGIO METRICHE NELLA CARTELLA RESULTS
    metrics_filepath = os.path.join(results_dir, 'naive_bayes_metrics.png')
    plt.savefig(metrics_filepath)
    plt.close()
    print(f"    [+] Grafico metriche salvato in '{metrics_filepath}'")

    # Learning Curve
    print("\n -> Generazione Curva di Apprendimento...")
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train_bal, y_train_bal, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5), scoring='f1_weighted'
    )

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="red", label="Training Score")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="green", label="Cross-Validation Score")
    plt.title(f"Curva di Apprendimento: Gaussian Naive Bayes ({len(y.unique())} Fasce)")
    plt.xlabel("Numero di esempi nel Training Set")
    plt.ylabel("F1-Score (Weighted)")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()

    # SALVATAGGIO LEARNING CURVE NELLA CARTELLA RESULTS
    lc_filepath = os.path.join(results_dir, 'naive_bayes_learning_curve.png')
    plt.savefig(lc_filepath)
    plt.close()
    print(f"    [+] Curva di apprendimento salvata in '{lc_filepath}'")

    # SALVATAGGIO MODELLO NELLA CARTELLA MODELS
    model_filepath = os.path.join(models_dir, 'modello_gaussian_nb.pkl')
    with open(model_filepath, 'wb') as output:
        pickle.dump(model, output)
    print(f"    [+] Modello salvato in '{model_filepath}'")

    return model


def predict_interactive(model, example_df):
    probabilities = model.predict_proba(example_df)[0]
    prediction = model.predict(example_df)[0]
    classes = model.classes_

    print("\n--- RISULTATO INFERENZA ---")
    for cls, prob in zip(classes, probabilities):
        print(f"Classe {cls}: {prob * 100:.1f}%")

    print(f" -> PREVISIONE FINALE: {prediction}")


def run_gaussian_naive_bayes(df_input, n_classes=3, models_dir="models", results_dir="results"):
    print("\n--- INIZIO ADDESTRAMENTO GAUSSIAN NAIVE BAYES ---")

    # Creazione automatica delle cartelle se non esistono
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Preparazione Dati unificata (Importata da supervised_learning)
    X, y = prepare_dataset(df_input, n_classes)

    # 2. Visualizza il Grafo di Bayes (Passando results_dir)
    visualize_naive_bayes_graph(X.columns, results_dir)

    # 3. Addestra e Valuta (Passando models_dir e results_dir)
    model = train_evaluate_and_plot(X, y, models_dir, results_dir)

    print("\n--- ADDESTRAMENTO GAUSSIAN NAIVE BAYES COMPLETATO ---")