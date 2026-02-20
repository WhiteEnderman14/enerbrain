import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns
from kneed import KneeLocator


def calculate_optimal_k(dataset, results_dir, max_k=10):
    print(" -> Calcolo dell'Elbow Method automatizzato (Libreria Kneed)...")

    inertia = []

    # Inerzia per ogni k
    for i in range(1, max_k):
        kmeans = KMeans(n_clusters=i, n_init=10, random_state=42)
        kmeans.fit(dataset)
        inertia.append(kmeans.inertia_)

    # Ricerca miglior K (elbow)
    kl = KneeLocator(range(1, max_k), inertia, curve="convex", direction="decreasing")
    optimal_k = kl.elbow if kl.elbow else 3  # Fallback a 3

    # --- Grafico 1: Elbow Method ---
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k), inertia, 'bx-')
    if kl.elbow:
        plt.scatter(kl.elbow, inertia[kl.elbow - 1], c='red', s=100, label=f'Miglior K: {kl.elbow}')
    plt.xlabel('Numero di Cluster (k)')
    plt.ylabel('Distorsione (Inertia)')
    plt.title('Ricerca Matematica del K Ottimale')
    plt.legend()
    plt.tight_layout()

    # SALVATAGGIO CON PERCORSO DINAMICO
    plt.savefig(os.path.join(results_dir, 'elbow_plot_automated.png'))
    plt.close()

    print(f"    [+] Il K matematicamente ottimale trovato è: {optimal_k}")
    return optimal_k


def run_unsupervised_learning(input_file, output_file, results_dir):
    print("--- INIZIO APPRENDIMENTO NON SUPERVISIONATO ---")

    print(f" -> Caricamento dati pre-processati da {input_file}...")
    df = pd.read_csv(input_file)

    # Selezione delle feature numeriche per il calcolo delle distanze
    features = [
        'active_power', 'temp', 'humidity', 'pressure',
        'hour', 'month', 'day_of_week', 'weather_value'
    ]
    dataset_for_clustering = df[features]

    # Ricerca k ottimale (passiamo results_dir alla funzione)
    k = calculate_optimal_k(dataset_for_clustering, results_dir)

    print(f" -> Esecuzione K-Means multivariato con k={k}...")
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    df['cluster'] = km.fit_predict(dataset_for_clustering)

    print(" -> Riordinamento logico dei cluster (dal minor consumo al picco massimo)...")
    cluster_power_means = df.groupby('cluster')['active_power'].mean().sort_values()
    mapping = {old_id: new_id for new_id, old_id in enumerate(cluster_power_means.index)}
    df['cluster'] = df['cluster'].map(mapping)

    print(" -> Generazione dei grafici...")

    # --- Grafico 2: Heatmap dei Centroidi ---
    plt.figure(figsize=(14, 6))
    centroids = df.groupby('cluster')[features].mean()
    sns.heatmap(centroids, annot=True, cmap='YlGnBu', fmt='.3f')
    plt.title(f'Identikit dei {k} Contesti Socio-Ambientali (Centroidi)')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'cluster_heatmap_multivariate.png'))
    plt.close()

    # --- Grafico 3: Proiezione 2D (Ora vs Consumo) ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='hour', y='active_power', hue='cluster', palette='viridis', alpha=0.6)
    plt.title(f'Proiezione dei Profili di Consumo (k={k})')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'cluster_scatter_projection.png'))
    plt.close()

    # --- Grafico 4: Distribuzione delle Classi ---
    plt.figure(figsize=(8, 5))
    sns.countplot(x='cluster', data=df, palette='viridis')
    plt.title('Numerosità dei Dati per Ogni Cluster')
    plt.xlabel('Contesto (Cluster)')
    plt.ylabel('Frequenza (Ore)')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'cluster_distribution.png'))
    plt.close()

    print(f" -> Salvataggio dataset con etichette in: {output_file}")
    df.to_csv(output_file, index=False)

    print("\n--- IDENTIKIT SINTETICO DEI CLUSTER (Valori Medi) ---")
    print(centroids[['active_power', 'hour', 'temp', 'weather_value']])

    print("\n--- APPRENDIMENTO NON SUPERVISIONATO COMPLETATO ---")
