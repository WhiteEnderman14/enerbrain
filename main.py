import cmd
import os
import sys
import subprocess

import pandas as pd

from bayesianNetwork import run_gaussian_naive_bayes
from enerbrain_logic import seleziona_modello, genera_scenario_coerente, esegui_pipeline
from preprocessing import run_preprocessing_pipeline
from supervised_learning import run_supervised_learning
from unsupervisedLearning import run_unsupervised_learning


MODELS_DIR = 'models'
RESULTS_DIR = 'results'

N_CLASSES = 3


# Creazione automatica delle cartelle
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


class TrainingMenu(cmd.Cmd):
    intro = "\n===️ MENU TRAINING ===\nDigita 'help' o '?' per i comandi disponibili.\n"
    prompt = "(Training) > "

    raw_input_file = 'energy_weather_raw_data.csv'
    cleaned_input_file = 'energy_weather_cleaned_data.csv'
    n_classes = N_CLASSES

    def preloop(self):
        # Questo metodo viene eseguito IN AUTOMATICO appena si entra in questo sottomenu
        print("\n[!] Esecuzione del preprocessing in corso...")
        run_preprocessing_pipeline(self.raw_input_file, self.cleaned_input_file)

    def do_non_supervisionato(self, arg):
        """Esegue l'apprendimento non supervisionato (K-Means)"""
        print("\n[!] Avvio Apprendimento Non Supervisionato...")
        run_unsupervised_learning(
            input_file=self.cleaned_input_file,
            output_file='energy_weather_data_with_clusters.csv',
            results_dir=RESULTS_DIR
        )

    def do_supervisionato(self, arg):
        """Esegue l'apprendimento supervisionato (Random Forest, Decision Tree, HGB)"""
        print("\n[!] Avvio Apprendimento Supervisionato...")

        df = pd.read_csv(self.cleaned_input_file)
        run_supervised_learning(df, n_classes=self.n_classes, models_dir=MODELS_DIR, results_dir=RESULTS_DIR)

    def do_bayes(self, arg):
        """Esegue la Rete Bayesiana (Gaussian Naive Bayes)"""
        print("\n[!] Avvio Rete Bayesiana...")

        df = pd.read_csv(self.cleaned_input_file)
        run_gaussian_naive_bayes(df, n_classes=self.n_classes, models_dir=MODELS_DIR, results_dir=RESULTS_DIR)

    def do_indietro(self, arg):
        """Torna al menu principale"""
        print("\nTorno al menu principale...")
        return True  # Ritorna True per interrompere il loop di questo sottomenu

    def default(self, line):
        print(f"❌ Comando non riconosciuto: '{line}'. Digita 'help' per la lista dei comandi.")


class LogicaMenu(cmd.Cmd):
    intro = (
        "\n=== LOGICA ENERBRAIN ===\n"
        "!!! Suggerimento: Assicurati di aver addestrato i modelli (Menu Training) prima di avviare la simulazione.\n"
        "Digita 'help' o '?' per i comandi disponibili.\n"
    )
    prompt = "(Logica) > "

    n_classes = N_CLASSES

    def do_simulazione(self, arg):
        """Esegue la simulazione interattiva (Inferenza ML + Ottimizzazione Prolog)"""
        print("\n[!] Avvio App EnerBrain...")

        print("\n⚡ SISTEMA ENERBRAIN AVANZATO ⚡")
        model = seleziona_modello(models_dir=MODELS_DIR)
        if model:
            ore = int(input("\nQuante ore vuoi simulare? (es. 24, 48, 72): "))
            scenario, solare = genera_scenario_coerente(ore)
            esegui_pipeline(model, scenario, solare, ore, self.n_classes)

    def do_indietro(self, arg):
        """Torna al menu principale"""
        print("\nTorno al menu principale...")
        return True

    def default(self, line):
        print(f"❌ Comando non riconosciuto: '{line}'. Digita 'help' per la lista dei comandi.")


class MainMenu(cmd.Cmd):
    intro = (
        "\n==================================================\n"
        "⚡               SISTEMA ENERBRAIN              ⚡\n"
        "      AI Neuro-Simbolica per le Smart Grid        \n"
        "==================================================\n"
        "Digita 'help' o '?' per visualizzare i comandi.\n"
    )
    prompt = "(EnerBrain) > "

    def do_training(self, arg):
        """Entra nella sezione di training dei modelli (Esegue preprocessing in automatico)"""
        # Istanzia e avvia il loop del sottomenu
        TrainingMenu().cmdloop()

    def do_logica(self, arg):
        """Entra nella sezione di inferenza e ottimizzazione Prolog"""
        # Istanzia e avvia il loop del sottomenu
        LogicaMenu().cmdloop()

    def do_esci(self, arg):
        """Chiude il sistema EnerBrain"""
        print("\nChiusura del sistema EnerBrain. Arrivederci!\n")
        return True

    def default(self, line):
        print(f"❌ Comando non riconosciuto: '{line}'. Digita 'help' per la lista dei comandi.")


if __name__ == '__main__':
    # Assicura che la directory di lavoro sia corretta
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Avvia il REPL principale
    try:
        MainMenu().cmdloop()
    except KeyboardInterrupt:
        print("\n\nChiusura forzata del sistema. Arrivederci!")
        sys.exit(0)