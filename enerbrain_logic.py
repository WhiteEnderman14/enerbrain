import os
import glob
import joblib
import random
import math
import numpy as np
import pandas as pd
from pyswip import Prolog
import warnings

from preprocessing import decode_weather_label
from supervised_learning import apply_cyclical_time, get_power_class_label

warnings.filterwarnings('ignore')


def seleziona_modello(models_dir="models"):
    print("\n=== 1. SELEZIONE MODELLO PREDITTIVO ===")

    # 1. Costruisce il percorso di ricerca: es. "models/modello_*.pkl"
    pattern = os.path.join(models_dir, "modello_*.pkl")
    modelli_disponibili = glob.glob(pattern)

    if not modelli_disponibili:
        print(f"❌ Nessun modello trovato nella cartella '{models_dir}'!")
        return None

    # 2. Mostra i modelli pulendo il percorso visivo
    for i, file_path in enumerate(modelli_disponibili):
        nome_file = os.path.basename(file_path)  # Estrae solo il nome del file
        print(f"[{i + 1}] {nome_file} (Consigliato)" if "random_forest" in nome_file else f"[{i + 1}] {nome_file}")

    # 3. Gestione della scelta dell'utente con un piccolo controllo di sicurezza
    try:
        scelta = int(input("\nScegli il modello da utilizzare (es. 1): ")) - 1

        if 0 <= scelta < len(modelli_disponibili):
            file_scelto = modelli_disponibili[scelta]
            print(f" -> Caricamento di {os.path.basename(file_scelto)} in corso...")
            return joblib.load(file_scelto)
        else:
            print("❌ Numero non valido.")
            return None

    except ValueError:
        print("❌ Inserisci un numero intero valido.")
        return None


def genera_scenario_coerente(ore_totali):
    print("\n=== 2. GENERAZIONE SCENARIO COERENTE ===")

    mese_iniziale = random.randint(1, 12)
    giorno_sett_iniziale = random.randint(0, 6)

    mesi_nomi = ["Gennaio", "Febbraio", "Marzo", "Aprile", "Maggio", "Giugno",
                 "Luglio", "Agosto", "Settembre", "Ottobre", "Novembre", "Dicembre"]
    giorni_nomi = ["Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì", "Sabato", "Domenica"]

    print(f" -> Condizioni Iniziali:")
    print(f"    📅 Inizio Simulazione: {giorni_nomi[giorno_sett_iniziale]} (Mese: {mesi_nomi[mese_iniziale - 1]})")
    print(f"    ⏳ Orizzonte temporale: {ore_totali} ore\n")

    # Parametri base per la coerenza
    temp_base = random.uniform(0.3, 0.7)
    stati_meteo = [1.0, 0.8, 0.6, 0.3, 0.1]
    meteo_idx = random.randint(0, 2)

    dati_lista = []
    produzioni_solari = []

    for ora_totale in range(ore_totali):
        ora_giorno = ora_totale % 24

        # 1. Escursione termica coerente
        temp_ora = temp_base + 0.2 * math.sin((ora_giorno - 10) * math.pi / 12)
        temp_ora = max(0.0, min(1.0, temp_ora))

        # 2. Transizione meteo fluida
        rand = random.random()
        if rand < 0.1 and meteo_idx > 0:
            meteo_idx -= 1
        elif rand > 0.9 and meteo_idx < len(stati_meteo) - 1:
            meteo_idx += 1
        meteo_val = stati_meteo[meteo_idx]

        # 3. Logica Produzione Solare
        if 6 <= ora_giorno <= 18:
            intensita_solare = math.sin((ora_giorno - 6) * math.pi / 12)
            resa = intensita_solare * meteo_val
        else:
            resa = 0.0

        prod_solare = 'Alta' if resa > 0.4 else ('Bassa' if resa > 0 else 'Nulla')
        produzioni_solari.append(prod_solare)

        # Creiamo la riga con i valori normalizzati lineari per hour e month
        riga = {
            'hour': ora_giorno / 24.0,  # Valore normalizzato richiesto da apply_cyclical_time
            'month': mese_iniziale / 12.0,  # Valore normalizzato richiesto da apply_cyclical_time
            'temp': temp_ora,
            'humidity': random.uniform(0.4, 0.6),
            'pressure': 0.5,
            'day_of_week': giorno_sett_iniziale / 6.0,
            'weather_value': meteo_val
        }
        dati_lista.append(riga)

    # Trasformiamo in DataFrame
    df_scenario = pd.DataFrame(dati_lista)

    # RIUTILIZZO DELLA TUA FUNZIONE: Trasforma hour e month in sin/cos
    df_scenario = apply_cyclical_time(df_scenario)

    return df_scenario, produzioni_solari


def report_scenario_orario(df_scenario, predizioni, produzioni_solari, n_classes):
    """
    Stampa a video il dettaglio della simulazione con icone semaforiche graduate.
    """
    print(" -> Dettaglio Orario (Meteo + ML + Solare):")

    for ora, pred in enumerate(predizioni):
        # Decodifica etichette
        classe_testo = get_power_class_label(pred, n_classes)
        desc_meteo = decode_weather_label(df_scenario.iloc[ora]['weather_value'])

        # Icone e dettagli
        prod_solare = produzioni_solari[ora]
        temp_celsius = int(df_scenario.iloc[ora]['temp'] * 35)

        icona_sole = "☀️" if prod_solare == 'Alta' else ("☁️" if prod_solare == 'Bassa' else "🌙")

        # Logica colore semaforica basata sulle n_classes
        if pred == (n_classes - 1):
            icona_alert = "🔴"  # Picco massimo
        elif pred == 0:
            icona_alert = "🟢"  # Consumo bassissimo
        else:
            icona_alert = "🟠"  # Fasce intermedie

        giorno_idx = (ora // 24) + 1

        print(f"    Giorno {giorno_idx} | {ora % 24:02d}:00 | {icona_alert} Consumo: {classe_testo:<12} | "
              f"{icona_sole} Solare: {prod_solare:<5} | 🌡️ {temp_celsius:02d}°C | 🌤️ {desc_meteo}")


def esegui_pipeline(modello, df_scenario, produzioni_solari, ore_totali, n_classes):
    print("=== 3. PREDIZIONE CONSUMI E METEO ===")

    # 1. Inferenza ML
    predizioni = modello.predict(df_scenario)

    # 3. Visualizzazione
    report_scenario_orario(df_scenario, predizioni, produzioni_solari, n_classes)

    # 4. Gestione Prolog (Iniezione)
    prolog = Prolog()
    prolog.consult("smartgrid_kb.pl")

    # Pulizia memoria
    list(prolog.query("retractall(previsione_ml(_, _, _))"))
    list(prolog.query("retractall(vincolo_utente(_, _))"))
    list(prolog.query("retractall(carico_utente(_, _))"))
    list(prolog.query("retractall(max_classe(_))"))

    # Diciamo a Prolog qual è il valore numerico della classe massima
    max_classe_val = n_classes - 1
    prolog.assertz(f"max_classe({max_classe_val})")

    # Iniezione silente dei fatti numerici
    for ora, pred in enumerate(predizioni):
        prod_solare = produzioni_solari[ora]
        prolog.assertz(f"previsione_ml({ora}, {pred}, '{prod_solare}')")

    print("\n=== 4. PIANIFICAZIONE CARICHI (PROLOG) ===")

    # Lista di dizionari con i carichi predefiniti e l'opzione custom
    carichi_disp = [
        {'nome': 'lavatrice', 'durata': 2},
        {'nome': 'lavastoviglie', 'durata': 4},
        {'nome': 'auto_elettrica', 'durata': 8},
        {'nome': 'custom', 'durata': None}
    ]

    print("Quali carichi vuoi pianificare? (es. 1,3,4)")
    for i, c in enumerate(carichi_disp):
        if c['nome'] == 'custom':
            print(f"[{i + 1}] DISPOSITIVO CUSTOM (Inserimento manuale)")
        else:
            print(f"[{i + 1}] {c['nome'].replace('_', ' ').upper()} ({c['durata']} ore)")

    scelta_carichi = input("\nScelta: ").split(',')
    ora_attuale = int(input(f"Che ore sono adesso in formato 0-{ore_totali-1}? (es. 8): "))

    for s in scelta_carichi:
        try:
            indice = int(s.strip()) - 1
            carico_scelto = carichi_disp[indice]

            # Gestione dinamica: Standard vs Custom
            if carico_scelto['nome'] == 'custom':
                print(f"\n--- Impostazioni per DISPOSITIVO CUSTOM ---")
                # Chiediamo nome e lo formattiamo per Prolog (niente spazi, tutto minuscolo)
                carico = input("Inserisci il nome del dispositivo (es. forno_elettrico): ").strip().lower().replace(" ",
                                                                                                                    "_")
                durata = int(input("Per quante ore consecutive vuoi attivarlo? (es. 1): "))
            else:
                carico = carico_scelto['nome']
                durata = carico_scelto['durata']
                print(f"\n--- Impostazioni per {carico.upper()} ({durata} ore) ---")

            # La deadline serve sempre, a prescindere dal dispositivo
            deadline = int(input(f"Entro quale ora assoluta (0-{ore_totali}) deve terminare {carico.upper()}? "))

            # Iniezione in Prolog
            prolog.assertz(f"carico_utente({carico}, {durata})")
            prolog.assertz(f"vincolo_utente({carico}, {deadline})")

            print(f"🔍 Ricerca dello slot ottimizzato per il solare...")

            query = f"pianifica_ottimizzato({carico}, {ora_attuale}, Inizio, Fine, Punteggio)"
            soluzioni = list(prolog.query(query))

            if soluzioni:
                soluzioni_ordinate = sorted(soluzioni, key=lambda x: x['Punteggio'], reverse=True)
                migliore = soluzioni_ordinate[0]
                inizio = migliore['Inizio']
                fine = migliore['Fine']
                punteggio_max = migliore['Punteggio']

                giorno_inizio = (inizio // 24) + 1
                giorno_fine = (fine // 24) + 1

                print(
                    f"    ✅ PIANIFICATO: Dalle {inizio % 24:02d}:00 (Giorno {giorno_inizio}) alle {fine % 24:02d}:59 (Giorno {giorno_fine}).")
                print(f"    ☀️  Score Solare ottenuto: {punteggio_max} punti (Ottimizzazione massimizzata!)")
            else:
                print(
                    f"    ❌ IMPOSSIBILE: Nessuna finestra sicura di {durata} ora/e trovata prima dell'ora {deadline}.")

        except (ValueError, IndexError):
            print(f"❌ Scelta non valida o input errato ignorato: '{s}'")
