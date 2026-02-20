import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def extract_time_features(df):
    # errors='coerce' assicura che date illeggibili diventino NaT (Not a Time)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['hour'] = df['date'].dt.hour
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    return df


def encode_weather_to_value(df):
    weather_mapping = {
        'clear sky': 1.0, 'few clouds': 0.8, 'scattered clouds': 0.6,
        'broken clouds': 0.6, 'overcast clouds': 0.3, 'mist': 0.3,
        'haze': 0.3, 'fog': 0.3, 'light intensity drizzle': 0.1,
        'light rain': 0.1, 'thunderstorm': 0.1, 'moderate rain': 0.1,
        'drizzle': 0.1, 'heavy intensity rain': 0.1,
        'thunderstorm with rain': 0.1, 'very heavy rain': 0.1
    }

    df['weather_value'] = df['description'].map(weather_mapping)
    df = df.rename(columns={'description': 'weather'})
    return df

def decode_weather_label(value):
    """
    Riconverte il valore numerico del meteo in un'etichetta testuale generica
    basandosi sulle soglie definite nel preprocessing.
    """
    if value >= 0.8:
        return "Sereno"                  # clear sky, few clouds
    elif value >= 0.6:
        return "Poco Nuvoloso"           # scattered/broken clouds
    elif value >= 0.3:
        return "Nuvoloso / Nebbia"       # overcast, mist, haze, fog
    else:
        return "Pioggia / Temporale"     # drizzle, rain, thunderstorm


def select_features(df):
    # Spostato PRIMA della pulizia, così valutiamo i nulli solo su queste colonne
    target_columns = [
        'active_power', 'temp', 'humidity', 'pressure',
        'hour', 'month', 'day_of_week', 'weather_value', 'weather'
    ]
    return df[target_columns].copy()


def clean_anomalies(df):
    # 1. Forzatura dei tipi: trasforma testi nascosti o spazi in veri NaN
    numeric_cols = ['active_power', 'temp', 'humidity', 'pressure', 'hour', 'month', 'day_of_week', 'weather_value']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 2. Teniamo solo i valori dove c'è effettivamente un consumo (fisicamente sensato)
    df = df[df['active_power'] > 0]

    # 3. Eliminiamo i nulli qui, come da tua direttiva! (Ora eliminerà anche la riga fantasma)
    righe_prima = len(df)
    df = df.dropna()
    righe_dopo = len(df)
    print(f" -> Righe con anomalie rimosse: {righe_prima - righe_dopo}")

    return df


def normalize_data(df):
    scaler = MinMaxScaler()
    columns_to_scale = ['active_power', 'temp', 'humidity', 'pressure', 'hour', 'month', 'day_of_week']
    df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
    return df


# --- FUNZIONE ORCHESTRATRICE (LA PIPELINE) ---
def run_preprocessing_pipeline(input_file, output_file):
    print("--- INIZIO PIPELINE DI PREPROCESSING ---")

    print(f" -> Caricamento del dataset grezzo da {input_file}...")
    df = pd.read_csv(input_file)

    print(" -> Estrazione variabili temporali (Ora, Mese, Giorno)...")
    df = extract_time_features(df)

    print(" -> Feature Engineering: Traduzione semantica del meteo...")
    df = encode_weather_to_value(df)

    print(" -> Selezione delle feature finali...")
    df = select_features(df)

    print(" -> Pulizia anomalie (Rimozione potenze <= 0 e drop dei valori nulli)...")
    df = clean_anomalies(df)

    print(" -> Normalizzazione dei dati (MinMaxScaler)...")
    df = normalize_data(df)

    print(f" -> Salvataggio dataset pulito in: {output_file}")
    df.to_csv(output_file, index=False)

    print("\n--- PREPROCESSING COMPLETATO ---")
