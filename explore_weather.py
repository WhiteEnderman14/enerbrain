import pandas as pd


def explore_weather_descriptions(input_file):
    # Caricamento dataset originale (raw)
    df = pd.read_csv(input_file)

    # Estrazione valori unici della colonna 'description' con frequenza
    weather_counts = df['description'].value_counts()

    print("--- ELENCO DESCRIZIONI METEO DISPONIBILI ---")
    print(weather_counts)
    print("\n-------------------------------------------")
    print(f"Totale descrizioni uniche trovate: {len(weather_counts)}")


if __name__ == "__main__":
    explore_weather_descriptions('energy_weather_raw_data.csv')