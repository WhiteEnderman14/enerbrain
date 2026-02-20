# ⚡ EnerBrain

## Sistema Esperto Neuro-Simbolico per Smart Grid & Smart Home Optimization

**EnerBrain** è un Decision Support System progettato per l'ottimizzazione intelligente dei carichi energetici in ambienti **Smart Home** e **Smart Grid**.

Il progetto implementa un'architettura **Neuro-Simbolica ibrida**, combinando:

- 🧠 Machine Learning (approccio Data-Driven)
- 📐 Ragionamento Logico Simbolico

Obiettivo: massimizzare l'autoconsumo fotovoltaico, ridurre i picchi di carico (*Peak Shaving*) e rispettare i vincoli energetici.

---

## 📋 Indice

1. [Prerequisiti](#-prerequisiti)
2. [Documentazione](#-documentazione)
2. [Installazione Python](#-installazione-python)
3. [Installazione SWI-Prolog](#-installazione-swi-prolog-obbligatorio)
4. [Installazione uv](#-installazione-uv-package-manager)
5. [Installazione Progetto](#-installazione-progetto)
6. [Esecuzione](#-esecuzione)

---

## 🛠️ Prerequisiti

| Strumento | Versione minima | Obbligatorio |
|-----------|----------------|--------------|
| Python | 3.11+ | ✅ |
| SWI-Prolog | qualsiasi | ✅ |
| uv | qualsiasi | ✅ |

---

## 📄 Documentazione

La documentazione completa del progetto è disponibile nel file PDF incluso nella repository:

📎 [EnerBrain - Documentazione del Progetto](./docs/enerbrain_documentation.pdf)

Il dataset è reperibile al seguente link:

📎 [Household energy consumption enriched with weather data in northeast of Mexico](https://data.mendeley.com/datasets/tvhygj8rgg/1)

---

## 🐍 Installazione Python

### 🪟 Windows

1. Vai su [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Scarica l'installer per **Python 3.11** o superiore
3. Avvia l'installer e spunta obbligatoriamente:
   - ✅ *Add Python to PATH*
4. Clicca su **Install Now**

Verifica l'installazione aprendo il Prompt dei comandi:

```powershell
python --version
```

> ⚠️ Se il comando non viene riconosciuto, riavvia il terminale o il PC per aggiornare le variabili d'ambiente.

### 🍎 macOS

#### Metodo consigliato (Homebrew)

Se non hai Homebrew installato:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Poi installa Python:

```bash
brew install python@3.11
```

#### Metodo alternativo (installer ufficiale)

1. Vai su [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Scarica il pacchetto `.pkg` per macOS
3. Segui la procedura guidata di installazione

Verifica:

```bash
python3 --version
```

### 🐧 Linux (Debian / Ubuntu)

Python 3 è solitamente preinstallato. Per installare o aggiornare:

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip
```

Verifica:

```bash
python3 --version
```

### 🐧 Linux (Fedora)

```bash
sudo dnf install python3.11
```

### 🐧 Linux (Arch)

```bash
sudo pacman -S python
```

---

## 🧩 Installazione SWI-Prolog (OBBLIGATORIO)

Il modulo logico utilizza `pyswip`, che richiede **SWI-Prolog installato a livello di sistema operativo**.

Sito ufficiale: [https://www.swi-prolog.org/download](https://www.swi-prolog.org/download)

### 🪟 Windows

1. Scarica l'installer dal sito ufficiale
2. Durante l'installazione seleziona:
   - ✅ *Add swipl to the system PATH*
3. Completa l'installazione

Verifica:

```powershell
swipl --version
```

### 🍎 macOS

#### Metodo consigliato (Homebrew)

```bash
brew install swi-prolog
```

Verifica:

```bash
swipl --version
```

### 🐧 Linux (Debian / Ubuntu)

```bash
sudo apt update
sudo apt install swi-prolog
```

Verifica:

```bash
swipl --version
```

### 🐧 Linux (Fedora)

```bash
sudo dnf install pl
```

### 🐧 Linux (Arch)

```bash
sudo pacman -S swi-prolog
```

---

## ⚡ Installazione uv (Package Manager)

**uv** è un package manager Python ultra-veloce che sostituisce pip e venv.

### 🪟 Windows

Apri PowerShell ed esegui:

```powershell
pip install uv
```

Oppure tramite lo script di installazione ufficiale:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 🍎 macOS / 🐧 Linux

```bash
pip install uv
```

Oppure tramite lo script di installazione ufficiale (raccomandato):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

> 💡 Dopo l'installazione tramite script, riavvia il terminale oppure esegui `source ~/.bashrc` (o `~/.zshrc` su macOS) per aggiornare il PATH.

Verifica:

```bash
uv --version
```

---

## 🚀 Download Progetto

### 1️⃣ Clona il repository

```bash
git clone https://github.com/tuo-username/enerbrain.git
cd enerbrain
```

### 2️⃣ Sincronizza le dipendenze

```bash
uv sync
```

### 3️⃣ Inserisci il Dataset

Inserire il file nella root del progetto:

```
energy_weather_raw_data.csv
```

---

## 🎮 Esecuzione

```bash
uv run main.py
```

