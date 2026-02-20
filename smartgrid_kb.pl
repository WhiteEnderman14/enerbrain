% Dichiariamo i fatti dinamici
:- dynamic previsione_ml/3.
:- dynamic vincolo_utente/2.
:- dynamic carico_utente/2.
:- dynamic max_classe/1. % NOVITÀ: Prolog saprà quante classi esistono

% --- 1. REGOLE DI SICUREZZA ---
% Un'ora è sicura se il suo livello di consumo è STRETTAMENTE MINORE del livello massimo
ora_sicura(Ora) :-
    previsione_ml(Ora, LivelloConsumo, _),
    max_classe(Max),
    LivelloConsumo < Max.

% Un'ora è sicura ANCHE se è al livello massimo di consumo, MA c'è Alta produzione solare
ora_sicura(Ora) :-
    previsione_ml(Ora, LivelloConsumo, 'Alta'),
    max_classe(Max),
    LivelloConsumo == Max.

fascia_sicura(Ora, Ora) :-
    ora_sicura(Ora).

fascia_sicura(OraInizio, OraFine) :-
    OraInizio < OraFine,
    ora_sicura(OraInizio),
    OraSuccessiva is OraInizio + 1,
    fascia_sicura(OraSuccessiva, OraFine).

% --- 2. REGOLE DI PUNTEGGIO MULTI-CRITERIO DINAMICO ---
punti_solare('Alta', 10).
punti_solare('Bassa', 5).
punti_solare('Nulla', 0).

punteggio_ora(Ora, PuntiFinali) :-
    previsione_ml(Ora, LivelloConsumo, Solare),
    max_classe(Max),
    punti_solare(Solare, PuntiSole),

    % LA MAGIA: Più la classe è lontana dal livello massimo, più punti guadagna!
    % Moltiplichiamo per 30 per assicurarci che una classe minore vinca sempre
    % su una classe maggiore, indipendentemente dal sole.
    BonusConsumo is (Max - LivelloConsumo) * 30,
    PuntiFinali is PuntiSole + BonusConsumo.

punteggio_fascia(Ora, Ora, Punti) :-
    punteggio_ora(Ora, Punti).

punteggio_fascia(OraInizio, OraFine, Totale) :-
    OraInizio < OraFine,
    punteggio_ora(OraInizio, PuntiCorrenti),
    OraSuccessiva is OraInizio + 1,
    punteggio_fascia(OraSuccessiva, OraFine, PuntiRestanti),
    Totale is PuntiCorrenti + PuntiRestanti.

% --- 3. IL PLANNER OTTIMIZZATO ---
pianifica_ottimizzato(Dispositivo, OraAttuale, Inizio, Fine, Punteggio) :-
    carico_utente(Dispositivo, Durata),
    vincolo_utente(Dispositivo, Deadline),

    MaxStart is Deadline - Durata,
    MaxStart >= OraAttuale,

    between(OraAttuale, MaxStart, Inizio),
    Fine is Inizio + Durata - 1,

    fascia_sicura(Inizio, Fine),
    punteggio_fascia(Inizio, Fine, Punteggio).