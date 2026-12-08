import json
import os
import time

# MODIFICA AICI DATELE MASINII PE CARE VREI SA O TESTEZI IN TIMP REAL:

NUME_MASINA        = "MASINA_DEMO_01"
TENSIUNE_START_V   = 3.75    # tensiunea celulei la inceputul incarcarii (ex. 3.70 - 3.95 V)
TENSIUNE_FINAL_V   = 3.99    # tensiunea celulei la finalul incarcarii (ex. 3.95 - 4.20 V)
CURENT_INCARCARE_A = 55.0    # curentul de incarcare in Amperi (ex. 25 - 60 A)
SOC_START_PCT      = 42.0    # procentul bateriei la inceput (ex. 20 - 60 %)
SOC_FINAL_PCT      = 88.0    # procentul bateriei dupa ~21 minute (ex. 60 - 95 %)
TEMPERATURA_MAX_C  = 31.0    # temperatura maxima a bateriei in grade Celsius (ex. 22 - 42 C)



def genereaza_si_trimite():
    os.makedirs("data/live_test_inbox", exist_ok=True)
    n = 128
    ts = [i * 10.0 for i in range(n)]
    volt = [TENSIUNE_START_V + (TENSIUNE_FINAL_V - TENSIUNE_START_V) * (i / (n - 1)) for i in range(n)]
    soc = [SOC_START_PCT + (SOC_FINAL_PCT - SOC_START_PCT) * (i / (n - 1)) for i in range(n)]

    sesiune = {
        "car": NUME_MASINA,
        "timestamp": ts,
        "volt_avg": volt,
        "volt_max": [v + 0.015 for v in volt],
        "volt_min": [v - 0.015 for v in volt],
        "current": [-abs(CURENT_INCARCARE_A)] * n,
        "soc": soc,
        "temp_max": [float(TEMPERATURA_MAX_C)] * n,
        "temp_min": [float(TEMPERATURA_MAX_C) - 2.0] * n,
    }

    nume_fisier = f"data/live_test_inbox/sesiune_{int(time.time())}.json"
    with open(nume_fisier, "w") as f:
        f.write(json.dumps(sesiune) + "\n")

    print(f"[TRIMIS] Telemetria pentru '{NUME_MASINA}' a fost trimisa catre Spark Streaming!")
    print("Uita-te in primul terminal — rezultatul apare in 2 secunde.")


if __name__ == "__main__":
    genereaza_si_trimite()
