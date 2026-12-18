AIRLINES = [
    {
        "iata": "A3",
        "icao": "AEE",
        "name": "Aegean Airlines",
    },
    {
        "iata": "BA",
        "icao": "BAW",
        "name": "British Airways",
    },
    {
        "iata": "AF",
        "icao": "AFR",
        "name": "Air France",
    },
    {
        "iata": "KL",
        "icao": "KLM",
        "name": "KLM",
    },
    {
        "iata": "LH",
        "icao": "DLH",
        "name": "Lufthansa",
    },
    {
        "iata": "TK",
        "icao": "THY",
        "name": "Turkish Airlines",
    },
    {
        "iata": "IB",
        "icao": "IBE",
        "name": "Iberia",
    },
]


def seed_airlines(cursor):
    print("Seeding airlines...")

    for airline in AIRLINES:
        cursor.execute(
            """
            INSERT INTO airlines (
                iata_code,
                icao_code,
                name
            )
            VALUES (
                %(iata)s,
                %(icao)s,
                %(name)s
            )
            ON CONFLICT (iata_code)
            DO UPDATE SET
                icao_code = EXCLUDED.icao_code,
                name = EXCLUDED.name
            """,
            airline,
        )

    print(f"Seeded {len(AIRLINES)} airlines.")