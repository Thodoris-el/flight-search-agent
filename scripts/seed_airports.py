AIRPORTS = [
    {
        "iata": "ATH",
        "icao": "LGAV",
        "name": "Athens International Airport",
        "city": "Athens",
        "country": "Greece",
        "country_code": "GR",
        "latitude": 37.9364,
        "longitude": 23.9445,
        "timezone": "Europe/Athens",
    },
    {
        "iata": "LHR",
        "icao": "EGLL",
        "name": "Heathrow Airport",
        "city": "London",
        "country": "United Kingdom",
        "country_code": "GB",
        "latitude": 51.4700,
        "longitude": -0.4543,
        "timezone": "Europe/London",
    },
    {
        "iata": "CDG",
        "icao": "LFPG",
        "name": "Charles de Gaulle Airport",
        "city": "Paris",
        "country": "France",
        "country_code": "FR",
        "latitude": 49.0097,
        "longitude": 2.5479,
        "timezone": "Europe/Paris",
    },
    {
        "iata": "FCO",
        "icao": "LIRF",
        "name": "Leonardo da Vinci Fiumicino Airport",
        "city": "Rome",
        "country": "Italy",
        "country_code": "IT",
        "latitude": 41.8003,
        "longitude": 12.2389,
        "timezone": "Europe/Rome",
    },
    {
        "iata": "AMS",
        "icao": "EHAM",
        "name": "Amsterdam Airport Schiphol",
        "city": "Amsterdam",
        "country": "Netherlands",
        "country_code": "NL",
        "latitude": 52.3105,
        "longitude": 4.7683,
        "timezone": "Europe/Amsterdam",
    },
    {
        "iata": "BCN",
        "icao": "LEBL",
        "name": "Barcelona-El Prat Airport",
        "city": "Barcelona",
        "country": "Spain",
        "country_code": "ES",
        "latitude": 41.2974,
        "longitude": 2.0833,
        "timezone": "Europe/Madrid",
    },
    {
        "iata": "BER",
        "icao": "EDDB",
        "name": "Berlin Brandenburg Airport",
        "city": "Berlin",
        "country": "Germany",
        "country_code": "DE",
        "latitude": 52.3667,
        "longitude": 13.5033,
        "timezone": "Europe/Berlin",
    },
    {
        "iata": "IST",
        "icao": "LTFM",
        "name": "Istanbul Airport",
        "city": "Istanbul",
        "country": "Turkey",
        "country_code": "TR",
        "latitude": 41.2753,
        "longitude": 28.7519,
        "timezone": "Europe/Istanbul",
    },
    {
        "iata": "JFK",
        "icao": "KJFK",
        "name": "John F. Kennedy International Airport",
        "city": "New York",
        "country": "United States",
        "country_code": "US",
        "latitude": 40.6413,
        "longitude": -73.7781,
        "timezone": "America/New_York",
    },
    {
        "iata": "HND",
        "icao": "RJTT",
        "name": "Tokyo Haneda Airport",
        "city": "Tokyo",
        "country": "Japan",
        "country_code": "JP",
        "latitude": 35.5494,
        "longitude": 139.7798,
        "timezone": "Asia/Tokyo",
    },
    {
        "iata": "MLA",
        "icao": "LMML",
        "name": "Malta International Airport",
        "city": "Luqa",
        "country": "Malta",
        "country_code": "MT",
        "latitude": 35.8575,
        "longitude": 14.4775,
        "timezone": "Europe/Malta",
    },
]


def seed_airports(cursor):
    print("Seeding airports...")

    for airport in AIRPORTS:
        cursor.execute(
            """
            INSERT INTO airports (
                iata_code,
                icao_code,
                name,
                city,
                country,
                country_code,
                latitude,
                longitude,
                timezone
            )
            VALUES (
                %(iata)s,
                %(icao)s,
                %(name)s,
                %(city)s,
                %(country)s,
                %(country_code)s,
                %(latitude)s,
                %(longitude)s,
                %(timezone)s
            )
            ON CONFLICT (iata_code)
            DO UPDATE SET
                icao_code = EXCLUDED.icao_code,
                name = EXCLUDED.name,
                city = EXCLUDED.city,
                country = EXCLUDED.country,
                country_code = EXCLUDED.country_code,
                latitude = EXCLUDED.latitude,
                longitude = EXCLUDED.longitude,
                timezone = EXCLUDED.timezone
            """,
            airport,
        )

    print(f"Seeded {len(AIRPORTS)} airports.")