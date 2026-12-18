DESTINATIONS = [
    {
        "airport": "ATH",
        "city": "Athens",
        "country": "Greece",
        "description": (
            "Historic Mediterranean city with ancient landmarks, "
            "Greek cuisine, nightlife, warm weather, nearby beaches "
            "and easy access to Greek islands."
        ),
    },
    {
        "airport": "FCO",
        "city": "Rome",
        "country": "Italy",
        "description": (
            "Romantic historic city famous for ancient monuments, "
            "Italian cuisine, museums, architecture, cafes and "
            "cultural city breaks."
        ),
    },
    {
        "airport": "BCN",
        "city": "Barcelona",
        "country": "Spain",
        "description": (
            "Mediterranean coastal city with beaches, nightlife, "
            "restaurants, architecture, warm weather, shopping "
            "and cultural attractions."
        ),
    },
    {
        "airport": "MLA",
        "city": "Malta",
        "country": "Malta",
        "description": (
            "Warm Mediterranean island destination with beaches, "
            "historic towns, nightlife, coastal restaurants, swimming "
            "and romantic seaside scenery."
        ),
    },
    {
        "airport": "CDG",
        "city": "Paris",
        "country": "France",
        "description": (
            "Romantic European city known for art, museums, cafes, "
            "fine dining, architecture, shopping and cultural attractions."
        ),
    },
    {
        "airport": "AMS",
        "city": "Amsterdam",
        "country": "Netherlands",
        "description": (
            "Walkable European city with canals, museums, nightlife, "
            "cycling, cafes, historic architecture and cultural attractions."
        ),
    },
    {
        "airport": "BER",
        "city": "Berlin",
        "country": "Germany",
        "description": (
            "Creative European capital known for nightlife, history, "
            "museums, alternative culture, restaurants and music."
        ),
    },
    {
        "airport": "IST",
        "city": "Istanbul",
        "country": "Turkey",
        "description": (
            "Historic city connecting Europe and Asia with markets, "
            "mosques, Turkish cuisine, nightlife, waterfront views "
            "and rich cultural experiences."
        ),
    },
    {
        "airport": "JFK",
        "city": "New York",
        "country": "United States",
        "description": (
            "Large energetic city famous for entertainment, shopping, "
            "restaurants, nightlife, museums, skyscrapers and Broadway."
        ),
    },
    {
        "airport": "HND",
        "city": "Tokyo",
        "country": "Japan",
        "description": (
            "Modern Japanese metropolis combining technology, traditional "
            "culture, exceptional food, shopping, nightlife, temples "
            "and unique neighborhoods."
        ),
    },
]


def seed_destinations(cursor):
    print("Seeding destinations...")

    for destination in DESTINATIONS:
        cursor.execute(
            """
            SELECT id
            FROM airports
            WHERE iata_code = %s
            """,
            (destination["airport"],),
        )

        row = cursor.fetchone()

        if row is None:
            print(
                f"Skipping {destination['city']}: "
                f"airport {destination['airport']} not found."
            )
            continue

        airport_id = row[0]

        cursor.execute(
            """
            INSERT INTO destinations (city, country, airport_id, description)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (airport_id) DO UPDATE SET
                embedding = CASE
                    WHEN (destinations.city, destinations.country, destinations.description)
                        IS DISTINCT FROM (EXCLUDED.city, EXCLUDED.country, EXCLUDED.description)
                    THEN NULL
                    ELSE destinations.embedding
                END,
                city = EXCLUDED.city,
                country = EXCLUDED.country,
                description = EXCLUDED.description
            """,
            (
                destination["city"],
                destination["country"],
                airport_id,
                destination["description"],
            ),
        )

    print(f"Processed {len(DESTINATIONS)} destinations.")
