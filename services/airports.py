from api.schemas import CityLocation, Location


def resolve_airport_codes(cursor, location: Location) -> list[str]:
    """Resolve all airports for an exact city or destination name, or preserve an IATA code.

    The cursor must use psycopg's dict_row factory. Unknown cities return [].
    """
    if not isinstance(location, CityLocation):
        return [location.airport_code]
    cursor.execute(
        """
        SELECT iata_code
        FROM airports
        WHERE lower(city) = lower(%s)
        UNION
        SELECT a.iata_code
        FROM destinations d
        JOIN airports a ON a.id = d.airport_id
        WHERE lower(d.city) = lower(%s)
        ORDER BY iata_code
        """,
        (location.city, location.city),
    )
    return [row["iata_code"] for row in cursor.fetchall()]
