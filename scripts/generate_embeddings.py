from pgvector.psycopg import register_vector

from scripts.db import get_connection
from services.embeddings import MODEL_NAME, get_embedding_model


def get_destinations(cursor):
    cursor.execute(
        """
        SELECT
            id,
            city,
            country,
            description
        FROM destinations
        ORDER BY id
        """
    )

    return cursor.fetchall()


def build_embedding_text(
    city: str,
    country: str,
    description: str,
) -> str:
    """
    Build the text that represents the destination
    semantically.
    """

    return (
        f"Destination: {city}, {country}. "
        f"{description}"
    )


def generate_embeddings():
    print(f"Loading embedding model: {MODEL_NAME}")

    model = get_embedding_model()

    with get_connection() as connection:

        # Required so psycopg understands pgvector values.
        register_vector(connection)

        with connection.cursor() as cursor:

            destinations = get_destinations(cursor)

            if not destinations:
                print("No destinations found.")
                return

            print(
                f"Generating embeddings for "
                f"{len(destinations)} destinations..."
            )

            texts = [
                build_embedding_text(
                    city,
                    country,
                    description,
                )
                for (
                    _,
                    city,
                    country,
                    description,
                ) in destinations
            ]

            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

            for destination, embedding in zip(
                destinations,
                embeddings,
            ):
                (
                    destination_id,
                    city,
                    country,
                    _,
                ) = destination

                cursor.execute(
                    """
                    UPDATE destinations
                    SET embedding = %s
                    WHERE id = %s
                    """,
                    (
                        embedding,
                        destination_id,
                    ),
                )

                print(
                    f"Updated embedding: "
                    f"{city}, {country}"
                )

        connection.commit()

    print("Embedding generation complete.")


if __name__ == "__main__":
    generate_embeddings()
