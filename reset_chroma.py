from app.core.config import settings
from chromadb import PersistentClient

client = PersistentClient(
    path=settings.chroma_persist_directory
)

collection_name = settings.chroma_collection_name

try:
    collection = client.get_collection(collection_name)
    print("Records before deletion:", collection.count())

    client.delete_collection(collection_name)

    print(f"Collection '{collection_name}' deleted successfully.")

except Exception as error:
    print("Collection not found or already deleted:", error)
