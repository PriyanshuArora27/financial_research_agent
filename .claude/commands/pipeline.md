Rebuild the document corpus from scratch and re-ingest into ChromaDB.

Steps:
1. Run `make clean` to remove stale corpus and vector store data.
2. Run `make generate` to regenerate the synthetic annual report corpus.
3. Run `make ingest` to chunk, embed, and store all documents into ChromaDB.
4. Report how many documents and chunks were indexed (read the ingest log output).

If any step fails, show the error and stop. Do not proceed to the next step on failure. Remind the user that Ollama must be running (`ollama serve`) before ingestion because embedding calls hit `http://localhost:11434`.
