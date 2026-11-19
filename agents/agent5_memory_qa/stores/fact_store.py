"""Query-ranked numerical facts, always scoped to an authorized run."""
from models.agent5_models import FactItem
from .memory_store import MemoryStore


class FactStore:
    def query(self, run_id, access_token, question, limit=12):
        from agents.agent5_memory_qa.query.retrieve import terms
        wanted = terms(question)
        store = MemoryStore()
        with store.connection() as conn:
            store.authorize(conn, run_id, access_token)
            facts = [FactItem.model_validate_json(row[0]) for row in conn.execute(
                "SELECT payload FROM facts WHERE run_id=? ORDER BY fact_key", (run_id,))]
        ranked = [(fact, len(wanted & terms(fact.text + " " + fact.metric))) for fact in facts]
        return [fact for fact,score in sorted(ranked, key=lambda x: (-x[1], x[0].key)) if score > 0][:limit]
