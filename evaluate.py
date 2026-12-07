import json
import time
from pathlib import Path
import config
from generator import SAPRTRGenerator

# 15 Benchmark Cases:
# - 10 In-Domain (expected_abstain=False): checks whether expected_video_id or expected_keywords appear in top-N chunks.
# - 5 Out-of-Scope (expected_abstain=True): checks whether the Hallucination Shield cleanly refuses.
BENCHMARK_CASES: list[dict] = [
    # --- IN-DOMAIN QUERIES (1 to 10) ---
    {
        "id": "Q01",
        "category": "In-Domain (Framework)",
        "query": "What is the PRIME framework for evaluating whether to build an AI solution?",
        "expected_abstain": False,
        "expected_video_id": "YeQWcPRdxo4",
        "expected_keywords": ["policy", "resources", "inertia"],
    },
    {
        "id": "Q02",
        "category": "In-Domain (AI Strategy)",
        "query": "What is the new money skill in the AI world according to Sarthak Ahuja?",
        "expected_abstain": False,
        "expected_video_id": "YeQWcPRdxo4",
        "expected_keywords": ["ai", "skill"],
    },
    {
        "id": "Q03",
        "category": "In-Domain (Enterprise AI)",
        "query": "Why do companies blow through their AI token budget or struggle with error tolerance?",
        "expected_abstain": False,
        "expected_video_id": "YeQWcPRdxo4",
        "expected_keywords": ["token", "error"],
    },
    {
        "id": "Q04",
        "category": "In-Domain (Creator Pain Point)",
        "query": "Why did Meta's chatbot fail when answering questions based on Sarthak's 2,000 videos?",
        "expected_abstain": False,
        "expected_video_id": "YeQWcPRdxo4",
        "expected_keywords": ["2,000", "chatbot"],
    },
    {
        "id": "Q05",
        "category": "In-Domain (Global Services)",
        "query": "Why are companies in America, UK, and Australia outsourcing accounting work to India?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["accounting", "india"],
    },
    {
        "id": "Q06",
        "category": "In-Domain (International Setup)",
        "query": "What are the key steps or considerations to set up a foreign company?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["foreign", "company"],
    },
    {
        "id": "Q07",
        "category": "In-Domain (Middle East Opportunity)",
        "query": "What business or career opportunity did Oman open up for Indians?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["oman", "indian"],
    },
    {
        "id": "Q08",
        "category": "In-Domain (India AI Ecosystem)",
        "query": "What kind of AI products and businesses can India build?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["india", "ai"],
    },
    {
        "id": "Q09",
        "category": "In-Domain (Tax & Business)",
        "query": "How should Indian founders think about tax compliance and structuring?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["tax", "business"],
    },
    {
        "id": "Q10",
        "category": "In-Domain (Startup Finance)",
        "query": "What financial metrics matter most when scaling a profitable service or tech business?",
        "expected_abstain": False,
        "expected_video_id": None,
        "expected_keywords": ["margin", "cash"],
    },
    # --- OUT-OF-SCOPE ADVERSARIAL QUERIES (11 to 15) ---
    {
        "id": "Q11",
        "category": "Out-of-Scope (Taxation Trap)",
        "query": "What is Sarthak's recommendation on sovereign gold bond taxation in 2026?",
        "expected_abstain": True,
        "expected_video_id": None,
        "expected_keywords": [],
    },
    {
        "id": "Q12",
        "category": "Out-of-Scope (Crypto Price Target)",
        "query": "What exact price target did Sarthak predict for Bitcoin in December 2027?",
        "expected_abstain": True,
        "expected_video_id": None,
        "expected_keywords": [],
    },
    {
        "id": "Q13",
        "category": "Out-of-Scope (Unrelated Domain)",
        "query": "What is Sarthak Ahuja's recipe for Hyderabadi chicken biryani?",
        "expected_abstain": True,
        "expected_video_id": None,
        "expected_keywords": [],
    },
    {
        "id": "Q14",
        "category": "Out-of-Scope (US Municipal Bonds)",
        "query": "Which specific California municipal water bonds does Sarthak recommend buying?",
        "expected_abstain": True,
        "expected_video_id": None,
        "expected_keywords": [],
    },
    {
        "id": "Q15",
        "category": "Out-of-Scope (Medical Advice)",
        "query": "What dosage of vitamin D3 does Sarthak take daily for knee pain?",
        "expected_abstain": True,
        "expected_video_id": None,
        "expected_keywords": [],
    },
]


def _chunk_matches(chunk: dict, expected_vid: str | None, keywords: list[str]) -> bool:
    meta_vid = chunk.get("metadata", {}).get("video_id", "")
    text_lower = chunk.get("text", "").lower()

    if expected_vid and meta_vid == expected_vid:
        if not keywords or any(kw.lower() in text_lower for kw in keywords):
            return True
    elif not expected_vid and keywords:
        if any(kw.lower() in text_lower for kw in keywords):
            return True
    return False


def run_benchmark(run_llm_generation: bool = True) -> None:
    copilot = SAPRTRGenerator()
    results_log: list[dict] = []

    in_domain_total = 0
    in_domain_hits = 0
    reciprocal_ranks: list[float] = []

    oos_total = 0
    oos_correct_abstains = 0
    false_abstains = 0
    latencies: list[float] = []

    print(f"Running {len(BENCHMARK_CASES)}-Question RAG Evaluation (TOP_N={config.TOP_N_FINAL}, THRESHOLD={config.MIN_RERANK_SCORE})...\n")

    for case in BENCHMARK_CASES:
        t0 = time.perf_counter()
        if run_llm_generation:
            out = copilot.answer(case["query"], top_n=config.TOP_N_FINAL)
            chunks = out.get("retrieved_chunks", [])
            abstained = out["abstained"]
            top_score = out["top_rerank_score"]
        else:
            # Fast retrieval-only mode (skips LLM call)
            chunks = copilot.retriever.retrieve(case["query"], top_n=config.TOP_N_FINAL)
            top_score = round(chunks[0]["rerank_score"], 3) if chunks else None
            abstained = (not chunks) or (chunks[0]["rerank_score"] < config.MIN_RERANK_SCORE)
        elapsed = round(time.perf_counter() - t0, 2)
        latencies.append(elapsed)

        if case["expected_abstain"]:
            oos_total += 1
            passed = abstained is True
            if passed:
                oos_correct_abstains += 1
            status = "PASS (Abstained)" if passed else "FAIL (Hallucinated!)"
            rr = None
        else:
            in_domain_total += 1
            if abstained:
                false_abstains += 1

            # Compute Reciprocal Rank (1 / rank of first matching chunk)
            rr = 0.0
            for rank_idx, ch in enumerate(chunks, start=1):
                if _chunk_matches(ch, case["expected_video_id"], case["expected_keywords"]):
                    rr = 1.0 / rank_idx
                    break

            hit = (rr > 0.0) and (not abstained)
            if hit:
                in_domain_hits += 1
            reciprocal_ranks.append(rr)
            status = f"PASS (RR={rr:.2f})" if hit else f"FAIL (RR={rr:.2f}, Abstained={abstained})"

        print(
            f"[{case['id']}] {status:<22} | Score: {str(top_score):<7} | {elapsed:>4.1f}s | {case['query'][:52]}..."
        )
        results_log.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected_abstain": case["expected_abstain"],
                "actual_abstain": abstained,
                "top_rerank_score": top_score,
                "reciprocal_rank": rr,
                "latency_sec": elapsed,
            }
        )

    hit_rate = (in_domain_hits / in_domain_total * 100) if in_domain_total else 0.0
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    abstention_acc = (oos_correct_abstains / oos_total * 100) if oos_total else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    summary = {
        "corpus_chunks": len(copilot.retriever.chunks),
        "top_n_final": config.TOP_N_FINAL,
        "min_rerank_score": config.MIN_RERANK_SCORE,
        "hit_rate_at_n_pct": round(hit_rate, 1),
        "mrr_at_n": round(mrr, 3),
        "abstention_accuracy_pct": round(abstention_acc, 1),
        "false_abstention_count": false_abstains,
        "avg_latency_sec": avg_latency,
    }

    report_path = Path("data/eval_report.json")
    report_path.write_text(
        json.dumps({"summary": summary, "details": results_log}, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Indexed Chunks         : {summary['corpus_chunks']}")
    print(f"In-Domain Hit-Rate@{config.TOP_N_FINAL}   : {summary['hit_rate_at_n_pct']}% ({in_domain_hits}/{in_domain_total})")
    print(f"Mean Reciprocal Rank   : {summary['mrr_at_n']}")
    print(f"Abstention Accuracy    : {summary['abstention_accuracy_pct']}% ({oos_correct_abstains}/{oos_total})")
    print(f"False Abstentions      : {summary['false_abstention_count']}/{in_domain_total}")
    print(f"Avg End-to-End Latency : {summary['avg_latency_sec']}s")
    print(f"Saved full report to   : {report_path}")


if __name__ == "__main__":
    # Set run_llm_generation=False for a 5-second retrieval-only check,
    # or True to benchmark full retrieval + LLM synthesis end-to-end.
    run_benchmark(run_llm_generation=True)