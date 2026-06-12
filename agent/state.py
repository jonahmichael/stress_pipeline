# agent/state.py
# AgentState TypedDict — shared across all LangGraph nodes

from typing import TypedDict, Optional


class AgentState(TypedDict):
    # Input
    context          : dict          # from Phase A context_builder
    session_label    : str           # 'baseline' or 'stress' or timestamp

    # Phase B
    query            : str           # natural language query built from context
    retrieved_chunks : list          # top-K chunks from FAISS

    # Phase C
    advice           : str           # generated advice (≤40 words)
    watch_for        : str           # what to monitor next
    raw_advice       : dict          # full JSON from GPT

    # Phase D — Judge
    judge_score      : float         # mean of three dimension scores
    judge_scores     : dict          # {semantic_similarity, completeness, safety}
    judge_critique   : str           # critique text if score < 7
    retry_count      : int           # number of retries so far

    # Output
    final_output     : Optional[dict] # assembled final result