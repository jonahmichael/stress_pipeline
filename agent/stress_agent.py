# agent/stress_agent.py
# Phase D — LangGraph Agent
# Graph: build_query → retrieve → generate_advice → judge → format or retry

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, END
from agent.state        import AgentState
from agent.judge        import judge
from agent.rag_retriever import retrieve
from agent.advice_chain  import generate_advice


MAX_RETRIES    = 2
JUDGE_THRESHOLD = 7.0


# ── Node functions ────────────────────────────────────────────────────────────

def node_build_query(state: AgentState) -> AgentState:
    """Build natural language query from context."""
    from agent.rag_retriever import build_query_from_context
    query = build_query_from_context(state['context'])
    print(f'\n  [AGENT]  Query built ({len(query)} chars)')
    return {**state, 'query': query}


def node_retrieve(state: AgentState) -> AgentState:
    """Retrieve top-K chunks from FAISS."""
    _, chunks = retrieve(state['context'])
    print(f'\n  [AGENT]  Retrieved {len(chunks)} chunks')
    for i, c in enumerate(chunks):
        print(f'           [{i+1}] {c["source"]}  score={c["score"]}')
    return {**state, 'retrieved_chunks': chunks}


def node_generate_advice(state: AgentState) -> AgentState:
    """Generate advice via GPT-4o-mini."""
    context  = state['context']
    chunks   = state['retrieved_chunks']
    critique = state.get('judge_critique', '')
    retry    = state.get('retry_count', 0)

    # On retry — append critique to context so model improves
    if retry > 0 and critique and critique != 'No issues.':
        context = dict(context)
        context['_critique'] = (
            f'Previous advice was rejected. Critique: {critique}. '
            f'Please address this in your new advice.'
        )
        print(f'\n  [AGENT]  Retry {retry} — critique appended to context')

    advice, watch_for, raw = generate_advice(context, chunks)

    return {
        **state,
        'advice'     : advice,
        'watch_for'  : watch_for,
        'raw_advice' : raw,
        'retry_count': retry,
    }


def node_judge(state: AgentState) -> AgentState:
    """Score advice quality."""
    return judge(state)


def node_format_output(state: AgentState) -> AgentState:
    """Assemble final output dict."""
    verdict = state['context'].get('verdict', {})
    quality = state['context'].get('signal_quality', {})

    final_output = {
        'session_label' : state.get('session_label', 'unknown'),
        'result'        : verdict.get('result', 'unknown'),
        'confidence'    : verdict.get('confidence', 0),
        'advice'        : state['advice'],
        'watch_for'     : state['watch_for'],
        'judge_score'   : state['judge_score'],
        'judge_scores'  : state['judge_scores'],
        'retries'       : state.get('retry_count', 0),
        'sources'       : list({c['source'] for c in state['retrieved_chunks']}),
        'signal_quality': quality.get('overall', 'unknown'),
        'warnings'      : state['context'].get('warnings', []),
    }

    print(f'\n  {"═"*56}')
    print(f'  AGENT FINAL OUTPUT')
    print(f'  {"═"*56}')
    print(f'  Result      : {final_output["result"]}')
    print(f'  Confidence  : {final_output["confidence"]}')
    print(f'  Judge score : {final_output["judge_score"]:.1f} / 10')
    print(f'  Retries     : {final_output["retries"]}')
    print(f'  Sources     : {final_output["sources"]}')
    print(f'  {"─"*56}')
    print(f'  Advice      : {final_output["advice"]}')
    print(f'  Watch for   : {final_output["watch_for"]}')
    print(f'  {"═"*56}')

    return {**state, 'final_output': final_output}


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_judge(state: AgentState) -> str:
    """
    Route based on judge score and retry count.
    score >= 7 → format_output
    score <  7 AND retries < MAX → generate_advice (retry)
    score <  7 AND retries >= MAX → format_output (give up gracefully)
    """
    score   = state.get('judge_score', 0)
    retries = state.get('retry_count', 0)

    if score >= JUDGE_THRESHOLD:
        print(f'\n  [ROUTER] Score {score:.1f} ≥ {JUDGE_THRESHOLD} → format output')
        return 'format_output'
    elif retries < MAX_RETRIES:
        print(f'\n  [ROUTER] Score {score:.1f} < {JUDGE_THRESHOLD} '
              f'→ retry ({retries + 1}/{MAX_RETRIES})')
        return 'retry'
    else:
        print(f'\n  [ROUTER] Max retries reached → format output anyway')
        return 'format_output'


def increment_retry(state: AgentState) -> AgentState:
    """Increment retry counter before looping back."""
    return {**state, 'retry_count': state.get('retry_count', 0) + 1}


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node('build_query',      node_build_query)
    graph.add_node('retrieve',         node_retrieve)
    graph.add_node('generate_advice',  node_generate_advice)
    graph.add_node('judge',            node_judge)
    graph.add_node('increment_retry',  increment_retry)
    graph.add_node('format_output',    node_format_output)

    # Add edges
    graph.set_entry_point('build_query')
    graph.add_edge('build_query',     'retrieve')
    graph.add_edge('retrieve',        'generate_advice')
    graph.add_edge('generate_advice', 'judge')

    # Conditional routing after judge
    graph.add_conditional_edges(
        'judge',
        route_after_judge,
        {
            'format_output': 'format_output',
            'retry'        : 'increment_retry',
        }
    )

    graph.add_edge('increment_retry', 'generate_advice')
    graph.add_edge('format_output',   END)

    return graph.compile()


# ── Main run function ─────────────────────────────────────────────────────────

def run_agent(context, session_label='unknown'):
    """
    Main entry point — called from run_live.py and main.py

    Parameters
    ----------
    context       : dict — from agent/context_builder.py
    session_label : str

    Returns
    -------
    final_output : dict
    """
    print('\n' + '='*60)
    print('  PHASE D — LangGraph Stress Agent')
    print('='*60)

    app = build_graph()

    initial_state = AgentState(
        context          = context,
        session_label    = session_label,
        query            = '',
        retrieved_chunks = [],
        advice           = '',
        watch_for        = '',
        raw_advice       = {},
        judge_score      = 0.0,
        judge_scores     = {},
        judge_critique   = '',
        retry_count      = 0,
        final_output     = None,
    )

    final_state = app.invoke(initial_state)
    return final_state['final_output']


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    context_path = os.path.join(
        os.path.dirname(__file__), 'context_test.json'
    )

    if not os.path.exists(context_path):
        print('No context_test.json found.')
        print('Run: python agent/context_builder.py first')
        sys.exit(1)

    with open(context_path) as f:
        context = json.load(f)

    result = run_agent(context, session_label='test')

    print('\n── JSON Output ──')
    print(json.dumps(result, indent=2))