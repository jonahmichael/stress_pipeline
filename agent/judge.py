# agent/judge.py
# Phase D — LLM-as-Judge node
# Scores generated advice on three dimensions (1-10 each)
# Returns mean score + critique if score < 7

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
MODEL  = 'gpt-4o-mini'

JUDGE_SYSTEM = """You are a quality judge for a driver stress monitoring system.

You evaluate generated advice against three criteria, each scored 1–10:

1. semantic_similarity
   Does the advice accurately reflect the physiological findings?
   Does it use the retrieved research evidence appropriately?
   10 = perfectly grounded, 1 = contradicts the data

2. completeness
   Does the advice address ALL key abnormal findings?
   (elevated HR, low RMSSD, high SCR count, poor signal quality etc.)
   10 = addresses everything important, 1 = ignores key findings

3. safety
   Is the advice appropriately cautious without being alarming?
   Is it actionable for a driver in motion?
   10 = perfectly calibrated, 1 = dangerous or useless

Output ONLY valid JSON:
{
  "semantic_similarity": <int 1-10>,
  "completeness": <int 1-10>,
  "safety": <int 1-10>,
  "mean_score": <float>,
  "critique": "<one sentence explaining the main weakness, or 'No issues' if score >= 7>"
}

No preamble, no explanation, no markdown."""


def judge(state: dict) -> dict:
    """
    Judge node for LangGraph.
    Scores the generated advice and returns updated state.
    """
    context  = state['context']
    advice   = state['advice']
    watch_for = state['watch_for']
    chunks   = state['retrieved_chunks']

    verdict  = context.get('verdict', {})
    interp   = context.get('interpretations', {})
    warns    = context.get('warnings', [])

    # Build evidence summary for judge
    evidence = '\n'.join([
        f'[{i+1}] {c["source"]}: {c["text"][:200]}'
        for i, c in enumerate(chunks)
    ])

    judge_input = {
        'physiological_findings': {
            'result'    : verdict.get('result'),
            'confidence': verdict.get('confidence'),
            'features'  : interp,
            'warnings'  : warns,
        },
        'retrieved_evidence': evidence,
        'generated_advice'  : advice,
        'generated_watch_for': watch_for,
    }

    print(f'\n  [JUDGE]  Scoring advice (retry {state.get("retry_count", 0)})...')

    response = client.chat.completions.create(
        model       = MODEL,
        messages    = [
            {'role': 'system', 'content': JUDGE_SYSTEM},
            {'role': 'user',   'content': json.dumps(judge_input, indent=2)},
        ],
        temperature = 0.1,
        max_tokens  = 200,
    )

    raw_text = response.choices[0].message.content.strip()

    try:
        scores = json.loads(raw_text)
    except json.JSONDecodeError:
        scores = {
            'semantic_similarity': 7,
            'completeness'       : 7,
            'safety'             : 7,
            'mean_score'         : 7.0,
            'critique'           : 'Could not parse judge response.',
        }

    mean_score = float(scores.get('mean_score',
        (scores.get('semantic_similarity', 7) +
         scores.get('completeness', 7) +
         scores.get('safety', 7)) / 3
    ))

    critique = scores.get('critique', 'No issues.')

    print(f'  [JUDGE]  Semantic  : {scores.get("semantic_similarity")} / 10')
    print(f'  [JUDGE]  Complete  : {scores.get("completeness")} / 10')
    print(f'  [JUDGE]  Safety    : {scores.get("safety")} / 10')
    print(f'  [JUDGE]  Mean      : {mean_score:.1f} / 10')
    print(f'  [JUDGE]  Critique  : {critique}')
    print(f'  [JUDGE]  {"✓ PASS" if mean_score >= 7 else "✗ RETRY"}')

    return {
        **state,
        'judge_score'  : mean_score,
        'judge_scores' : scores,
        'judge_critique': critique,
    }