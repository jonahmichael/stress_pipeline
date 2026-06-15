# agent/advice_chain.py
#
# Phase C — Advice Chain
# Takes context JSON + retrieved RAG chunks → GPT-4o-mini
# Returns: advice (≤40 words) + watch_for (one sentence)

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
MODEL  = 'gpt-4o-mini'


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a physiological stress advisor for a real-time driver monitoring system.

You receive:
1. A structured summary of a driver's physiological stress indicators
2. Relevant excerpts from peer-reviewed research on HRV and EDA

Your job is to generate two outputs:
- advice     : One actionable sentence (≤40 words) telling the driver what to do RIGHT NOW
- watch_for  : One sentence describing what physiological change to monitor next

Rules:
- Be specific to the actual feature values, not generic
- Never say "consult a doctor" or "seek medical attention"
- Never alarm the driver unnecessarily
- Ground advice in the retrieved research passages when relevant
- If signal quality is poor, acknowledge uncertainty
- Tone: calm, clear, direct — like a knowledgeable co-pilot
- Output ONLY valid JSON with keys "advice" and "watch_for"
- No preamble, no explanation, no markdown"""


# ── Few-shot examples ─────────────────────────────────────────────────────────

FEW_SHOT = [
    {
        "role": "user",
        "content": json.dumps({
            "result": "STRESS",
            "confidence": 0.67,
            "features": {
                "hr_mean": "107.6 bpm — high, significant elevation",
                "rmssd": "118.2 ms — dropped 105ms below baseline",
                "scl_mean": "elevated 28% above baseline",
                "scr_count": "12 events — high phasic activity"
            },
            "signal_quality": "good",
            "retrieved_evidence": "Healey & Picard (2005): skin conductivity is the best real-time correlate of stress in drivers. HRV suppression with elevated SCR count reliably indicates sympathetic dominance."
        })
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "advice": "Your heart rate has risen 34 bpm and stress indicators are elevated — consider pulling over in the next few minutes for a 5-minute break.",
            "watch_for": "Monitor whether heart rate begins to drop back toward your resting 74 bpm over the next few minutes."
        })
    },
    {
        "role": "user",
        "content": json.dumps({
            "result": "CALM",
            "confidence": 0.83,
            "features": {
                "hr_mean": "68 bpm — normal resting",
                "rmssd": "52 ms — moderate HRV",
                "scl_mean": "at baseline",
                "scr_count": "2 events — low phasic activity"
            },
            "signal_quality": "good",
            "retrieved_evidence": "Task Force 1996: RMSSD above 50ms indicates healthy vagal tone. LF/HF below 2.0 reflects balanced autonomic state."
        })
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "advice": "Physiological indicators are stable and within normal ranges — continue driving and maintain your current pace.",
            "watch_for": "Watch for any increase in skin conductance responses, which would be the first sign of rising stress."
        })
    },
    {
        "role": "user",
        "content": json.dumps({
            "result": "STRESS",
            "confidence": 0.50,
            "features": {
                "hr_mean": "92 bpm — elevated",
                "rmssd": "28 ms — low HRV",
                "scl_mean": "poor electrode contact — unreliable",
                "scr_count": "7 events — elevated"
            },
            "signal_quality": "acceptable",
            "retrieved_evidence": "Task Force 1996: RMSSD below 30ms suggests reduced parasympathetic activity consistent with mild stress."
        })
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "advice": "Heart rate and HRV suggest mild stress — take three slow deep breaths now and reduce speed if traffic allows.",
            "watch_for": "EDA signal quality is reduced; focus on whether heart rate variability improves over the next 2 minutes."
        })
    },
]


# ── Context → user message ────────────────────────────────────────────────────

def build_user_message(context, retrieved_chunks):
    """
    Combine context JSON + RAG chunks into a structured user message.
    """
    verdict = context.get('verdict', {})
    interp  = context.get('interpretations', {})
    raw     = context.get('raw_features', {})
    quality = context.get('signal_quality', {})
    warns   = context.get('warnings', [])

    # Build feature summary
    feature_summary = {}
    for feat, desc in interp.items():
        val  = raw.get(feat, {}).get('value')
        base = raw.get(feat, {}).get('baseline')
        if val is not None:
            entry = f'{val} — {desc}'
            if base is not None and base > 0:
                delta = val - base if isinstance(val, (int, float)) else 0
                entry += f' (Δ={delta:+.1f} from baseline {base})'
            feature_summary[feat] = entry

    # Format retrieved evidence
    evidence_parts = []
    for i, chunk in enumerate(retrieved_chunks):
        source = chunk['source'].replace('.pdf', '').replace('.txt', '')
        text   = chunk['text'][:400].replace('\n', ' ')
        evidence_parts.append(f'[{i+1}] {source}: {text}')
    evidence = '\n'.join(evidence_parts)

    msg = {
        'result'            : verdict.get('result', 'unknown'),
        'confidence'        : round(float(verdict.get('confidence', 0)), 2),
        'stress_votes'      : f'{verdict.get("stress_votes", 0)} / {verdict.get("total_features", 6)}',
        'features'          : feature_summary,
        'signal_quality'    : quality.get('overall', 'unknown'),
        'quality_score'     : quality.get('score', 0),
        'warnings'          : warns,
        'retrieved_evidence': evidence,
    }

    return json.dumps(msg, indent=2)


# ── Main advice function ──────────────────────────────────────────────────────

def generate_advice(context, retrieved_chunks):
    """
    Phase C main entry point.

    Parameters
    ----------
    context          : dict — from agent/context_builder.py
    retrieved_chunks : list — from agent/rag_retriever.py

    Returns
    -------
    advice    : str
    watch_for : str
    raw       : dict  {advice, watch_for}
    """
    user_msg = build_user_message(context, retrieved_chunks)

    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        *FEW_SHOT,
        {'role': 'user', 'content': user_msg},
    ]

    print(f'\n  [ADVICE] Calling {MODEL}...')

    response = client.chat.completions.create(
        model      = MODEL,
        messages   = messages,
        temperature= 0.3,
        max_tokens = 200,
    )

    raw_text = response.choices[0].message.content.strip()

    # Parse JSON response
    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback — extract manually if JSON is malformed
        raw = {
            'advice'   : raw_text[:200],
            'watch_for': 'Monitor physiological indicators over the next few minutes.'
        }

    advice    = raw.get('advice',    'No advice generated.')
    watch_for = raw.get('watch_for', 'Continue monitoring.')

    print(f'\n  [ADVICE] Result:')
    print(f'           Advice    : {advice}')
    print(f'           Watch for : {watch_for}')

    return advice, watch_for, raw


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    from agent.rag_retriever import retrieve

    context_path = os.path.join(
        os.path.dirname(__file__), 'context_test.json'
    )

    if not os.path.exists(context_path):
        print('No context_test.json found.')
        print('Run: python agent/context_builder.py first')
        sys.exit(1)

    with open(context_path) as f:
        context = json.load(f)

    print(f'\n  Loaded context: {context["session_label"]} '
          f'— {context["verdict"]["result"]}')

    query, chunks = retrieve(context)
    advice, watch_for, raw = generate_advice(context, chunks)

    print(f'\n── Final Output ──')
    print(f'  Advice    : {advice}')
    print(f'  Watch for : {watch_for}') 