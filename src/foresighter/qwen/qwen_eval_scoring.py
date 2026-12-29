"""Optional generic answer extraction and scoring primitives."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
import string


def final_answer(text, *, thinking_enabled=False):
    for token in ('<|im_end|>', '<|endoftext|>'):
        text = text.split(token,1)[0]
    if '</think>' in text:
        text = text.rsplit('</think>',1)[1]
    elif '<think>' in text or thinking_enabled:
        return None, 'unclosed_thinking'
    text = text.strip()
    start = text.rfind('\\boxed{')
    if start >= 0:
        start += len('\\boxed{');depth=1
        for end in range(start,len(text)):
            depth += (text[end]=='{')-(text[end]=='}')
            if depth==0:
                answer=text[start:end].strip()
                return (answer,'boxed') if answer else (None,'empty_box')
        return None,'unclosed_box'
    if '####' in text:
        text=text.rsplit('####',1)[1].strip()
    else:
        matches=list(re.finditer(r'(?:final answer\s*[:=]|the answer is)\s*(.+)',text,re.I))
        if matches:text=matches[-1].group(1).strip()
    fence=re.fullmatch(r'```(?:text|python)?\s*\n?(.*?)\n?```',text,re.S)
    if fence:text=fence[1].strip()
    text=text.strip().strip('*').strip()
    return (text,'plain') if text else (None,'empty_answer')


def number(text):
    if text is None:return None
    text=text.strip().replace(',','').replace('$','')
    fraction=re.fullmatch(r'\\(?:d?frac)\{([-+]?\d+)\}\{([-+]?\d+)\}',text)
    if fraction:
        try:return Fraction(int(fraction[1]),int(fraction[2]))
        except ZeroDivisionError:return None
    try:return Fraction(Decimal(text))
    except (InvalidOperation,ValueError,OverflowError):
        try:return Fraction(text)
        except (ValueError,ZeroDivisionError):return None


def normalize_qa(text):
    text=text.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())


def qa_scores(answer,references):
    predicted=normalize_qa(answer);best_em=best_f1=0.
    for reference in references:
        gold=normalize_qa(reference);a,b=predicted.split(),gold.split()
        common=sum((Counter(a)&Counter(b)).values())
        f1=float(a==b) if not a or not b else 2*common/(len(a)+len(b))
        best_em=max(best_em,float(predicted==gold));best_f1=max(best_f1,f1)
    return best_em,best_f1


def choice(answer,count,*,boolean=False):
    if answer is None:return None
    answer=answer.strip().strip('*').strip()
    if boolean and answer.lower().rstrip('.!') in ('yes','no'):
        return 0 if answer.lower().rstrip('.!')=='yes' else 1
    match=re.fullmatch(r'\(?([A-Z])\)?[.)]?',answer.upper())
    if not match:return None
    index=ord(match[1])-65
    return index if index<count else None


def math_equivalent(gold,answer):
    from math_verify import parse,verify
    # Balanced boxing gives the parser the full intended mathematical answer,
    # rather than accidentally selecting a number inside surrounding prose.
    def parsed(value):
        return parse('\\boxed{'+value+'}',fallback_mode='no_fallback',parsing_timeout=2)
    left,right=parsed(gold),parsed(answer)
    if not left or not right:return False,False
    return bool(verify(left,right,timeout_seconds=2)),True
