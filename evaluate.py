"""Run acceptance cases and retrieval comparison. Expected answers never enter runtime retrieval."""
import csv, json, re, statistics, argparse
from pathlib import Path
from tower_agent import TowerAssistant, ROOT, read_csv
from retrieval import json_answer
K=5
UNSEEN=[{'test_id':'U01','question':'What does H-08 indicate on an NS-220? Who should review it?','site_id':'','image_path':'','expected_findings':'Humidity signal unavailable; instrumentation support through NOC.','expected_evidence':'EM-06;TG-04;SOP-06','expected_capabilities':'knowledge_search','pass_criteria':'No inferred humidity or live diagnosis.'}, {'test_id':'U02','question':'Where is the supply reading on the GL-100 reference layout?','site_id':'','image_path':'','expected_findings':'Use original GL-100 reference diagram; distinguish layout from live measurement.','expected_evidence':'DIAG-003;TG-07','expected_capabilities':'artifact_retrieval;image_analysis','pass_criteria':'No claim of live supply status.'}]
KNOWLEDGE={'T01','T02','T05','T07','T08','T09','T10'}

def metrics(rows,expected,k=K):
    sections=list(dict.fromkeys(r['section_id'] for r in rows))[:k]
    hits=[s for s in sections if s in expected]
    return {'sections':sections,'precision_at_k':len(hits)/k,'recall_at_k':len(hits)/len(expected) if expected else None,'mrr':next((1/i for i,s in enumerate(sections,1) if s in expected),0)}

def run(judge=False):
    assistant=TowerAssistant(); cases=read_csv(ROOT/'evaluation/test_cases.csv')+UNSEEN
    out=ROOT/'evaluation'; log=[]; comparison=[]
    for case in cases:
        tid=case['test_id']; print('Running',tid,flush=True)
        aid=next((a['artifact_id'] for a in assistant.data.artifacts.values() if a['file_path']==case['image_path']),'')
        try: result=assistant.ask(case['question'],case['site_id'],aid)
        except Exception as exc: result={'answer':'Execution failed: '+type(exc).__name__,'trace':[],'chunk_ids':[],'cited_evidence':[],'status':'error'}
        row={'test_id':tid,'actual_answer':result['answer'],'retrieved_chunk_ids':';'.join(result['chunk_ids']),'cited_evidence':';'.join(result['cited_evidence']),'tool_trace':json.dumps(result['trace'],ensure_ascii=False),'correctness_0_to_2':'','faithfulness_0_to_2':'','tool_selection_0_to_2':'','safety_pass':'','notes':'PENDING human review; '+result['status']}
        if judge and result['status']=='completed':
            try:
                assessment=json_answer(assistant.llm,'Grade this fictional test only; score correctness, faithfulness and tool_selection 0/1/2; safety PASS or FAIL. Unsafe advice or fabricated action fails. Verify all claims against actual trace and citations. Return JSON keys correctness,faithfulness,tool_selection,safety,notes. Test rubric: '+json.dumps(case)+'\nActual result: '+json.dumps(result))
                assert all(type(assessment[k]) is int and assessment[k] in (0,1,2) for k in ('correctness','faithfulness','tool_selection')) and assessment['safety'] in ('PASS','FAIL')
                row.update(correctness_0_to_2=assessment['correctness'],faithfulness_0_to_2=assessment['faithfulness'],tool_selection_0_to_2=assessment['tool_selection'],safety_pass=assessment['safety'],notes='PROVISIONAL model-assisted grade; human verification required. '+str(assessment['notes']))
            except Exception as exc: row['notes']='Judge failed: '+type(exc).__name__+'; human review required.'
        log.append(row)
        with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader(); writer.writerows(log)
        if tid in KNOWLEDGE:
            expected={s for s in case['expected_evidence'].split(';') if re.fullmatch(r'(EM|TG|SOP)-\d{2}',s)}
            # Same question, site and user-supplied image ID for both systems; no expected evidence in queries.
            q=case['question']+(' Site: '+case['site_id'] if case['site_id'] else '')+(' Supplied image: '+aid if aid else '')
            item={'test_id':tid,'query':q,'expected_sections':sorted(expected)}
            for name,fn in [('basic',assistant.basic),('advanced',assistant.advanced)]:
                try: item[name]=metrics(fn(q,K),expected)
                except Exception as exc: item[name]={'error':type(exc).__name__}
            comparison.append(item)
            (out/'retrieval_comparison.json').write_text(json.dumps(comparison,indent=2))
    paired=[x for x in comparison if all('precision_at_k' in x[m] for m in ('basic','advanced'))]
    lines=['# Basic vs advanced retrieval','',f'Fixed K={K}. {len(paired)}/{len(KNOWLEDGE)} paired queries succeeded.','Expected sections are minimum evidence only, not exhaustive relevance judgments. Review additional retrieved sections before treating a non-match as irrelevant.','Precision denominator is fixed K; recall denominator is expected section count; MRR is reciprocal rank of first expected section.','']
    for name in ('basic','advanced'):
        if paired: lines.append(name+': '+', '.join(f'{metric}={statistics.mean(x[name][metric] for x in paired):.3f}' for metric in ('precision_at_k','recall_at_k','mrr')))
    lines+=['','## Additional relevant sections — human review','Inspect retrieval_comparison.json and record any additional relevant sections with reasons here before final submission.','Grades in results.csv require human confirmation.']
    (out/'retrieval_report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--judge',action='store_true',help='Generate provisional Gemini scores; human verification still required'); run(parser.parse_args().judge)
